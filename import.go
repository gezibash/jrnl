package main

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
	"unicode/utf8"
)

type memory struct {
	text, session, branch string
	at                    time.Time
}

type memorySource struct {
	dir   string
	parse func(string, string, string, time.Time) (memory, error)
}

var workspaceChars = regexp.MustCompile("[^a-zA-Z0-9-]")

func projectMemories(provider, root string) (memorySource, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return memorySource{}, err
	}
	switch provider {
	case "claude":
		base := os.Getenv("CLAUDE_CONFIG_DIR")
		if base == "" {
			base = filepath.Join(home, ".claude")
		}
		return memorySource{filepath.Join(base, "projects", workspaceChars.ReplaceAllString(root, "-"), "memory"), markdownMemory}, nil
	case "qwen":
		return memorySource{filepath.Join(home, ".qwen", "projects", workspaceChars.ReplaceAllString(root, "-"), "memory"), markdownMemory}, nil
	case "cline":
		return memorySource{filepath.Join(root, "memory-bank"), markdownMemory}, nil
	case "gemini":
		dir, err := geminiMemoryDir(filepath.Join(home, ".gemini"), root)
		return memorySource{dir, markdownMemory}, err
	case "codex":
		base := os.Getenv("CODEX_HOME")
		if base == "" {
			base = filepath.Join(home, ".codex")
		}
		for _, name := range []string{"memories_v2", "memories"} {
			dir := filepath.Join(base, name, "rollout_summaries")
			if _, err := os.Stat(dir); !os.IsNotExist(err) {
				return memorySource{dir, codexMemory}, nil
			}
		}
		return memorySource{}, fmt.Errorf("no Codex rollout_summaries directory under %s", base)
	default:
		return memorySource{}, fmt.Errorf("unknown memory provider %q (use claude, codex, qwen, gemini or cline)", provider)
	}
}

// Gemini assigns short IDs to projects with potentially identical basenames.
func geminiMemoryDir(base, root string) (string, error) {
	data, err := os.ReadFile(filepath.Join(base, "projects.json"))
	if err != nil {
		return "", err
	}
	var registry struct {
		Projects map[string]string `json:"projects"`
	}
	if err := json.Unmarshal(data, &registry); err != nil {
		return "", fmt.Errorf("Gemini projects.json: %w", err)
	}
	id := registry.Projects[root]
	if !regexp.MustCompile("^[a-z0-9-]+$").MatchString(id) {
		return "", fmt.Errorf("no valid Gemini project ID for %s", root)
	}
	dir := filepath.Join(base, "tmp", id)
	owner, err := os.ReadFile(filepath.Join(dir, ".project_root"))
	if err != nil {
		return "", err
	}
	if strings.TrimSpace(string(owner)) != root {
		return "", fmt.Errorf("Gemini project %s belongs to a different checkout", id)
	}
	return filepath.Join(dir, "memory"), nil
}

var memoryIndexLink = regexp.MustCompile(`^[-*+]?\s*\[[^]]+\]\([^)]+\.md\)`)

func markdownMemory(_, name, text string, modified time.Time) (memory, error) {
	if name == "MEMORY.md" {
		var lines []string
		hasNote := false
		for _, line := range strings.Split(text, "\n") {
			trimmed := strings.TrimSpace(line)
			if memoryIndexLink.MatchString(trimmed) {
				continue
			}
			if trimmed != "" && !strings.HasPrefix(trimmed, "#") {
				hasNote = true
			}
			lines = append(lines, line)
		}
		if !hasNote {
			return memory{}, nil
		}
		text = strings.Join(lines, "\n")
	}
	if rest, ok := strings.CutPrefix(text, "---\n"); ok {
		if header, body, ok := strings.Cut(rest, "\n---\n"); ok {
			// Keep descriptions searchable without using YAML delimiters as a title.
			text = strings.TrimSpace(body) + "\n\n" + header
		}
	}
	return memory{text: strings.TrimSpace(text), at: modified}, nil
}

func codexMemory(root, _, text string, modified time.Time) (memory, error) {
	header, body, ok := strings.Cut(text, "\n\n")
	if !ok {
		return memory{}, nil
	}
	fields := map[string]string{}
	for _, line := range strings.Split(header, "\n") {
		k, v, ok := strings.Cut(line, ":")
		if ok {
			fields[k] = strings.TrimSpace(v)
		}
	}
	cwd := filepath.Clean(fields["cwd"])
	if !filepath.IsAbs(cwd) {
		return memory{}, nil
	}
	if real, err := filepath.EvalSymlinks(cwd); err == nil {
		cwd = real
	}
	if cwd != root && !strings.HasPrefix(cwd, root+string(filepath.Separator)) {
		return memory{}, nil
	}
	// A nested checkout belongs to its own journal.
	for dir := cwd; dir != root; dir = filepath.Dir(dir) {
		if _, err := os.Stat(filepath.Join(dir, ".git")); !os.IsNotExist(err) {
			return memory{}, nil
		}
	}
	at := modified
	if stamp := fields["updated_at"]; stamp != "" {
		var err error
		at, err = time.Parse(time.RFC3339, stamp)
		if err != nil {
			return memory{}, err
		}
	}
	return memory{strings.TrimSpace(body), fields["thread_id"], fields["git_branch"], at}, nil
}

func (src memorySource) read(provider, root, project string) ([]draft, error) {
	info, err := os.Lstat(src.dir)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("expected a memory directory at %s", src.dir)
	}
	files, err := os.ReadDir(src.dir)
	if err != nil {
		return nil, err
	}
	var drafts []draft
	for _, file := range files {
		name := file.Name()
		if provider == "qwen" && name == "pinned" && file.IsDir() && filepath.Base(src.dir) == "memory" {
			pinned := memorySource{filepath.Join(src.dir, name), src.parse}
			notes, err := pinned.read(provider, root, project)
			if err != nil {
				return nil, err
			}
			drafts = append(drafts, notes...)
			continue
		}
		if !file.Type().IsRegular() || filepath.Ext(name) != ".md" {
			continue
		}
		path := filepath.Join(src.dir, name)
		info, err := file.Info()
		if err != nil {
			return nil, err
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		m, err := src.parse(root, name, strings.ReplaceAll(string(raw), "\r\n", "\n"), info.ModTime())
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		if m.text == "" {
			continue
		}
		if !utf8.ValidString(m.text) || strings.ContainsRune(m.text, 0) {
			return nil, fmt.Errorf("invalid text in %s", path)
		}
		// Keep every passage within the ordinary entry limit, preferring line breaks.
		title := firstLine(m.text)
		if continuationTitleRe.MatchString(title) {
			title = provider + " memory"
		}
		limit := maxEntryRunes - utf8.RuneCountInString(title)
		rest := []rune(m.text)
		for i := 0; len(rest) > 0; i++ {
			n := min(len(rest), limit)
			if n < len(rest) {
				for j := n - 1; j >= limit/2; j-- {
					if rest[j] == '\n' || rest[j] == ' ' {
						n = j + 1
						break
					}
				}
			}
			body := strings.TrimSpace(string(rest[:n]))
			rest = rest[n:]
			if body == "" {
				continue
			}
			// The same file may be touched without any change to its contents.
			key := fmt.Sprintf("memory:%s:%s:%d:%x", provider, path, i, sha256.Sum256([]byte(title+"\x00"+body)))
			d, err := (addInput{Title: title, Body: body, Tags: []string{provider}, Files: []string{path}, Key: &key}).prepare(nil)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", path, err)
			}
			d.ID, d.Project, d.Author, d.Session, d.Branch, d.TS = newID(), project, provider, m.session, m.branch, utc(m.at)
			drafts = append(drafts, d)
		}
	}
	return drafts, nil
}

func (c *cli) cmdImport(args []string) error {
	fs, project := c.flags("import")
	apply := fs.Bool("apply", false, "")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	if len(pos) != 1 {
		return errors.New("usage: jrnl import claude|codex|qwen|gemini|cline [--apply] [--json]")
	}
	root := git("rev-parse", "--show-toplevel")
	if root == "" {
		root, err = os.Getwd()
		if err != nil {
			return err
		}
	}
	root, err = filepath.EvalSymlinks(root)
	if err != nil {
		return err
	}
	src, err := projectMemories(pos[0], root)
	if err != nil {
		return err
	}
	if *project == "" {
		*project = detectGit().project
	}
	if err := checkProject(*project); err != nil {
		return err
	}
	drafts, err := src.read(pos[0], root, *project)
	if err != nil {
		return err
	}
	entries := make([]Entry, len(drafts))
	count := 0
	if len(drafts) > 0 {
		s, _, err := open(*project, *apply)
		var none noJournal
		if err != nil && !errors.As(err, &none) {
			return err
		}
		var results []addResult
		if s != nil {
			defer s.Close()
			results, err = s.addAll(drafts, true, !*apply)
			if err != nil {
				return err
			}
		}
		var saved []pendingEntry
		for i, d := range drafts {
			e := d.Entry
			if results == nil || results[i].Created {
				count++
				if *apply {
					saved = append(saved, pendingEntry{e.ID, e.Title, e.Body})
				} else {
					e.ID = ""
				}
			} else {
				e.ID = results[i].ID
			}
			entries[i] = e
		}
		if len(saved) > 0 {
			indexSaved(s, saved)
		}
	}
	if c.json {
		return emit(map[string]any{"project": *project, "source": src.dir, "preview": !*apply, "new": count, "existing": len(entries) - count, "entries": entries})
	}
	fmt.Printf("%s → %s\n", src.dir, *project)
	for _, e := range entries {
		id := e.ID
		if id == "" {
			id = "new"
		}
		fmt.Printf("%s  %s  %s  %s\n", id, e.TS, filepath.Base(e.Files[0]), e.Title)
	}
	fmt.Printf("%d new, %d existing\n", count, len(entries)-count)
	if !*apply {
		fmt.Println("Preview only. Review full text with --json and save with --apply.")
	}
	return nil
}
