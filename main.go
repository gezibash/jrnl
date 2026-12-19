// jrnl is a per-project journal for coding agents. Entries live in SQLite;
// CLI output is human readable by default with opt-in JSON for agents.
package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

const usageStart = `jrnl — a local journal for this project

  jrnl help agent              short guide to resuming work, finding evidence and logging changes
  jrnl help model              embedding model revision and vector search licenses

  jrnl context [filters] [QUERY]   resume work or find current answers for a task
      --question TEXT          keep current sources with evidence for this question
      --budget N               cap the entire output in characters (default 3200)
      --limit N                at most N distinct sources (default 8)
      --literal | --keyword    find a literal substring or match words without the model
      --changed                notes about files changed in this Git worktree
  jrnl add [flags] [body…]     add an entry (<=1,500 chars, body from args or stdin); prints its ID
      --title T                standalone title, <=160 chars (default: first line of body)
      --kind K                 decision | bug | idea | todo | log | milestone | note (default note)
      --tag T                  required, repeatable (lowercase letters, digits and hyphens)
      --link ID                related entry (ID prefix is enough), repeatable
      --supersedes ID          an earlier entry this one replaces, such as an older decision; repeatable
      --file PATH              file the entry is about, repeatable
      --at WHEN                when it happened (default now), e.g. yesterday
      --open                   track it as open until closed (todo entries start open)
      --key K                  retry a write safely, using a unique event key per project
      --batch                  save a JSON array from stdin atomically (see jrnl help add)
      --author A --session ID  override the detected agent and session
  jrnl import PROVIDER         preview project memories from this checkout
      PROVIDER                 claude | codex | qwen | gemini | cline
      --apply                  save new notes atomically (default preview)
      --json                   show proposed text, paths, dates and existing IDs
  jrnl close ID… [--note TEXT] mark entries closed; the note (<=1,500 chars) is saved as a linked entry
  jrnl link FROM TO            link two entries (FROM relates to TO), or change or remove the link
      --supersedes             FROM replaces TO: TO is shown as superseded
      --rm                     remove ordinary or superseding links in either direction
  jrnl reopen ID…              mark entries open again
  jrnl rm ID…                  delete entries for good and rewrite the database
  jrnl show ID…                print entries as markdown (ID prefix is enough); also read, open
      --thread                 include decision history, resolutions and direct links
  jrnl list [filters]          newest first; --oldest for oldest first
  jrnl search [filters] [QUERY]  keyword + semantic search over entries
      --question TEXT          check this question against hits for QUERY (defaults to TEXT)
      --changed                notes about files changed in this Git worktree
      --newest | --oldest      the latest / the first matches, instead of the best
      --fast                   prefer strong evidence, may return no hits
      --keyword                skip embeddings, keep ranked word and identifier matches
      --literal                exact case-sensitive substring, newest first (no model)
      --min-score S            minimum cosine similarity (0 to 1, use 0 for broad recall)
                              overrides the lookup threshold, keeps --question checks
  jrnl sessions [filters]      recent sessions: last active, how many entries, last title
  jrnl stats [filters]         counts by kind, tag and author (--limit caps each group)
  jrnl insights [filters]      unlinked decisions, bug magnets, stale open work
      --all                    scan every journal under ~/.journal and cross-project echoes
      --section S              decisions | bugs | open | echoes (repeatable; default all)
      --min-sim F              cosine threshold for similar pairs (default 0.82)
      --stale D                age threshold for open items (default 7d)
      --json                   output machine-readable JSON
  jrnl reindex                 embed pending entries with the local model
      --prune                  also delete vectors from older model revisions
  jrnl backup [--all]          consistent copy of this journal, or all under ~/.journal
  jrnl restore [--list] [--yes] [BACKUP]  restore journal.db from a backup (default: newest)
`

const updateHelp = `  jrnl update                  check GitHub releases and upgrade (main or beta channel)
      --channel main|beta      release channel (persisted across updates)
      --check                  check without installing
      --yes                    skip confirmation prompt
      --no-backup              skip automatic backup of ~/.journal/* before upgrading
`

const usageEnd = `  jrnl where                   print this project's journal directory
  jrnl doctor                  check the journal, built-in model and server
  jrnl serve [--background]    keep the search index warm on ~/.journal/.run/jrnl.sock
  jrnl version

filters: --since WHEN  --until WHEN  --on WHEN
         --current (hide replaced entries and old resolutions)  --branch NAME  --exclude ID (repeatable)
         --kind K  --tag T (repeatable, all must match)  --file NAME
         --status open|closed  --session ID|current|last  --author A  --limit N
WHEN, in local time: today, yesterday, 3 days ago, monday, last monday,
         this week, last week, this month, last month, october, 2026-11-18,
         2026-11, 36h, 7d, 2w. --since takes its start, --until its end,
         --on the whole day, week or month.
--session last selects the most recent session other than the caller's.
--file accepts a name, a repository path or a location like src/jobs.go:42.
--project P selects a journal (default from git remote, else directory name).
Use --json with context, add, close, reopen, link, rm, show, list, search, sessions,
stats and insights. Use -- to pass text that starts with a dash.
Run jrnl help COMMAND for details. Start with jrnl help agent.

`

func usage() string {
	if bundledModel != nil {
		return usageStart + "  jrnl update                  disabled in this offline build\n" + usageEnd +
			"Offline build. The model comes with jrnl. No downloads or update checks.\n"
	}
	return usageStart + updateHelp + usageEnd + `Logging and keyword search work offline. Search by meaning runs locally with
BAAI/bge-small-en-v1.5. Download the model once (128 MB) with jrnl reindex
or jrnl serve. JRNL_NO_UPDATE_CHECK=1 disables interactive update checks.
`
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprint(os.Stderr, usage())
		os.Exit(2)
	}
	var c cli
	cmds := map[string]func([]string) error{
		"context": c.cmdContext, "add": c.cmdAdd, "import": c.cmdImport, "show": c.cmdShow, "read": c.cmdShow, "open": c.cmdShow, "list": c.cmdList, "ls": c.cmdList, "search": c.cmdSearch,
		"reindex": cmdReindex, "backup": cmdBackup, "restore": cmdRestore, "update": cmdUpdate, "where": cmdWhere,
		"sessions": c.cmdSessions, "stats": c.cmdStats, "insights": c.cmdInsights, "close": c.cmdClose, "reopen": c.cmdReopen, "link": c.cmdLink, "rm": c.cmdRm,
		"doctor": cmdDoctor, "serve": cmdServe,
	}
	name := os.Args[1]
	if name == "version" || name == "--version" {
		fmt.Println("jrnl", version)
		return
	}
	if name == "help" || name == "-h" || name == "--help" {
		if len(os.Args) > 2 {
			name = os.Args[2]
			switch name {
			case "agent":
				fmt.Print(agentHelp)
				return
			case "model":
				fmt.Printf("https://huggingface.co/%s/tree/%s\n\n%s\nsqlite-vec\n\n%s", localRepo, localRev, modelLicense, vectorLicense)
				return
			}
			if _, ok := cmds[name]; !ok && name != "version" {
				fmt.Fprintf(os.Stderr, "jrnl: unknown command %q\n", name)
				os.Exit(2)
			}
			commandHelp(name)
		} else {
			fmt.Print(usage())
		}
		return
	}
	cmd, ok := cmds[name]
	if !ok {
		fmt.Fprintf(os.Stderr, "jrnl: unknown command %q\n\n%s", name, usage())
		os.Exit(2)
	}
	if err := cmd(os.Args[2:]); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			commandHelp(name)
			return
		}
		if c.json {
			json.NewEncoder(os.Stderr).Encode(map[string]string{"error": err.Error()})
		} else {
			fmt.Fprintln(os.Stderr, "jrnl:", err)
		}
		os.Exit(1)
	}
	if !c.json {
		maybeNotifyUpdate(name)
	}
}

// version is set at release build time: -ldflags "-X main.version=1.0.0".
var version = "dev"

type multi []string

func (m *multi) String() string     { return strings.Join(*m, ",") }
func (m *multi) Set(v string) error { *m = append(*m, v); return nil }

// parse lets flags and positional arguments mix in any order.
func parse(fs *flag.FlagSet, args []string) ([]string, error) {
	var pos []string
	for {
		if err := fs.Parse(args); err != nil {
			// A bad option may precede --json. Still honor the caller's
			// requested error format, unless it was passed as literal text.
			if fs.Lookup("json") != nil && !flagSet(fs, "json") {
				for _, a := range fs.Args() {
					if a == "--" {
						break
					}
					if a == "--json" || a == "-json" || a == "--json=true" {
						fs.Set("json", "true")
						break
					}
				}
			}
			return nil, err
		}
		// flag.Parse consumes the terminator. Do not parse the remainder
		// again, even when more than one argument begins with a dash.
		if n := len(args) - fs.NArg(); n > 0 && args[n-1] == "--" {
			return append(pos, fs.Args()...), nil
		}
		if fs.NArg() == 0 {
			return pos, nil
		}
		pos = append(pos, fs.Arg(0))
		args = fs.Args()[1:]
	}
}

func newFlags(name string) (*flag.FlagSet, *string) {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.Usage = func() {}
	return fs, fs.String("project", "", "project name")
}

func filterFlags(fs *flag.FlagSet) (*Filter, *int) {
	f := &Filter{}
	fs.StringVar(&f.Branch, "branch", "", "")
	fs.Var((*multi)(&f.Exclude), "exclude", "")
	fs.BoolVar(&f.Current, "current", false, "hide superseded entries")
	fs.StringVar(&f.Kind, "kind", "", "")
	fs.StringVar(&f.Session, "session", "", "")
	fs.StringVar(&f.Author, "author", "", "")
	fs.StringVar(&f.Since, "since", "", "")
	fs.StringVar(&f.Until, "until", "", "")
	fs.StringVar(&f.On, "on", "", "")
	fs.StringVar(&f.File, "file", "", "")
	fs.StringVar(&f.Status, "status", "", "")
	fs.Var((*multi)(&f.Tags), "tag", "")
	return f, fs.Int("limit", 20, "")
}

// A portfolio exclusion may belong to another project. Resolve prefixes
// independently in each journal, retaining ambiguity errors.
func (f *Filter) resolve(s *Store, me string, portfolio bool) error {
	var excluded []string
	for _, id := range f.Exclude {
		if len(id) == 26 {
			excluded = append(excluded, strings.ToUpper(id))
			continue
		}
		full, err := s.Resolve(id)
		if portfolio && errors.Is(err, errNoEntry) {
			continue
		}
		if err != nil {
			return fmt.Errorf("--exclude: %w", err)
		}
		excluded = append(excluded, full)
	}
	f.Exclude = excluded
	if f.Session == "current" {
		if me == "" {
			return errors.New("no current agent session, use --session ID")
		}
		f.Session = me
	} else if f.Session == "last" {
		id, err := s.LastSession(me)
		if err != nil {
			return err
		}
		f.Session = id
	}
	return nil
}

// noJournal: the project has no journal yet. Only writes start one;
// a command that reads must not leave an empty journal behind.
type noJournal struct{ project string }

func (n noJournal) Error() string {
	return "no journal for " + n.project + " yet (`jrnl add` starts one)"
}

func checkProject(p string) error {
	if p == "" || p != slug(p) {
		return fmt.Errorf("--project must be lowercase letters, digits and hyphens, not %q", p)
	}
	return nil
}

// open opens the project's journal. create is for writes.
func open(project string, create bool) (*Store, gitInfo, error) {
	g := detectGit()
	if project == "" {
		project = g.project
	}
	if err := checkProject(project); err != nil {
		return nil, g, err
	}
	g.project = project
	if _, err := os.Stat(filepath.Join(journalHome(), project, "journal.db")); err != nil && !create {
		if !errors.Is(err, os.ErrNotExist) {
			return nil, g, err
		}
		return nil, g, noJournal{project}
	}
	s, err := Open(project)
	return s, g, err
}

func (c *cli) cmdShow(args []string) error {
	fs, project := c.flags("show")
	thread := fs.Bool("thread", false, "")
	ids, err := parse(fs, args)
	if err != nil {
		return err
	}
	if len(ids) == 0 {
		return fmt.Errorf("show: give at least one entry ID")
	}
	s, g, err := open(*project, false)
	if err != nil {
		return err
	}
	defer s.Close()
	for i, p := range ids {
		if ids[i], err = s.Resolve(p); err != nil {
			return err
		}
	}
	if *thread {
		if len(ids) != 1 {
			return errors.New("show --thread takes one entry ID")
		}
		ids, err = s.thread(ids[0])
		if err != nil {
			return err
		}
	}
	entries, err := s.getMany(ids)
	if err != nil {
		return err
	}
	if len(entries) != len(ids) {
		return errors.New("an entry was removed while reading")
	}
	if c.json {
		return emit(map[string]any{"project": g.project, "entries": entries})
	}
	for i, e := range entries {
		if i > 0 {
			fmt.Println()
		}
		printEntry(e)
	}
	return nil
}

// printEntry writes the entry as markdown: its metadata in a YAML front
// matter block, then the body exactly as it was written.
func printEntry(e Entry) {
	var b strings.Builder
	field := func(k, v string) { fmt.Fprintf(&b, "%s: %s\n", k, v) }
	list := func(k string, vs []string) {
		if len(vs) > 0 {
			field(k, "["+strings.Join(vs, ", ")+"]")
		}
	}
	b.WriteString("---\n")
	field("id", e.ID)
	field("title", yamlString(e.Title))
	field("time", fmt.Sprintf("%s (%s)", localTime(e.TS), ago(e.TS)))
	field("kind", e.Kind)
	field("author", yamlString(e.Author))
	if e.Status != "" {
		field("status", e.Status)
	}
	if e.Status == "closed" {
		field("closed", fmt.Sprintf("%s (%s)", localTime(e.ClosedAt), ago(e.ClosedAt)))
		if e.ClosedBy != "" {
			field("closed_by", e.ClosedBy)
		}
	}
	list("tags", e.Tags)
	list("supersedes", e.Supersedes)
	list("superseded_by", e.SupersededBy)
	list("links", e.Links)
	list("closes", e.Closes)
	list("linked_from", e.LinkedFrom)
	files := make([]string, len(e.Files))
	for i, f := range e.Files {
		files[i] = yamlString(f)
	}
	list("files", files)
	if e.Branch != "" {
		field("branch", yamlString(e.Branch))
	}
	if e.Commit != "" {
		field("commit", e.Commit)
	}
	if e.Session != "" {
		field("session", yamlString(e.Session))
	}
	b.WriteString("---\n")
	if body := strings.TrimSpace(e.Body); body != "" {
		b.WriteString("\n" + body + "\n")
	}
	fmt.Print(b.String())
}

// yamlString quotes free text for the front matter. A JSON string is valid
// YAML, and quoting every value keeps titles like "true", "null" or "2026"
// from reading as a bool, null or number.
func yamlString(s string) string {
	q, _ := json.Marshal(s)
	return string(q)
}

func summaryLine(e Entry) string {
	line := fmt.Sprintf("%s  %-8s  %-9s %s", e.ID, ago(e.TS), e.Kind, e.Title)
	if e.Status != "" {
		line += "  [" + e.Status + "]"
	}
	if len(e.SupersededBy) > 0 {
		line += "  [superseded by " + strings.Join(e.SupersededBy, ", ") + "]"
	}
	if e.ClosedBy != "" {
		line += "  [resolution " + e.ClosedBy + "]"
	}
	for _, t := range e.Tags {
		line += " #" + t
	}
	return line
}

func (c *cli) cmdList(args []string) error {
	fs, project := c.flags("list")
	f, limit := filterFlags(fs)
	oldest := fs.Bool("oldest", false, "")
	if err := parseNoArgs(fs, args, limit); err != nil {
		return err
	}
	s, g, err := open(*project, false)
	if err != nil {
		return err
	}
	defer s.Close()
	if err := f.resolve(s, currentSession(), false); err != nil {
		return err
	}
	es, err := s.List(*f, *limit, *oldest)
	if err != nil {
		return err
	}
	if c.json {
		return emit(map[string]any{"project": g.project, "entries": array(es)})
	}
	for _, e := range es {
		fmt.Println(summaryLine(e))
	}
	return nil
}

func (c *cli) cmdSessions(args []string) error {
	fs, project := c.flags("sessions")
	f, limit := filterFlags(fs)
	if err := parseNoArgs(fs, args, limit); err != nil {
		return err
	}
	s, g, err := open(*project, false)
	if err != nil {
		return err
	}
	defer s.Close()
	if err := f.resolve(s, currentSession(), false); err != nil {
		return err
	}
	ss, err := s.Sessions(*f, *limit)
	if err != nil {
		return err
	}
	me := currentSession()
	if c.json {
		return emit(map[string]any{"project": g.project, "current_session": me, "sessions": array(ss)})
	}
	for _, si := range ss {
		mark := ""
		if si.ID == me {
			mark = "  (this session)"
		}
		fmt.Printf("%s  %-8s  %3d entries  last: %s%s\n", si.ID, ago(si.Last), si.Entries, si.LastTitle, mark)
	}
	return nil
}

func (c *cli) cmdStats(args []string) error {
	fs, project := c.flags("stats")
	f, limit := filterFlags(fs)
	if err := parseNoArgs(fs, args, limit); err != nil {
		return err
	}
	s, g, err := open(*project, false)
	if err != nil {
		return err
	}
	defer s.Close()
	if err := f.resolve(s, currentSession(), false); err != nil {
		return err
	}
	total, first, last, by, err := s.Stats(*f)
	if err != nil {
		return err
	}
	if flagSet(fs, "limit") {
		for name, counts := range by {
			by[name] = counts[:min(*limit, len(counts))]
		}
	}
	if c.json {
		return emit(map[string]any{"project": g.project, "total": total, "first": first, "last": last, "by": by})
	}
	fmt.Printf("%d entries", total)
	if total > 0 {
		fmt.Printf(", %s → %s", localTime(first), localTime(last))
	}
	fmt.Println()
	for _, name := range []string{"kind", "tag", "author"} {
		var parts []string
		for _, c := range by[name] {
			parts = append(parts, fmt.Sprintf("%s %d", c.Key, c.N))
		}
		if len(parts) > 0 {
			fmt.Printf("by %s: %s\n", name, strings.Join(parts, ", "))
		}
	}
	return nil
}

func cmdReindex(args []string) error {
	fs, project := newFlags("reindex")
	prune := fs.Bool("prune", false, "")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	s, _, err := open(*project, false)
	if err != nil {
		return err
	}
	defer s.Close()
	embedded, waiting, lastErr, err := embedPending(s, "", false, true, false)
	if err != nil {
		return err
	}
	fmt.Printf("embedded %d pending entry(ies)", embedded)
	if waiting > 0 {
		fmt.Printf(", %d still pending (%v)", waiting, lastErr)
	}
	fmt.Println()
	if *prune {
		unused, err := s.Unused(localID)
		if err != nil {
			return err
		}
		if err := s.Prune(localID); err != nil {
			return err
		}
		for _, u := range unused {
			fmt.Printf("removed %d vector(s) from %s\n", u.N, u.Key)
		}
	}
	return nil
}

func cmdBackup(args []string) error {
	fs, project := newFlags("backup")
	all := fs.Bool("all", false, "")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	if *all {
		paths, err := BackupAll()
		for _, p := range paths {
			fmt.Println(p)
		}
		return err
	}
	s, _, err := open(*project, false)
	if err != nil {
		return err
	}
	defer s.Close()
	dst, err := s.Backup()
	if err != nil {
		return err
	}
	fmt.Println(dst)
	return nil
}

func cmdRestore(args []string) error {
	fs, project := newFlags("restore")
	list := fs.Bool("list", false, "")
	yes := fs.Bool("yes", false, "")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	p := *project
	if p == "" {
		p = detectGit().project
	}
	if err := checkProject(p); err != nil {
		return err
	}
	if *list {
		baks, err := ListBackups(p)
		if err != nil {
			return err
		}
		if len(baks) == 0 {
			fmt.Printf("no backups found for %s\n", p)
			return nil
		}
		for _, b := range baks {
			fmt.Printf("%-36s  schema v%d  %8d B  %s\n", b.Name, b.Schema, b.Size, b.ModTime.Local().Format("2006-01-02 15:04:05"))
		}
		return nil
	}
	if len(pos) > 1 {
		return fmt.Errorf("restore: give at most one backup path or filename")
	}
	target := ""
	label := "newest backup"
	if len(pos) == 1 {
		target = pos[0]
		label = target
	} else if baks, err := ListBackups(p); err == nil && len(baks) > 0 {
		target = baks[0].Path
		label = fmt.Sprintf("%s (schema v%d)", baks[0].Name, baks[0].Schema)
	}
	if !*yes {
		fmt.Printf("Restore %s from %s? Current journal.db will be backed up first. [y/N] ", p, label)
		line, _ := bufio.NewReader(os.Stdin).ReadString('\n')
		ans := strings.TrimSpace(strings.ToLower(line))
		if ans != "y" && ans != "yes" {
			fmt.Println("cancelled")
			return nil
		}
	}
	safety, ver, err := Restore(p, target)
	if err != nil {
		return err
	}
	if safety != "" {
		fmt.Printf("saved current database to %s\n", safety)
	}
	fmt.Printf("restored %s (schema v%d)\n", p, ver)
	if ver < schemaVersion {
		fmt.Fprintf(os.Stderr, "jrnl: note: schema is v%d; running v%s commands on %s will re-upgrade it\n", ver, strings.TrimPrefix(version, "v"), p)
	}
	return nil
}

func cmdWhere(args []string) error {
	fs, project := newFlags("where")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	p := *project
	if p == "" {
		p = detectGit().project
	}
	if err := checkProject(p); err != nil {
		return err
	}
	fmt.Println(filepath.Join(journalHome(), p))
	return nil
}

type gitInfo struct{ project, branch, commit string }

func git(args ...string) string {
	out, err := exec.Command("git", args...).Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

// detectGit names the project after its origin remote, so every worktree and
// clone of one repository shares a journal. It reads .git itself: each git
// process costs 70-180 ms on a Mac with endpoint security, three of them per
// command. A .git file (a linked worktree or a submodule) points at the
// repository's git directory. Only what it can't read falls back to git.
func detectGit() gitInfo {
	wd, _ := os.Getwd()
	for dir := wd; ; dir = filepath.Dir(dir) {
		gd := filepath.Join(dir, ".git")
		if st, err := os.Stat(gd); err == nil {
			if st.IsDir() {
				return readGitDir(dir, gd, gd)
			}
			if gd, common, ok := linkedGitDir(dir, gd); ok {
				return readGitDir(dir, gd, common)
			}
			break
		}
		if filepath.Dir(dir) == dir {
			break
		}
	}
	g := gitInfo{branch: git("branch", "--show-current"), commit: git("rev-parse", "--short", "HEAD")}
	if r := git("remote", "get-url", "origin"); r != "" {
		g.project = slugFromRemote(r)
	} else if top := git("rev-parse", "--show-toplevel"); top != "" {
		g.project = slug(filepath.Base(top))
	} else {
		g.project = slug(filepath.Base(wd))
	}
	return g
}

// linkedGitDir follows a .git file ("gitdir: <path>") to the worktree's own
// git directory, and its commondir file to the directory shared by every
// worktree, which holds config and refs. A submodule has no commondir.
func linkedGitDir(top, file string) (gd, common string, ok bool) {
	b, err := os.ReadFile(file)
	if err != nil {
		return "", "", false
	}
	gd, ok = strings.CutPrefix(strings.TrimSpace(string(b)), "gitdir: ")
	if !ok {
		return "", "", false
	}
	if !filepath.IsAbs(gd) {
		gd = filepath.Join(top, gd)
	}
	common = gd
	if c, err := os.ReadFile(filepath.Join(gd, "commondir")); err == nil {
		common = strings.TrimSpace(string(c))
		if !filepath.IsAbs(common) {
			common = filepath.Join(gd, common)
		}
	}
	if _, err := os.Stat(filepath.Join(gd, "HEAD")); err != nil {
		return "", "", false
	}
	return gd, common, true
}

// readGitDir reads the origin URL, branch and commit of the checkout at top:
// HEAD from its git directory gd, config and refs from common.
func readGitDir(top, gd, common string) gitInfo {
	g := gitInfo{project: slug(filepath.Base(top))}
	if url := originURL(common); url != "" {
		g.project = slugFromRemote(url)
	}
	head, _ := os.ReadFile(filepath.Join(gd, "HEAD"))
	ref, isRef := strings.CutPrefix(strings.TrimSpace(string(head)), "ref: ")
	sha := ref
	if isRef {
		g.branch = strings.TrimPrefix(ref, "refs/heads/")
		if sha = resolveRef(gd, ref); sha == "" && common != gd {
			sha = resolveRef(common, ref)
		}
	}
	if len(sha) >= 7 {
		g.commit = sha[:7]
	}
	return g
}

// originURL is the url of [remote "origin"] in the repository's config.
func originURL(gd string) string {
	b, err := os.ReadFile(filepath.Join(gd, "config"))
	if err != nil {
		return ""
	}
	inOrigin := false
	for _, line := range strings.Split(string(b), "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "[") {
			inOrigin = line == `[remote "origin"]`
			continue
		}
		if k, v, ok := strings.Cut(line, "="); inOrigin && ok && strings.TrimSpace(k) == "url" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

// resolveRef finds the commit a ref names, loose or in packed-refs; "" for
// a branch with no commits yet.
func resolveRef(gd, ref string) string {
	if b, err := os.ReadFile(filepath.Join(gd, filepath.FromSlash(ref))); err == nil {
		return strings.TrimSpace(string(b))
	}
	b, _ := os.ReadFile(filepath.Join(gd, "packed-refs"))
	for _, line := range strings.Split(string(b), "\n") {
		if sha, name, ok := strings.Cut(strings.TrimSpace(line), " "); ok && name == ref {
			return sha
		}
	}
	return ""
}

func slugFromRemote(r string) string {
	r = strings.TrimSuffix(strings.TrimSuffix(r, "/"), ".git")
	parts := strings.FieldsFunc(r, func(c rune) bool { return c == '/' || c == ':' })
	if len(parts) >= 2 {
		return slug(parts[len(parts)-2] + "-" + parts[len(parts)-1])
	}
	return slug(r)
}

func slug(s string) string {
	var b strings.Builder
	dash := false
	for _, c := range strings.ToLower(s) {
		if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') {
			b.WriteRune(c)
			dash = false
		} else if !dash && b.Len() > 0 {
			b.WriteByte('-')
			dash = true
		}
	}
	return strings.TrimSuffix(b.String(), "-")
}

// A Codex thread survives process restarts. Prefer it to the transient
// session ID. Use an explicit Claude session in a nested Claude process.
func currentSession() string {
	for _, name := range []string{"CLAUDE_CODE_SESSION_ID", "CODEX_THREAD_ID", "CODEX_SESSION_ID"} {
		if id := os.Getenv(name); id != "" {
			return id
		}
	}
	return ""
}

func defaultAuthor() string {
	if os.Getenv("CLAUDECODE") != "" || os.Getenv("CLAUDE_CODE_SESSION_ID") != "" {
		return "claude"
	}
	if currentSession() != "" {
		return "codex"
	}
	return "me"
}

func firstLine(body string) string {
	line, _, _ := strings.Cut(body, "\n")
	line = strings.TrimSpace(strings.TrimLeft(line, "# "))
	if line == "" {
		return "untitled"
	}
	return truncate(line, 80)
}

func oneLine(s string) string { return strings.Join(strings.Fields(s), " ") }

func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n]) + "…"
}

func localTime(ts string) string {
	t, err := time.Parse(time.RFC3339, ts)
	if err != nil {
		return ts
	}
	return t.Local().Format("2006-01-02 15:04")
}

func isTerminal(f *os.File) bool {
	st, err := f.Stat()
	return err == nil && st.Mode()&os.ModeCharDevice != 0
}

// cmdDoctor checks the journal, the built-in embedding model, mise shims
// and jrnl serve.
func cmdDoctor(args []string) error {
	fs, project := newFlags("doctor")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	// Works before the first entry too: it is how setup is checked.
	s, g, err := open(*project, false)
	var none noJournal
	if err != nil && !errors.As(err, &none) {
		return err
	}
	total, waiting := 0, 0
	var unused []Count
	if s != nil {
		defer s.Close()
		if unused, err = s.Unused(localID); err != nil {
			return err
		}
		if total, _, _, _, err = s.Stats(Filter{}); err != nil {
			return err
		}
		if waiting, err = s.Waiting(localID); err != nil {
			return err
		}
	}
	row := func(name string, on bool, what, howTo string) {
		state := "on "
		if !on {
			state = "off"
		}
		fmt.Printf("%-10s %s  %s\n", name, state, what)
		if howTo != "" {
			label := "to turn on:"
			if on {
				label = "using:"
			}
			fmt.Printf("%-10s      %s %s\n", "", label, howTo)
		}
	}
	fmt.Printf("journal    %s: %d entries", filepath.Join(journalHome(), g.project), total)
	if s == nil {
		fmt.Print(" (`jrnl add` starts it)")
	}
	if waiting > 0 {
		fmt.Printf(", %d item(s) waiting for `jrnl reindex`", waiting)
	}
	fmt.Println()
	for _, u := range unused {
		fmt.Printf("%-10s %d vector(s) from %s, which is no longer used; `jrnl reindex --prune` deletes them\n", "", u.N, u.Key)
	}
	row("basics", true, "add, list, show, keyword search, stats, close", "")
	if p, err := exec.LookPath("jrnl"); err == nil {
		if isMiseShim(p) {
			fmt.Printf("%-10s %s is a mise shim: it runs mise before every call (100-300 ms).\n", "speed", p)
			fmt.Printf("%-10s      put the real binary on PATH: mise settings set activate_shims false,\n", "")
			fmt.Printf("%-10s      and mise activate in your shell (see the README)\n", "")
		}
	}
	embedOn, how := embedStatus()
	row("embedding", embedOn, "search by meaning, not only exact words", how)
	running, emb, ok := runningServer(socketPath())
	how = "`jrnl serve --background`; jrnl add starts it when entries wait for the embedding model"
	if ok {
		how = "server " + running + " running at " + socketPath()
		if running == version && emb != localID {
			how += ", embedding with " + emb
		}
	}
	row("serve", ok, "searches from memory in milliseconds, for coding-agent hooks", how)
	upOn, upWhat, upHow := updateStatus()
	row("update", upOn, upWhat, upHow)
	if waiting > 0 {
		fmt.Println("\nRun `jrnl reindex` to embed pending entries.")
	}
	return nil
}

func embedStatus() (bool, string) {
	if !localDownloaded() {
		return false, "run `jrnl reindex` once: it downloads " + localModel + " (" + localSize + ") and embeds what waited"
	}
	if _, err := embedTexts([]string{"jrnl doctor"}, false, false); err != nil {
		return false, err.Error()
	}
	if bundledModel != nil {
		return true, localModel + " bundled with jrnl (cache " + localDir() + ")"
	}
	return true, localModel + " in this binary (" + localDir() + ")"
}

// isMiseShim says the jrnl at p runs mise first: a link to the mise binary,
// or a script that calls it.
func isMiseShim(p string) bool {
	real, err := filepath.EvalSymlinks(p)
	if err != nil {
		return false
	}
	if filepath.Base(real) == "mise" {
		return true
	}
	f, err := os.Open(real)
	if err != nil {
		return false
	}
	defer f.Close()
	head := make([]byte, 512)
	n, _ := io.ReadFull(f, head)
	return strings.HasPrefix(string(head[:n]), "#!") && miseCommand.Match(head[:n])
}

// miseCommand is a call to the mise binary: "mise x", "/path/to/mise exec",
// not a path through mise's install folder.
var miseCommand = regexp.MustCompile(`(^|[\s/"'])mise(\s|["']|$)`)
