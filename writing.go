package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"unicode/utf8"
)

var kinds = []string{"decision", "bug", "idea", "todo", "log", "milestone", "note"}

const (
	maxEntryRunes = 1500
	maxTitleRunes = 160
)

var continuationTitleRe = regexp.MustCompile(
	`(?i)(?:\b(?:part|pt\.?)\s*\d+\b|\bcontinued\b|\bcont'd\b|\bcont\.(?:$|\s|[\)\]\-:;,\.])|^\s*\[\d+\s*/\s*\d+\]|\[\d+\s*/\s*\d+\]\s*$)`,
)

// addInput describes the content an agent controls. Session, author and
// project apply to the entire invocation. A missing key means an ordinary
// write, but an explicitly empty key must never silently disable retries.
type addInput struct {
	Key        *string  `json:"key"`
	Title      string   `json:"title"`
	Body       string   `json:"body"`
	Kind       string   `json:"kind"`
	At         string   `json:"at"`
	Open       bool     `json:"open"`
	Tags       []string `json:"tags"`
	Files      []string `json:"files"`
	Links      []string `json:"links"`
	Supersedes []string `json:"supersedes"`
}

func (c *cli) cmdAdd(args []string) error {
	fs, project := c.flags("add")
	var in addInput
	batch := fs.Bool("batch", false, "")
	key := fs.String("key", "", "")
	author := fs.String("author", defaultAuthor(), "")
	session := fs.String("session", currentSession(), "")
	fs.StringVar(&in.Title, "title", "", "")
	fs.StringVar(&in.Kind, "kind", "note", "")
	fs.StringVar(&in.At, "at", "", "")
	fs.BoolVar(&in.Open, "open", false, "")
	fs.Var((*multi)(&in.Tags), "tag", "")
	fs.Var((*multi)(&in.Links), "link", "")
	fs.Var((*multi)(&in.Supersedes), "supersedes", "")
	fs.Var((*multi)(&in.Files), "file", "")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}

	var inputs []addInput
	if *batch {
		if len(pos) > 0 {
			return errors.New("add --batch reads a JSON array on stdin, without positional arguments")
		}
		var conflict string
		fs.Visit(func(f *flag.Flag) {
			switch f.Name {
			case "batch", "json", "project", "author", "session":
			default:
				conflict = f.Name
			}
		})
		if conflict != "" {
			return fmt.Errorf("add --batch: specify --%s in each JSON entry", conflict)
		}
		if isTerminal(os.Stdin) {
			return errors.New("add --batch expects a JSON array on stdin")
		}
		inputs, err = readBatch(os.Stdin)
		if err != nil {
			return err
		}
	} else {
		if flagSet(fs, "key") {
			in.Key = key
		}
		in.Body = strings.Join(pos, " ")
		if in.Body == "" && !isTerminal(os.Stdin) {
			b, err := io.ReadAll(os.Stdin)
			if err != nil {
				return err
			}
			in.Body = string(b)
		}
		inputs = []addInput{in}
	}

	s, g, err := open(*project, false)
	var none noJournal
	if err != nil && !errors.As(err, &none) {
		return err
	}
	if s != nil {
		defer s.Close()
	}
	// Timestamps have second precision. Allocate IDs in order so members
	// written together keep their input order when sorted by (time, ID).
	ids := make([]string, len(inputs))
	for i := range ids {
		ids[i] = newID()
	}
	slices.Sort(ids)
	drafts := make([]draft, len(inputs))
	for i, item := range inputs {
		d, err := item.prepare(s)
		if err != nil {
			return entryError(*batch, i, err)
		}
		d.ID, d.Project, d.Author, d.Session = ids[i], g.project, *author, *session
		d.Branch, d.Commit = g.branch, g.commit
		drafts[i] = d
	}
	if s == nil {
		// Do not create a journal for a dangling reference.
		keys := map[string]string{}
		for i, d := range drafts {
			if err := d.resolveLinks(nil, keys); err != nil {
				return entryError(*batch, i, err)
			}
			if d.key != "" {
				keys[d.key] = d.ID
			}
		}
		s, _, err = open(g.project, true)
		if err != nil {
			return err
		}
		defer s.Close()
	}
	results, err := s.addAll(drafts, *batch, false)
	if err != nil {
		return err
	}
	// A committed write must return an ID even if later indexing fails.
	if c.json {
		if *batch {
			err = emit(map[string]any{"project": g.project, "results": results})
		} else {
			err = emit(struct {
				Project string `json:"project"`
				addResult
			}{g.project, results[0]})
		}
		if err != nil {
			return err
		}
	} else {
		for _, r := range results {
			fmt.Println(r.ID)
			printWarnings(r.Warnings)
		}
	}
	var saved []pendingEntry
	for i, result := range results {
		if !result.Created {
			continue
		}
		e := drafts[i].Entry
		if !*batch && !c.json && e.Kind == "decision" && len(e.Supersedes) == 0 {
			suggestSupersedes(e)
		}
		saved = append(saved, pendingEntry{e.ID, e.Title, e.Body})
	}
	indexSaved(s, saved)
	return nil
}

func readBatch(r io.Reader) ([]addInput, error) {
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	token, err := dec.Token()
	if err != nil || token != json.Delim('[') {
		return nil, errors.New("add --batch expects a JSON array on stdin")
	}
	var inputs []addInput
	for dec.More() {
		var item addInput
		if err := dec.Decode(&item); err != nil {
			return nil, entryError(true, len(inputs), err)
		}
		inputs = append(inputs, item)
	}
	if _, err := dec.Token(); err != nil {
		return nil, fmt.Errorf("add --batch: %w", err)
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, errors.New("add --batch: unexpected input after the JSON array")
	}
	if len(inputs) == 0 {
		return nil, errors.New("add --batch needs at least one entry")
	}
	return inputs, nil
}

func entryError(batch bool, i int, err error) error {
	if batch {
		return fmt.Errorf("add --batch entry %d: %w", i+1, err)
	}
	return err
}

func (in addInput) prepare(s *Store) (draft, error) {
	var d draft
	if in.Key != nil {
		if strings.TrimSpace(*in.Key) == "" {
			return d, errors.New("--key cannot be blank")
		}
		d.key = *in.Key
	}
	d.at = in.At
	d.Kind = in.Kind
	if d.Kind == "" {
		d.Kind = "note"
	}
	d.Body = strings.TrimSpace(in.Body)
	d.Title = strings.TrimSpace(in.Title)
	explicitTitle := d.Title != ""
	if d.Body == "" && !explicitTitle {
		return d, errors.New("empty entry: give a body as arguments or on stdin")
	}
	if !explicitTitle {
		d.Title = firstLine(d.Body)
	} else if strings.ContainsAny(d.Title, "\r\n") {
		return d, errors.New("--title must fit on one line")
	} else if n := utf8.RuneCountInString(d.Title); n > maxTitleRunes {
		return d, fmt.Errorf("--title is %d characters (max %d)", n, maxTitleRunes)
	}
	if m := continuationTitleRe.FindString(d.Title); m != "" {
		return d, fmt.Errorf("--title %q looks like a continuation (%q): give each entry a standalone title for one fact and connect related entries with --link", d.Title, strings.TrimSpace(m))
	}
	if n := entryRunes(d.Title, d.Body, explicitTitle); n > maxEntryRunes {
		return d, fmt.Errorf("entry is %d characters (max %d): one fact per entry; split this into separate entries with standalone titles and connect them with --link", n, maxEntryRunes)
	}
	if !slices.Contains(kinds, d.Kind) {
		return d, fmt.Errorf("--kind is one of %s, not %q", strings.Join(kinds, ", "), d.Kind)
	}
	ts := now()
	if d.at != "" {
		sp, err := parseWhen(d.at, ts)
		if err != nil {
			return d, fmt.Errorf("--at: %w", err)
		}
		ts = sp.start
	}
	if len(in.Tags) == 0 {
		if s != nil {
			counts, err := tagCounts(s.db)
			if err != nil {
				return d, err
			}
			if len(counts) > 0 {
				return d, fmt.Errorf("--tag is required (existing: %s)", formatTagCounts(counts, 12))
			}
		}
		return d, errors.New("--tag is required (give at least one lowercase area, e.g. --tag auth)")
	}
	stemSeen := map[string]string{}
	for _, raw := range in.Tags {
		t := strings.TrimPrefix(raw, "#")
		if t == "" || t != slug(t) {
			if hint := slug(t); hint != "" {
				return d, fmt.Errorf("--tag must be lowercase letters, digits and hyphens (e.g. %q), not %q", hint, raw)
			}
			return d, fmt.Errorf("--tag must be lowercase letters, digits and hyphens, not %q", raw)
		}
		if slices.Contains(d.Tags, t) {
			continue
		}
		st := tagStem(t)
		if prev, ok := stemSeen[st]; ok {
			return d, fmt.Errorf("--tag %q duplicates %q; keep one tag form", t, prev)
		}
		stemSeen[st] = t
		d.Tags = append(d.Tags, t)
	}
	for _, file := range in.Files {
		if strings.TrimSpace(file) == "" {
			return d, errors.New("--file cannot be blank")
		}
	}
	d.TS = utc(ts)
	d.Files, d.Links, d.Supersedes = in.Files, in.Links, in.Supersedes
	if in.Open || d.Kind == "todo" {
		d.Status = "open"
	}
	return d, nil
}

func entryRunes(title, body string, explicitTitle bool) int {
	bn := utf8.RuneCountInString(body)
	if !explicitTitle || body == "" {
		return max(utf8.RuneCountInString(title), bn)
	}
	if strings.HasPrefix(body, title) {
		return bn
	}
	return utf8.RuneCountInString(title) + bn
}

// tagStem stems each hyphen-separated word twice so inflections and suffixes
// such as deploy, deploys and deployment collapse to one key.
func tagStem(tag string) string {
	parts := strings.Split(tag, "-")
	for i, p := range parts {
		parts[i] = stem(stem(p))
	}
	return strings.Join(parts, "-")
}

func formatTagCounts(cs []Count, limit int) string {
	n := min(limit, len(cs))
	parts := make([]string, n)
	for i := range n {
		parts[i] = fmt.Sprintf("%s %d", cs[i].Key, cs[i].N)
	}
	return strings.Join(parts, ", ")
}

func similarTags(tag string, existing []Count, limit int) []Count {
	type scored struct {
		c    Count
		dist int
	}
	var matches []scored
	tr := []rune(tag)
	for _, c := range existing {
		er := []rune(c.Key)
		pref := commonPrefixLen(tr, er)
		dist := runeEditDistance(tr, er)
		maxLen := max(len(tr), len(er))
		closeDist := (maxLen >= 4 && maxLen <= 5 && dist == 1) || (maxLen >= 6 && dist <= 2)
		if pref >= 4 || closeDist {
			matches = append(matches, scored{c: c, dist: dist})
		}
	}
	slices.SortStableFunc(matches, func(a, b scored) int {
		if a.dist != b.dist {
			return a.dist - b.dist
		}
		return b.c.N - a.c.N
	})
	out := make([]Count, 0, min(limit, len(matches)))
	for i := 0; i < len(matches) && i < limit; i++ {
		out = append(out, matches[i].c)
	}
	return out
}

func commonPrefixLen(a, b []rune) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

func runeEditDistance(a, b []rune) int {
	prev := make([]int, len(b)+1)
	curr := make([]int, len(b)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(a); i++ {
		curr[0] = i
		for j := 1; j <= len(b); j++ {
			cost := 1
			if a[i-1] == b[j-1] {
				cost = 0
			}
			curr[j] = min(prev[j]+1, curr[j-1]+1, prev[j-1]+cost)
		}
		prev, curr = curr, prev
	}
	return prev[len(b)]
}

// suggestSupersedes lists earlier decisions like e, so the agent that wrote
// it can say which one it replaces while it still knows. It asks a running
// jrnl serve (a search there takes about a millisecond) and stays quiet
// without one; it never links anything itself, since a wrong supersedes
// link hides a decision that still holds.
func suggestSupersedes(e Entry) {
	q := truncate(e.Title+"\n"+e.Body, 500)
	v := url.Values{"project": {e.Project}, "q": {q}, "kind": {"decision"}, "current": {"true"}, "limit": {"3"}, "exclude": {e.ID}}
	r, err := socketClient(socketPath()).Get("http://jrnl/search?" + v.Encode())
	if err != nil {
		return
	}
	defer r.Body.Close()
	b, _ := io.ReadAll(r.Body)
	if r.StatusCode != http.StatusOK || strings.TrimSpace(string(b)) == "" {
		return
	}
	fmt.Fprintf(os.Stderr, "jrnl: earlier decisions like this one. If it replaces one, run: jrnl link %s <ID> --supersedes\n%s",
		e.ID, b)
}

func (c *cli) cmdLink(args []string) error {
	fs, project := c.flags("link")
	supersedes := fs.Bool("supersedes", false, "")
	rm := fs.Bool("rm", false, "")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	if *rm && *supersedes {
		return errors.New("link: pick one of --rm and --supersedes")
	}
	if len(pos) != 2 {
		return fmt.Errorf("link: give two entry IDs, FROM and TO")
	}
	s, g, err := open(*project, false)
	if err != nil {
		return err
	}
	defer s.Close()
	from, err := s.Resolve(pos[0])
	if err != nil {
		return err
	}
	to, err := s.Resolve(pos[1])
	if err != nil {
		return err
	}
	if *rm {
		found, err := s.Unlink(from, to)
		if err != nil {
			return err
		}
		if !found {
			return fmt.Errorf("link: %s and %s have no removable link", from, to)
		}
	}
	typ := "relates"
	if *supersedes {
		typ = "supersedes"
	}
	if *rm {
		typ = "unlinked"
	} else if err := s.Link(from, to, typ); err != nil {
		return err
	}
	if c.json {
		return emit(map[string]any{"project": g.project, "from": from, "to": to, "type": typ})
	}
	fmt.Printf("%s  %s  %s\n", from, typ, to)
	return nil
}

// cmdRm deletes entries for good: the way out when a secret, or something
// wrong, was written down. Backups made earlier keep their copies.
func (c *cli) cmdRm(args []string) error {
	fs, project := c.flags("rm")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	if len(pos) == 0 {
		return fmt.Errorf("rm: give at least one entry ID")
	}
	s, g, err := open(*project, false)
	if err != nil {
		return err
	}
	defer s.Close()
	var ids, titles []string
	for _, p := range pos {
		id, err := s.Resolve(p)
		if err != nil {
			return err
		}
		e, err := s.Get(id)
		if err != nil {
			return err
		}
		if slices.Contains(ids, id) {
			continue
		}
		ids, titles = append(ids, id), append(titles, e.Title)
	}
	if err := s.Remove(ids); err != nil {
		return err
	}
	if !c.json {
		for i, id := range ids {
			fmt.Printf("%s  removed  %s\n", id, titles[i])
		}
	}
	if bs, _ := filepath.Glob(filepath.Join(s.dir, "backups", "*.db")); len(bs) > 0 {
		fmt.Fprintf(os.Stderr, "jrnl: %d backup(s) in %s may still hold them\n", len(bs), filepath.Join(s.dir, "backups"))
	}
	if c.json {
		return emit(map[string]any{"project": g.project, "removed": ids})
	}
	return nil
}

func (c *cli) cmdClose(args []string) error {
	fs, project := c.flags("close")
	note := fs.String("note", "", "")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	return c.setStatus(*project, pos, "closed", *note)
}

func (c *cli) cmdReopen(args []string) error {
	fs, project := c.flags("reopen")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	return c.setStatus(*project, pos, "open", "")
}

// setStatus closes or reopens entries. A closing note becomes its own entry
// linked to them, so how something was resolved stays searchable.
func (c cli) setStatus(project string, prefixes []string, status, note string) error {
	if len(prefixes) == 0 {
		return fmt.Errorf("give at least one entry ID")
	}
	note = strings.TrimSpace(note)
	if n := utf8.RuneCountInString(note); n > maxEntryRunes {
		return fmt.Errorf("--note is %d characters (max %d): keep the closing note concise and add separate linked entries with --link", n, maxEntryRunes)
	}
	s, g, err := open(project, false)
	if err != nil {
		return err
	}
	defer s.Close()
	var ids, titles, noteTags []string
	for _, p := range prefixes {
		id, err := s.Resolve(p)
		if err != nil {
			return err
		}
		e, err := s.Get(id)
		if err != nil {
			return err
		}
		if slices.Contains(ids, id) {
			continue
		}
		ids, titles = append(ids, id), append(titles, e.Title)
		for _, t := range e.Tags {
			if !slices.Contains(noteTags, t) {
				noteTags = append(noteTags, t)
			}
		}
	}
	var resolution *Entry
	if note != "" {
		resolution = &Entry{
			ID: newID(), TS: utc(now()), Project: g.project, Session: currentSession(),
			Author: defaultAuthor(), Kind: "log", Branch: g.branch, Commit: g.commit,
			Title: "Closed: " + truncate(strings.Join(titles, "; "), 70), Body: note, Tags: noteTags, Closes: ids,
		}
	}
	noteID, created, err := s.changeStatus(ids, status, resolution)
	if err != nil {
		return err
	}
	if created {
		indexSaved(s, []pendingEntry{{noteID, resolution.Title, resolution.Body}})
	}
	if c.json {
		return emit(map[string]any{"project": g.project, "ids": ids, "status": status, "note_id": noteID})
	}
	for i, id := range ids {
		fmt.Printf("%s  %s  %s\n", id, status, titles[i])
	}
	return nil
}

// A journal write is complete once its transaction commits. Embedding is
// recoverable via reindex. Never ask a caller to retry a committed write.
func indexSaved(s *Store, saved []pendingEntry) {
	if _, _, _, err := embedEntries(s, saved, false, false, true); err != nil {
		fmt.Fprintf(os.Stderr, "jrnl: saved, indexing pending (run jrnl reindex): %v\n", err)
	}
}
