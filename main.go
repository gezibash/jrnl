// jrnl is a per-project journal for coding agents. Entries live in SQLite;
// markdown is only the input and output format.
package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"time"
	"unicode/utf8"
)

const usage = `jrnl — air-gapped per-project journal

  jrnl add [flags] [body…]     add an entry (<=1,500 chars, body from args or stdin); prints its ID
      --title T                standalone title, <=160 chars (default: first line of body)
      --kind K                 decision | bug | idea | todo | log | milestone | note (default note)
      --tag T                  required, repeatable (lowercase letters, digits and hyphens)
      --link ID                related entry (ID prefix is enough), repeatable
      --supersedes ID          an earlier entry this one replaces, such as an older decision; repeatable
      --file PATH              file the entry is about, repeatable
      --at WHEN                when it happened (default now), e.g. yesterday
      --open                   track it as open until closed (todo entries start open)
  jrnl close ID… [--note TEXT] mark entries closed; the note (<=1,500 chars) is saved as a linked entry
  jrnl link FROM TO            link two entries (FROM relates to TO), or change or remove the link
      --supersedes             FROM replaces TO: TO is shown as superseded
      --rm                     remove the link between them
  jrnl reopen ID…              mark entries open again
  jrnl rm ID…                  delete entries for good and rewrite the database
  jrnl show ID…                print entries as markdown (ID prefix is enough); also read, open
  jrnl list [filters]          newest first; --oldest for oldest first
  jrnl search [filters] QUERY  keyword + semantic search over entries
      --newest | --oldest      the latest / the first matches, instead of the best
      --fast                   only hits that clearly match (same gate as jrnl serve)
      --min-score S            drop hits whose meaning score (cosine) is under S
  jrnl sessions [filters]      recent sessions: last active, how many entries, last title
  jrnl stats [filters]         counts by kind, tag and author
  jrnl insights [filters]      unlinked decisions, bug magnets, stale open work
      --all                    scan every journal under ~/.journal and cross-project echoes
      --section S              decisions | bugs | open | echoes (repeatable; default all)
      --min-sim F              cosine threshold for similar pairs (default 0.82)
      --stale D                age threshold for open items (default 7d)
      --json                   output machine-readable JSON
  jrnl reindex                 download the built-in embedding model (once) and embed pending entries
      --prune                  also delete vectors from older model revisions
  jrnl backup [--all]          consistent copy of this journal, or all under ~/.journal
  jrnl restore [--list] [--yes] [BACKUP]  restore journal.db from a backup (default: newest)
  jrnl update                  check GitHub releases and upgrade (main or beta channel)
      --channel main|beta      release channel (persisted across updates)
      --check                  check without installing
      --yes                    skip confirmation prompt
      --no-backup              skip automatic backup of ~/.journal/* before upgrading
  jrnl where                   print this project's journal directory
  jrnl doctor                  check the journal, built-in model and server
  jrnl serve [--background]    answer fast searches from memory over ~/.journal/.run/jrnl.sock (for agent hooks)
  jrnl version

filters: --since WHEN  --until WHEN  --on WHEN
         --kind K  --tag T (repeatable, all must match)  --file NAME
         --status open|closed  --session ID|last  --author A  --limit N
WHEN, in local time: today, yesterday, 3 days ago, monday, last monday,
         this week, last week, this month, last month, october, 2026-11-18,
         2026-11, 36h, 7d, 2w. --since takes its start, --until its end,
         --on the whole day, week or month.
--session last: the most recent session before this one.
every command: --project P (default: from git remote, else directory name)

jrnl runs completely offline with no API keys or config file. Search by meaning
uses the built-in BAAI/bge-small-en-v1.5 model (downloaded once, 128 MB, via
jrnl reindex or jrnl serve); keyword search works even without it. Set
JRNL_NO_UPDATE_CHECK=1 to disable TTY update checks.
`

func main() {
	if len(os.Args) < 2 {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	cmds := map[string]func([]string) error{
		"add": cmdAdd, "show": cmdShow, "read": cmdShow, "open": cmdShow, "list": cmdList, "ls": cmdList, "search": cmdSearch,
		"reindex": cmdReindex, "backup": cmdBackup, "restore": cmdRestore, "update": cmdUpdate, "where": cmdWhere,
		"sessions": cmdSessions, "stats": cmdStats, "insights": cmdInsights, "close": cmdClose, "reopen": cmdReopen, "link": cmdLink, "rm": cmdRm,
		"doctor": cmdDoctor, "serve": cmdServe,
	}
	name := os.Args[1]
	if name == "version" || name == "--version" {
		fmt.Println("jrnl", version)
		return
	}
	if name == "help" || name == "-h" || name == "--help" {
		fmt.Print(usage)
		return
	}
	cmd, ok := cmds[name]
	if !ok {
		fmt.Fprintf(os.Stderr, "jrnl: unknown command %q\n\n%s", name, usage)
		os.Exit(2)
	}
	if err := cmd(os.Args[2:]); err != nil {
		fmt.Fprintln(os.Stderr, "jrnl:", err)
		os.Exit(1)
	}
	maybeNotifyUpdate(name)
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
			return nil, err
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
	fs.Usage = func() { fmt.Fprint(os.Stderr, usage) }
	return fs, fs.String("project", "", "project name")
}

func filterFlags(fs *flag.FlagSet) (*Filter, *int) {
	f := &Filter{}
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

// resolveFilter turns --session last into the previous session's ID.
// me is the caller's own session, which "last" skips.
func resolveFilter(s *Store, f *Filter, me string) error {
	if f.Session == "last" {
		id, err := s.LastSession(me)
		if err != nil {
			return err
		}
		f.Session = id
	}
	return nil
}

// noJournal: the project has no journal yet. Only jrnl add starts one;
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

// open opens the project's journal. create is for jrnl add alone.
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
		return nil, g, noJournal{project}
	}
	s, err := Open(project)
	return s, g, err
}

var kinds = []string{"decision", "bug", "idea", "todo", "log", "milestone", "note"}

const (
	maxEntryRunes = 1500
	maxTitleRunes = 160
)

var continuationTitleRe = regexp.MustCompile(
	`(?i)(?:\b(?:part|pt\.?)\s*\d+\b|\bcontinued\b|\bcont'd\b|\bcont\.(?:$|\s|[\)\]\-:;,\.])|^\s*\[\d+\s*/\s*\d+\]|\[\d+\s*/\s*\d+\]\s*$)`,
)

func cmdAdd(args []string) error {
	fs, project := newFlags("add")
	title := fs.String("title", "", "")
	kind := fs.String("kind", "note", "")
	author := fs.String("author", defaultAuthor(), "")
	session := fs.String("session", os.Getenv("CLAUDE_CODE_SESSION_ID"), "")
	var tags, links, supersedes, files multi
	fs.Var(&tags, "tag", "")
	fs.Var(&links, "link", "")
	fs.Var(&supersedes, "supersedes", "")
	fs.Var(&files, "file", "")
	at := fs.String("at", "", "")
	open_ := fs.Bool("open", false, "")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}

	body := strings.Join(pos, " ")
	if body == "" && !isTerminal(os.Stdin) {
		b, err := io.ReadAll(os.Stdin)
		if err != nil {
			return err
		}
		body = string(b)
	}
	body = strings.TrimSpace(body)
	*title = strings.TrimSpace(*title)
	explicitTitle := *title != ""
	if body == "" && !explicitTitle {
		return fmt.Errorf("empty entry: give a body as arguments or on stdin")
	}
	if !explicitTitle {
		*title = firstLine(body)
	} else if n := utf8.RuneCountInString(*title); n > maxTitleRunes {
		return fmt.Errorf("--title is %d characters (max %d)", n, maxTitleRunes)
	}
	if m := continuationTitleRe.FindString(*title); m != "" {
		return fmt.Errorf("--title %q looks like a continuation (%q): give each entry a standalone title for one fact and connect related entries with --link", *title, strings.TrimSpace(m))
	}
	if n := entryRunes(*title, body, explicitTitle); n > maxEntryRunes {
		return fmt.Errorf("entry is %d characters (max %d): one fact per entry; split this into separate entries with standalone titles and connect them with --link", n, maxEntryRunes)
	}
	// A typo here would otherwise become a kind or tag of its own.
	if !slices.Contains(kinds, *kind) {
		return fmt.Errorf("--kind is one of %s, not %q", strings.Join(kinds, ", "), *kind)
	}
	ts := now()
	if *at != "" {
		sp, err := parseWhen(*at, ts)
		if err != nil {
			return fmt.Errorf("--at: %w", err)
		}
		ts = sp.start
	}
	if len(tags) == 0 {
		var none noJournal
		if rs, _, oerr := open(*project, false); oerr == nil {
			counts, _ := rs.TagCounts()
			rs.Close()
			if len(counts) > 0 {
				return fmt.Errorf("--tag is required (existing: %s)", formatTagCounts(counts, 12))
			}
		} else if !errors.As(oerr, &none) {
			return oerr
		}
		return fmt.Errorf("--tag is required (give at least one lowercase area, e.g. --tag auth)")
	}
	var cleanTags multi
	stemSeen := map[string]string{}
	for _, raw := range tags {
		t := strings.TrimPrefix(raw, "#")
		if t == "" || t != slug(t) {
			if hint := slug(t); hint != "" {
				return fmt.Errorf("--tag must be lowercase letters, digits and hyphens (e.g. %q), not %q", hint, raw)
			}
			return fmt.Errorf("--tag must be lowercase letters, digits and hyphens, not %q", raw)
		}
		if slices.Contains(cleanTags, t) {
			continue
		}
		st := tagStem(t)
		if prev, ok := stemSeen[st]; ok {
			return fmt.Errorf("--tag %q duplicates %q; keep one tag form", t, prev)
		}
		stemSeen[st] = t
		cleanTags = append(cleanTags, t)
	}
	tags = cleanTags

	s, g, err := open(*project, false)
	var none noJournal
	if errors.As(err, &none) {
		if len(links) > 0 {
			return fmt.Errorf("--link: no entry %q", links[0])
		}
		if len(supersedes) > 0 {
			return fmt.Errorf("--supersedes: no entry %q", supersedes[0])
		}
		s, g, err = open(*project, true)
	}
	if err != nil {
		return err
	}
	defer s.Close()

	existing, err := s.TagCounts()
	if err != nil {
		return err
	}
	exact := make(map[string]int, len(existing))
	byStem := make(map[string]Count, len(existing))
	for _, c := range existing {
		exact[c.Key] = c.N
		st := tagStem(c.Key)
		if _, ok := byStem[st]; !ok {
			byStem[st] = c
		}
	}
	var tagWarnings []string
	for _, t := range tags {
		if exact[t] > 0 {
			continue
		}
		if prev, ok := byStem[tagStem(t)]; ok {
			return fmt.Errorf("--tag %q duplicates existing tag %q (%d entries); use --tag %s", t, prev.Key, prev.N, prev.Key)
		}
		if sim := similarTags(t, existing, 3); len(sim) > 0 {
			tagWarnings = append(tagWarnings, fmt.Sprintf("new tag %q (similar existing: %s)", t, formatTagCounts(sim, 3)))
		}
	}

	for i, l := range links {
		if links[i], err = s.Resolve(l); err != nil {
			return fmt.Errorf("--link: %w", err)
		}
	}
	for i, l := range supersedes {
		if supersedes[i], err = s.Resolve(l); err != nil {
			return fmt.Errorf("--supersedes: %w", err)
		}
	}
	e := Entry{
		ID: newID(), TS: utc(ts), Project: g.project,
		Session: *session, Author: *author, Kind: *kind, Branch: g.branch, Commit: g.commit,
		Title: *title, Body: body, Tags: tags, Links: links, Supersedes: supersedes, Files: files,
	}
	if *open_ || *kind == "todo" {
		e.Status = "open"
	}
	if err := s.Insert(e); err != nil {
		return err
	}
	// Print the ID as soon as the entry is saved, so a later failure can't
	// lead the caller to retry and create a duplicate.
	fmt.Println(e.ID)
	printWarnings(tagWarnings)
	if e.Kind == "decision" && len(e.Supersedes) == 0 {
		suggestSupersedes(e)
	}
	if _, _, _, err := embedPending(s, e.ID, false, false, true); err != nil {
		return err
	}
	return nil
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
	v := url.Values{"project": {e.Project}, "q": {q}, "kind": {"decision"}, "limit": {"3"}, "exclude": {e.ID}}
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

func cmdLink(args []string) error {
	fs, project := newFlags("link")
	supersedes := fs.Bool("supersedes", false, "")
	rm := fs.Bool("rm", false, "")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	if len(pos) != 2 {
		return fmt.Errorf("link: give two entry IDs, FROM and TO")
	}
	s, _, err := open(*project, false)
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
			return fmt.Errorf("link: %s and %s are not linked", from, to)
		}
		fmt.Printf("%s  unlinked  %s\n", from, to)
		return nil
	}
	typ := "relates"
	if *supersedes {
		typ = "supersedes"
	}
	if err := s.Link(from, to, typ); err != nil {
		return err
	}
	fmt.Printf("%s  %s  %s\n", from, typ, to)
	return nil
}

// cmdRm deletes entries for good: the way out when a secret, or something
// wrong, was written down. Backups made earlier keep their copies.
func cmdRm(args []string) error {
	fs, project := newFlags("rm")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	if len(pos) == 0 {
		return fmt.Errorf("rm: give at least one entry ID")
	}
	s, _, err := open(*project, false)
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
		ids, titles = append(ids, id), append(titles, e.Title)
	}
	if err := s.Remove(ids); err != nil {
		return err
	}
	for i, id := range ids {
		fmt.Printf("%s  removed  %s\n", id, titles[i])
	}
	if bs, _ := filepath.Glob(filepath.Join(s.dir, "backups", "*.db")); len(bs) > 0 {
		fmt.Fprintf(os.Stderr, "jrnl: %d backup(s) in %s may still hold them\n", len(bs), filepath.Join(s.dir, "backups"))
	}
	return nil
}

func cmdShow(args []string) error {
	fs, project := newFlags("show")
	ids, err := parse(fs, args)
	if err != nil {
		return err
	}
	if len(ids) == 0 {
		return fmt.Errorf("show: give at least one entry ID")
	}
	s, _, err := open(*project, false)
	if err != nil {
		return err
	}
	defer s.Close()
	for i, p := range ids {
		id, err := s.Resolve(p)
		if err != nil {
			return err
		}
		e, err := s.Get(id)
		if err != nil {
			return err
		}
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
	for _, t := range e.Tags {
		line += " #" + t
	}
	return line
}

func cmdList(args []string) error {
	fs, project := newFlags("list")
	f, limit := filterFlags(fs)
	oldest := fs.Bool("oldest", false, "")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	s, _, err := open(*project, false)
	if err != nil {
		return err
	}
	defer s.Close()
	if err := resolveFilter(s, f, os.Getenv("CLAUDE_CODE_SESSION_ID")); err != nil {
		return err
	}
	es, err := s.List(*f, *limit, *oldest)
	if err != nil {
		return err
	}
	for _, e := range es {
		fmt.Println(summaryLine(e))
	}
	return nil
}

func cmdSessions(args []string) error {
	fs, project := newFlags("sessions")
	f, limit := filterFlags(fs)
	if _, err := parse(fs, args); err != nil {
		return err
	}
	s, _, err := open(*project, false)
	if err != nil {
		return err
	}
	defer s.Close()
	ss, err := s.Sessions(*f, *limit)
	if err != nil {
		return err
	}
	me := os.Getenv("CLAUDE_CODE_SESSION_ID")
	for _, si := range ss {
		mark := ""
		if si.ID == me {
			mark = "  (this session)"
		}
		fmt.Printf("%s  %-8s  %3d entries  last: %s%s\n", si.ID, ago(si.Last), si.Entries, si.LastTitle, mark)
	}
	return nil
}

func cmdStats(args []string) error {
	fs, project := newFlags("stats")
	f, _ := filterFlags(fs)
	if _, err := parse(fs, args); err != nil {
		return err
	}
	s, _, err := open(*project, false)
	if err != nil {
		return err
	}
	defer s.Close()
	if err := resolveFilter(s, f, os.Getenv("CLAUDE_CODE_SESSION_ID")); err != nil {
		return err
	}
	total, first, last, by, err := s.Stats(*f)
	if err != nil {
		return err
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

func cmdSearch(args []string) error {
	fs, project := newFlags("search")
	f, limit := filterFlags(fs)
	newest := fs.Bool("newest", false, "")
	oldest := fs.Bool("oldest", false, "")
	fast := fs.Bool("fast", false, "")
	minScore := fs.Float64("min-score", -1, "")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	req := query{Q: strings.TrimSpace(strings.Join(pos, " ")), Filter: *f, Limit: *limit, Fast: *fast,
		MinScore: *minScore, Me: os.Getenv("CLAUDE_CODE_SESSION_ID")}
	if req.Q == "" {
		return fmt.Errorf("search: give a query")
	}
	switch {
	case *newest && *oldest:
		return fmt.Errorf("search: pick one of --newest and --oldest")
	case *newest:
		req.Order = "newest"
	case *oldest:
		req.Order = "oldest"
	}
	req.Project = *project
	if req.Project == "" {
		req.Project = detectGit().project
	}
	if err := checkProject(req.Project); err != nil {
		return err
	}
	if _, err := os.Stat(filepath.Join(journalHome(), req.Project, "journal.db")); err != nil {
		return noJournal{req.Project}
	}
	if err := req.Filter.pinDates(); err != nil {
		return err
	}
	if res, ok, err := serverQuery(req); err != nil {
		return err
	} else if ok {
		printWarnings(res.Warn)
		printHits(os.Stdout, res.Hits)
		return nil
	}
	// No server: the same ranking, from the journal read into memory
	// (about 8 ms per 1,000 entries).
	s, err := Open(req.Project)
	if err != nil {
		return err
	}
	defer s.Close()
	idx, err := buildMemIndex(s, localID)
	if err != nil {
		return err
	}
	hits, warns, err := rankHits(s, idx, req, nil)
	if err != nil {
		return err
	}
	hits = finishHits(req, hits)
	printWarnings(warns)
	printHits(os.Stdout, hits)
	return nil
}

// query is one text search, as a command sends it to jrnl serve.
type query struct {
	Version, Embedder string
	Project, Q        string
	Filter            Filter
	Limit             int
	Order             string // "", newest or oldest
	Fast              bool
	MinScore          float64
	Me                string // the caller's session, for --session last
}

type queryResult struct {
	Hits []Hit
	Warn []string
}

func printWarnings(warns []string) {
	for _, w := range warns {
		fmt.Fprintln(os.Stderr, "jrnl: "+w)
	}
}

// rankHits embeds the question locally and ranks the journal.
func rankHits(s *Store, idx *memIndex, r query, embedQ func(string) ([]float32, error)) (hits []Hit, warns []string, err error) {
	f := r.Filter
	if err := resolveFilter(s, &f, r.Me); err != nil {
		return nil, nil, err
	}
	if embedQ == nil {
		embedQ = func(q string) ([]float32, error) {
			v, err := embedTexts([]string{formatQuery(q)}, false, false)
			if err != nil {
				return nil, err
			}
			return v[0], nil
		}
	}
	var qvec []float32
	qvec, embErr := embedQ(r.Q)
	if embErr != nil && !errors.Is(embErr, errNoModel) {
		warns = append(warns, fmt.Sprintf("keyword search only: %v", embErr))
	}
	only, err := s.allowed(f)
	if err != nil {
		return nil, nil, err
	}
	cands := idx.rank(r.Q, qvec, only, r.Order)
	fast := r.Fast && r.Order == ""
	if fast {
		g := localGate
		if r.MinScore >= 0 {
			g = gate{float32(r.MinScore), float32(r.MinScore)}
		}
		cands = gateCut(cands, qvec != nil, g, r.Limit)
	}
	if hits, err = s.hits(cands, r.Q); err != nil {
		return nil, nil, err
	}
	if fast {
		return hits, warns, nil
	}
	if len(hits) == 0 && errors.Is(embErr, errNoModel) {
		warns = append(warns, "no keyword match; search by meaning is off (run `jrnl reindex` once)")
	}
	if qvec != nil && r.MinScore > 0 {
		hits = slices.DeleteFunc(hits, func(h Hit) bool { return float64(h.Sim) < r.MinScore })
	}
	return hits, warns, nil
}

// finishHits orders and trims ranked hits.
func finishHits(r query, hits []Hit) []Hit {
	if r.Fast && r.Order == "" {
		return hits
	}
	if r.Order != "" {
		sort.SliceStable(hits, func(i, j int) bool {
			if r.Order == "oldest" {
				return hits[i].Entry.TS < hits[j].Entry.TS
			}
			return hits[i].Entry.TS > hits[j].Entry.TS
		})
	}
	if len(hits) > r.Limit {
		hits = hits[:r.Limit]
	}
	return hits
}

func printHits(w io.Writer, hits []Hit) {
	for _, h := range hits {
		fmt.Fprintf(w, "%s  (%s)\n", summaryLine(h.Entry), strings.Join(h.Via, "+"))
		if h.Snippet != "" {
			fmt.Fprintf(w, "    %s\n", oneLine(h.Snippet))
		} else if h.Entry.Body != "" {
			fmt.Fprintf(w, "    %s\n", truncate(oneLine(h.Entry.Body), 160))
		}
		if h.MatchFile != "" {
			fmt.Fprintf(w, "    file: %s\n", h.MatchFile)
		}
	}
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

func defaultAuthor() string {
	if os.Getenv("CLAUDECODE") != "" {
		return "claude"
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

func cmdClose(args []string) error {
	fs, project := newFlags("close")
	note := fs.String("note", "", "")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	return setStatus(*project, pos, "closed", *note)
}

func cmdReopen(args []string) error {
	fs, project := newFlags("reopen")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	return setStatus(*project, pos, "open", "")
}

// setStatus closes or reopens entries. A closing note becomes its own entry
// linked to them, so how something was resolved stays searchable.
func setStatus(project string, prefixes []string, status, note string) error {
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
		ids, titles = append(ids, id), append(titles, e.Title)
		for _, t := range e.Tags {
			if !slices.Contains(noteTags, t) {
				noteTags = append(noteTags, t)
			}
		}
	}
	closedBy := ""
	if note != "" {
		ne := Entry{
			ID: newID(), TS: utc(now()), Project: g.project, Session: os.Getenv("CLAUDE_CODE_SESSION_ID"),
			Author: defaultAuthor(), Kind: "log", Branch: g.branch, Commit: g.commit,
			Title: "Closed: " + truncate(strings.Join(titles, "; "), 70), Body: note, Tags: noteTags, Closes: ids,
		}
		if err := s.Insert(ne); err != nil {
			return err
		}
		if _, _, _, err := embedPending(s, ne.ID, false, false, true); err != nil {
			return err
		}
		closedBy = ne.ID
	}
	if err := s.SetStatus(ids, status, closedBy); err != nil {
		return err
	}
	for i, id := range ids {
		fmt.Printf("%s  %s  %s\n", id, status, titles[i])
	}
	return nil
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
		fmt.Println("\nRun `jrnl reindex` to embed entries saved before the model was downloaded.")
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
