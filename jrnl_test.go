package main

// Tests drive the real jrnl binary as well as the store, in-memory index,
// built-in embedder and Unix-socket server.

import (
	"bytes"
	"database/sql"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/knights-analytics/hugot/backends"
)

var bin string

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "jrnl-test-bin")
	if err != nil {
		panic(err)
	}
	bin = filepath.Join(dir, "jrnl")
	if out, err := exec.Command("go", "build", "-o", bin, ".").CombinedOutput(); err != nil {
		panic(string(out))
	}
	code := m.Run()
	os.RemoveAll(dir)
	os.Exit(code)
}

type env struct {
	t     *testing.T
	home  string
	extra []string
	path  string // PATH override
	dir   string // working directory; when set, jrnl names the project itself
}

func newEnv(t *testing.T) *env {
	t.Helper()
	e := &env{t: t, home: t.TempDir()}
	quitServerAt(t, e.home)
	return e
}

func (e *env) run(stdin string, args ...string) (string, string, error) {
	full := args
	if e.dir == "" && (len(args) == 0 || args[0] != "serve") {
		full = append(slices.Clone(args), "--project", "test")
	}
	cmd := exec.Command(bin, full...)
	if e.dir != "" {
		cmd.Dir = e.dir
	}
	cmd.Env = append(os.Environ(),
		"JRNL_HOME="+e.home,
		// A fixed clock and zone: Thursday 2026-11-19, 15:30 in Berlin (UTC+1).
		"TZ=Europe/Berlin",
		"JRNL_NOW=2026-11-19T15:30:00+01:00",
		"CLAUDECODE=",
		"CLAUDE_CODE_SESSION_ID=sess-1",
		// Keep the local model out of reach unless a test opts in.
		"JRNL_MODEL_DIR="+filepath.Join(e.home, "no-model"),
		"JRNL_MODELS_URL=http://127.0.0.1:1",
	)
	cmd.Env = append(cmd.Env, e.extra...)
	if e.path != "" {
		cmd.Env = append(cmd.Env, "PATH="+e.path)
	}
	if stdin != "" {
		cmd.Stdin = strings.NewReader(stdin)
	}
	var out, errb strings.Builder
	cmd.Stdout, cmd.Stderr = &out, &errb
	err := cmd.Run()
	return out.String(), errb.String(), err
}

func (e *env) must(stdin string, args ...string) string {
	e.t.Helper()
	out, errOut, err := e.run(stdin, args...)
	if err != nil {
		e.t.Fatalf("jrnl %v: %v\n%s", args, err, errOut)
	}
	return out
}

func firstID(out string) string { return strings.Fields(out)[0] }

func needLocalModel(tb testing.TB) {
	tb.Helper()
	if !localDownloaded() {
		tb.Skip("built-in embedding model not downloaded")
	}
}

// quitServerAt stops any jrnl serve started under home during a test.
func quitServerAt(t *testing.T, home string) {
	t.Cleanup(func() {
		run := filepath.Join(home, ".run")
		for range 100 {
			if r, err := socketClient(filepath.Join(run, "jrnl.sock")).Post("http://jrnl/quit", "", nil); err == nil {
				r.Body.Close()
				return
			}
			lock, err := os.OpenFile(filepath.Join(run, "jrnl.lock"), os.O_RDWR, 0)
			if err != nil {
				return // no server ever started here
			}
			free := syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) == nil
			lock.Close()
			if free {
				return
			}
			time.Sleep(50 * time.Millisecond)
		}
		t.Errorf("a jrnl serve under %s did not quit", home)
	})
}

// Many sessions writing to one project at once must not lose or reject a
// single entry, including the very first runs that create the database.
func TestParallelSessionsLoseNothing(t *testing.T) {
	e := newEnv(t)
	const procs, each = 20, 25
	var wg sync.WaitGroup
	errs := make(chan string, procs*each)
	for p := range procs {
		wg.Add(1)
		go func(p int) {
			defer wg.Done()
			for i := range each {
				if _, errOut, err := e.run("", "add", "--kind", "log", "--tag", "work", fmt.Sprintf("session %d entry %d", p, i)); err != nil {
					errs <- errOut
				}
			}
		}(p)
	}
	wg.Wait()
	close(errs)
	failed := 0
	for msg := range errs {
		if failed == 0 {
			t.Errorf("first failure: %s", msg)
		}
		failed++
	}
	if failed > 0 {
		t.Fatalf("%d of %d adds failed", failed, procs*each)
	}
	out := e.must("", "list", "--limit", "100000")
	if n := strings.Count(out, "\n"); n != procs*each {
		t.Fatalf("listed %d entries, want %d", n, procs*each)
	}
}

// A fresh install without the model downloaded still works quietly for
// writing, listing, showing and keyword search, and doctor explains how to
// download the built-in model.
func TestFreshInstall(t *testing.T) {
	e := newEnv(t)
	out, errOut, err := e.run("Login form rejects valid credentials.", "add", "--kind", "bug", "--tag", "auth")
	if err != nil {
		t.Fatalf("add failed: %v\n%s", err, errOut)
	}
	if errOut != "" {
		t.Errorf("fresh add should be quiet without the model, got stderr: %q", errOut)
	}
	id := firstID(out)
	if got, errOut, err := e.run("", "search", "credentials"); err != nil || !strings.HasPrefix(got, id) || errOut != "" {
		t.Errorf("keyword search on fresh install: %q stderr %q err %v", got, errOut, err)
	}
	if _, errOut, err := e.run("", "search", "totally unrelated xyzzy"); err != nil || !strings.Contains(errOut, "jrnl reindex") {
		t.Errorf("miss without model should mention `jrnl reindex`: stderr %q err %v", errOut, err)
	}
	doc := e.must("", "doctor")
	if !strings.Contains(doc, "embedding  off") || !strings.Contains(doc, "jrnl reindex") || !strings.Contains(doc, "1 item(s) waiting") {
		t.Errorf("doctor output:\n%s", doc)
	}
}

func TestStopwordsAreNotKeywordHits(t *testing.T) {
	e := newEnv(t)
	e.must("A note about something completely different.", "add", "--tag", "misc")
	if out := e.must("", "search", "a beeping tone"); strings.TrimSpace(out) != "" {
		t.Errorf("stopwords should not match unrelated entries:\n%s", out)
	}
}

func TestTimeFilters(t *testing.T) {
	e := newEnv(t)
	// Fixed clock is Thursday 2026-11-19 15:30 Europe/Berlin.
	mon := firstID(e.must("Monday work", "add", "--tag", "work", "--at", "monday"))
	yest := firstID(e.must("Yesterday work", "add", "--tag", "work", "--at", "yesterday"))
	tod := firstID(e.must("Today work", "add", "--tag", "work"))
	lastWk := firstID(e.must("Last week work", "add", "--tag", "work", "--at", "last monday"))

	if out := e.must("", "list", "--on", "yesterday"); !strings.Contains(out, yest) || strings.Contains(out, tod) {
		t.Errorf("--on yesterday:\n%s", out)
	}
	if out := e.must("", "list", "--on", "this week"); !strings.Contains(out, mon) || !strings.Contains(out, tod) || strings.Contains(out, lastWk) {
		t.Errorf("--on this week:\n%s", out)
	}
	if out := e.must("", "list", "--on", "last week"); !strings.Contains(out, lastWk) || strings.Contains(out, mon) {
		t.Errorf("--on last week:\n%s", out)
	}
	if out := e.must("", "list", "--since", "yesterday", "--until", "yesterday"); !strings.Contains(out, yest) || strings.Contains(out, tod) || strings.Contains(out, mon) {
		t.Errorf("--since yesterday --until yesterday:\n%s", out)
	}
}

func TestSearchNewestAndOldest(t *testing.T) {
	e := newEnv(t)
	a := firstID(e.must("Redis cluster outage one", "add", "--tag", "redis", "--at", "2026-11-10"))
	b := firstID(e.must("Redis cluster outage two", "add", "--tag", "redis", "--at", "2026-11-15"))
	c := firstID(e.must("Redis cluster outage three", "add", "--tag", "redis", "--at", "2026-11-18"))
	if out := e.must("", "search", "--newest", "--limit", "1", "Redis cluster"); !strings.HasPrefix(out, c) {
		t.Errorf("--newest want %s first:\n%s", c, out)
	}
	if out := e.must("", "search", "--oldest", "--limit", "1", "Redis cluster"); !strings.HasPrefix(out, a) {
		t.Errorf("--oldest want %s first:\n%s", a, out)
	}
	_ = b
}

func TestLastSession(t *testing.T) {
	e := newEnv(t)
	e.must("Older session entry", "add", "--tag", "work", "--session", "sess-old", "--at", "yesterday")
	e.must("Current session entry", "add", "--tag", "work", "--session", "sess-1")
	if out := e.must("", "list", "--session", "last"); !strings.Contains(out, "Older session") || strings.Contains(out, "Current session") {
		t.Errorf("--session last:\n%s", out)
	}
	if out := e.must("", "sessions"); !strings.Contains(out, "sess-1") || !strings.Contains(out, "(this session)") || !strings.Contains(out, "sess-old") {
		t.Errorf("sessions:\n%s", out)
	}
}

func TestFileLinksAndStats(t *testing.T) {
	e := newEnv(t)
	a := firstID(e.must("First note", "add", "--kind", "decision", "--tag", "auth", "--file", "src/auth/login.go"))
	b := firstID(e.must("Second note", "add", "--kind", "bug", "--tag", "auth", "--link", a[:14]))
	if out := e.must("", "list", "--file", "login.go"); !strings.Contains(out, a) || strings.Contains(out, b) {
		t.Errorf("--file bare name:\n%s", out)
	}
	if out := e.must("", "show", a[:14]); !strings.Contains(out, "linked_from: ["+b+"]") {
		t.Errorf("show should include linked_from:\n%s", out)
	}
	if out := e.must("", "stats"); !strings.Contains(out, "2 entries") || !strings.Contains(out, "auth 2") {
		t.Errorf("stats:\n%s", out)
	}
}

func TestOpenAndClose(t *testing.T) {
	e := newEnv(t)
	todo := firstID(e.must("Fix token expiry race", "add", "--kind", "todo", "--tag", "auth"))
	if out := e.must("", "list", "--status", "open"); !strings.Contains(out, todo) {
		t.Fatalf("todo should start open:\n%s", out)
	}
	e.must("", "close", todo[:14], "--note", "Added mutex around refresh.")
	if out := e.must("", "list", "--status", "open"); strings.Contains(out, todo) {
		t.Errorf("closed todo still listed as open:\n%s", out)
	}
	if out := e.must("", "show", todo); !strings.Contains(out, "status: closed") || !strings.Contains(out, "closed_by:") {
		t.Errorf("closed entry show:\n%s", out)
	}
	e.must("", "reopen", todo[:14])
	if out := e.must("", "list", "--status", "open"); !strings.Contains(out, todo) {
		t.Errorf("reopened todo should be open:\n%s", out)
	}
}

// Existing journals from schema v1 upgrade cleanly to schema v7, keeping
// entries, links, and text vectors while dropping obsolete media/FTS tables.
func TestUpgradeFromSchema1To7(t *testing.T) {
	home := t.TempDir()
	t.Setenv("JRNL_HOME", home)
	dir := filepath.Join(home, "test")
	os.MkdirAll(dir, 0o755)
	db, err := sql.Open("sqlite", "file:"+filepath.Join(dir, "journal.db"))
	if err != nil {
		t.Fatal(err)
	}
	for _, q := range []string{
		`CREATE TABLE entries (id TEXT PRIMARY KEY, ts TEXT NOT NULL, project TEXT NOT NULL, session TEXT NOT NULL DEFAULT '',
			author TEXT NOT NULL, kind TEXT NOT NULL, branch TEXT NOT NULL DEFAULT '', commit_sha TEXT NOT NULL DEFAULT '',
			title TEXT NOT NULL, body TEXT NOT NULL)`,
		`CREATE TABLE tags (entry_id TEXT NOT NULL, tag TEXT NOT NULL, PRIMARY KEY (entry_id, tag))`,
		`CREATE TABLE links (src TEXT NOT NULL, dst TEXT NOT NULL, PRIMARY KEY (src, dst))`,
		`CREATE TABLE files (entry_id TEXT NOT NULL, path TEXT NOT NULL, PRIMARY KEY (entry_id, path))`,
		`CREATE TABLE assets (hash TEXT PRIMARY KEY, ext TEXT NOT NULL, mime TEXT NOT NULL, bytes INTEGER NOT NULL, description TEXT, describe_error TEXT NOT NULL DEFAULT '')`,
		`CREATE TABLE entry_assets (entry_id TEXT NOT NULL, hash TEXT NOT NULL, name TEXT NOT NULL, caption TEXT NOT NULL DEFAULT '', PRIMARY KEY (entry_id, hash))`,
		`CREATE TABLE chunks (id INTEGER PRIMARY KEY, entry_id TEXT NOT NULL, hash TEXT NOT NULL DEFAULT '', modality TEXT NOT NULL, vec BLOB, error TEXT NOT NULL DEFAULT '')`,
		`CREATE VIRTUAL TABLE entries_fts USING fts5(entry_id UNINDEXED, title, body, tags, captions)`,
		`INSERT INTO entries VALUES ('01AAAAAAAAAAAAAAAAAAAAAAAA', '2026-11-18T10:00:00Z', 'test', '', 'me', 'note', '', '', 'Old title', 'Old body')`,
		`INSERT INTO chunks (entry_id, modality, vec) VALUES ('01AAAAAAAAAAAAAAAAAAAAAAAA', 'text', ?)`,
		`PRAGMA user_version = 1`,
	} {
		var err error
		if strings.Contains(q, "?") {
			_, err = db.Exec(q, encodeVec([]float32{1, 0, 0, 0}))
		} else {
			_, err = db.Exec(q)
		}
		if err != nil {
			t.Fatalf("%s: %v", q, err)
		}
	}
	db.Close()

	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	e, err := s.Get("01AAAAAAAAAAAAAAAAAAAAAAAA")
	if err != nil || e.Title != "Old title" {
		t.Fatalf("entry lost on v1->v7 upgrade: %+v %v", e, err)
	}
	for _, gone := range []string{"assets", "entry_assets", "chunks", "entries_fts"} {
		var n int
		s.db.QueryRow(`SELECT count(*) FROM sqlite_master WHERE name = ?`, gone).Scan(&n)
		if n != 0 {
			t.Errorf("obsolete table %s still exists after v7 upgrade", gone)
		}
	}
	var vecs int
	s.db.QueryRow(`SELECT count(*) FROM vectors WHERE entry_id = '01AAAAAAAAAAAAAAAAAAAAAAAA'`).Scan(&vecs)
	if vecs != 1 {
		t.Errorf("want 1 migrated text vector, got %d", vecs)
	}
}

// Existing journals from schema v6 keep their text vectors and drop
// caption/media chunks, assets, and entries_fts.
func TestUpgradeFromSchema6To7(t *testing.T) {
	home := t.TempDir()
	t.Setenv("JRNL_HOME", home)
	dir := filepath.Join(home, "test")
	os.MkdirAll(dir, 0o755)
	db, err := sql.Open("sqlite", "file:"+filepath.Join(dir, "journal.db"))
	if err != nil {
		t.Fatal(err)
	}
	for _, q := range []string{
		`CREATE TABLE entries (id TEXT PRIMARY KEY, ts TEXT NOT NULL, project TEXT NOT NULL, session TEXT NOT NULL DEFAULT '',
			author TEXT NOT NULL, kind TEXT NOT NULL, branch TEXT NOT NULL DEFAULT '', commit_sha TEXT NOT NULL DEFAULT '',
			title TEXT NOT NULL, body TEXT NOT NULL, status TEXT NOT NULL DEFAULT '', closed_at TEXT NOT NULL DEFAULT '', closed_by TEXT NOT NULL DEFAULT '')`,
		`CREATE TABLE tags (entry_id TEXT NOT NULL REFERENCES entries(id), tag TEXT NOT NULL, PRIMARY KEY (entry_id, tag))`,
		`CREATE TABLE links (src TEXT NOT NULL REFERENCES entries(id), dst TEXT NOT NULL, type TEXT NOT NULL DEFAULT 'relates', PRIMARY KEY (src, dst))`,
		`CREATE TABLE files (entry_id TEXT NOT NULL REFERENCES entries(id), path TEXT NOT NULL, PRIMARY KEY (entry_id, path))`,
		`CREATE TABLE assets (hash TEXT PRIMARY KEY, ext TEXT NOT NULL, mime TEXT NOT NULL, bytes INTEGER NOT NULL, description TEXT, describe_error TEXT NOT NULL DEFAULT '')`,
		`CREATE TABLE entry_assets (entry_id TEXT NOT NULL REFERENCES entries(id), hash TEXT NOT NULL REFERENCES assets(hash), name TEXT NOT NULL, caption TEXT NOT NULL DEFAULT '', PRIMARY KEY (entry_id, hash))`,
		`CREATE TABLE chunks (id INTEGER PRIMARY KEY, entry_id TEXT NOT NULL REFERENCES entries(id), hash TEXT NOT NULL DEFAULT '', modality TEXT NOT NULL, error TEXT NOT NULL DEFAULT '')`,
		`CREATE TABLE vectors (chunk_id INTEGER NOT NULL REFERENCES chunks(id), embedder TEXT NOT NULL, vec BLOB NOT NULL, PRIMARY KEY (chunk_id, embedder))`,
		`CREATE VIRTUAL TABLE entries_fts USING fts5(entry_id UNINDEXED, title, body, tags, captions)`,
		`INSERT INTO entries VALUES ('01AAAAAAAAAAAAAAAAAAAAAAAA', '2026-11-18T10:00:00Z', 'test', '', 'me', 'note', '', '', 'Login fix', 'Fixed login refresh', '', '', '')`,
		`INSERT INTO assets VALUES ('h1', '.png', 'image/png', 100, 'A screenshot', '')`,
		`INSERT INTO entry_assets VALUES ('01AAAAAAAAAAAAAAAAAAAAAAAA', 'h1', 'shot.png', '')`,
		`INSERT INTO chunks (id, entry_id, hash, modality) VALUES (1, '01AAAAAAAAAAAAAAAAAAAAAAAA', '', 'text')`,
		`INSERT INTO chunks (id, entry_id, hash, modality) VALUES (2, '01AAAAAAAAAAAAAAAAAAAAAAAA', 'h1', 'caption')`,
		`INSERT INTO chunks (id, entry_id, hash, modality) VALUES (3, '01AAAAAAAAAAAAAAAAAAAAAAAA', 'h1', 'image')`,
		`PRAGMA user_version = 6`,
	} {
		if _, err := db.Exec(q); err != nil {
			t.Fatalf("%s: %v", q, err)
		}
	}
	db.Exec(`INSERT INTO vectors VALUES (1, ?, ?)`, localID, encodeVec([]float32{1, 0, 0, 0}))
	db.Exec(`INSERT INTO vectors VALUES (2, ?, ?)`, localID, encodeVec([]float32{0, 1, 0, 0}))
	db.Exec(`INSERT INTO vectors VALUES (3, 'cloudflare/m', ?)`, encodeVec([]float32{0, 0, 1, 0}))
	db.Close()

	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	var n int
	s.db.QueryRow(`SELECT count(*) FROM vectors WHERE entry_id = '01AAAAAAAAAAAAAAAAAAAAAAAA' AND embedder = ?`, localID).Scan(&n)
	if n != 1 {
		t.Errorf("want 1 text vector migrated for localID, got %d", n)
	}
	s.db.QueryRow(`SELECT count(*) FROM vectors`).Scan(&n)
	if n != 1 {
		t.Errorf("non-text vectors should be dropped, got %d total vectors", n)
	}
	for _, gone := range []string{"assets", "entry_assets", "chunks", "entries_fts"} {
		s.db.QueryRow(`SELECT count(*) FROM sqlite_master WHERE name = ?`, gone).Scan(&n)
		if n != 0 {
			t.Errorf("obsolete table %s still exists after v6->v7 upgrade", gone)
		}
	}

	baks, err := filepath.Glob(filepath.Join(dir, "backups", "pre-v7-from-v6-*.db"))
	if err != nil {
		t.Fatal(err)
	}
	if len(baks) != 1 {
		t.Fatalf("want 1 pre-upgrade backup, got %d (%v)", len(baks), baks)
	}
	bakDB, err := sql.Open("sqlite", "file:"+baks[0])
	if err != nil {
		t.Fatal(err)
	}
	defer bakDB.Close()
	var bakVer int
	if err := bakDB.QueryRow(`PRAGMA user_version`).Scan(&bakVer); err != nil {
		t.Fatal(err)
	}
	if bakVer != 6 {
		t.Errorf("backup schema version = %d, want 6", bakVer)
	}
	var chunks int
	if err := bakDB.QueryRow(`SELECT count(*) FROM chunks`).Scan(&chunks); err != nil || chunks != 3 {
		t.Errorf("backup chunks = %d (%v), want 3", chunks, err)
	}
}

func TestBackupAllPreservesOlderSchema(t *testing.T) {
	home := t.TempDir()
	t.Setenv("JRNL_HOME", home)

	// Fresh creation and already-current reopen must not write pre-upgrade backups.
	s, err := Open("fresh")
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Insert(Entry{
		ID: newID(), TS: utc(time.Now()), Project: "fresh",
		Author: "me", Kind: "note", Title: "hello", Body: "world",
	}); err != nil {
		t.Fatal(err)
	}
	s.Close()
	s2, err := Open("fresh")
	if err != nil {
		t.Fatal(err)
	}
	s2.Close()
	if baks, _ := filepath.Glob(filepath.Join(home, "fresh", "backups", "*")); len(baks) != 0 {
		t.Fatalf("fresh open/reopen created unexpected backups: %v", baks)
	}

	// Legacy v6 database in another directory must stay on schema 6 after BackupAll.
	legDir := filepath.Join(home, "legacy")
	os.MkdirAll(legDir, 0o755)
	legDB, err := sql.Open("sqlite", "file:"+filepath.Join(legDir, "journal.db"))
	if err != nil {
		t.Fatal(err)
	}
	for _, q := range []string{
		`CREATE TABLE entries (id TEXT PRIMARY KEY, ts TEXT NOT NULL, project TEXT NOT NULL, title TEXT NOT NULL)`,
		`INSERT INTO entries VALUES ('01BBBBBBBBBBBBBBBBBBBBBBBB', '2026-11-18T10:00:00Z', 'legacy', 'Legacy note')`,
		`PRAGMA user_version = 6`,
	} {
		if _, err := legDB.Exec(q); err != nil {
			t.Fatal(err)
		}
	}
	legDB.Close()

	// Hidden dir (.run) and dir without journal.db must be ignored cleanly.
	os.MkdirAll(filepath.Join(home, ".run"), 0o700)
	os.MkdirAll(filepath.Join(home, "empty-dir"), 0o755)

	paths, err := BackupAll()
	if err != nil {
		t.Fatalf("BackupAll: %v", err)
	}
	if len(paths) != 2 {
		t.Fatalf("want 2 backups, got %d (%v)", len(paths), paths)
	}
	for _, p := range paths {
		if _, err := os.Stat(p); err != nil {
			t.Errorf("missing backup %s: %v", p, err)
		}
	}

	checkDB, err := sql.Open("sqlite", "file:"+filepath.Join(legDir, "journal.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer checkDB.Close()
	var ver int
	if err := checkDB.QueryRow(`PRAGMA user_version`).Scan(&ver); err != nil {
		t.Fatal(err)
	}
	if ver != 6 {
		t.Errorf("BackupAll altered legacy schema version to %d, want 6", ver)
	}
}

func TestRestoreFromPreUpgradeBackup(t *testing.T) {
	home := t.TempDir()
	t.Setenv("JRNL_HOME", home)
	dir := filepath.Join(home, "test")
	os.MkdirAll(dir, 0o755)
	db, err := sql.Open("sqlite", "file:"+filepath.Join(dir, "journal.db"))
	if err != nil {
		t.Fatal(err)
	}
	for _, q := range []string{
		`CREATE TABLE entries (id TEXT PRIMARY KEY, ts TEXT NOT NULL, project TEXT NOT NULL, session TEXT NOT NULL DEFAULT '',
			author TEXT NOT NULL, kind TEXT NOT NULL, branch TEXT NOT NULL DEFAULT '', commit_sha TEXT NOT NULL DEFAULT '',
			title TEXT NOT NULL, body TEXT NOT NULL, status TEXT NOT NULL DEFAULT '', closed_at TEXT NOT NULL DEFAULT '', closed_by TEXT NOT NULL DEFAULT '')`,
		`CREATE TABLE tags (entry_id TEXT NOT NULL REFERENCES entries(id), tag TEXT NOT NULL, PRIMARY KEY (entry_id, tag))`,
		`CREATE TABLE links (src TEXT NOT NULL REFERENCES entries(id), dst TEXT NOT NULL, type TEXT NOT NULL DEFAULT 'relates', PRIMARY KEY (src, dst))`,
		`CREATE TABLE files (entry_id TEXT NOT NULL REFERENCES entries(id), path TEXT NOT NULL, PRIMARY KEY (entry_id, path))`,
		`CREATE TABLE chunks (id INTEGER PRIMARY KEY, entry_id TEXT NOT NULL REFERENCES entries(id), hash TEXT NOT NULL DEFAULT '', modality TEXT NOT NULL, error TEXT NOT NULL DEFAULT '')`,
		`CREATE TABLE vectors (chunk_id INTEGER NOT NULL REFERENCES chunks(id), embedder TEXT NOT NULL, vec BLOB NOT NULL, PRIMARY KEY (chunk_id, embedder))`,
		`INSERT INTO entries VALUES ('01AAAAAAAAAAAAAAAAAAAAAAAA', '2026-11-18T10:00:00Z', 'test', '', 'me', 'note', '', '', 'V6 entry', 'Before upgrade', '', '', '')`,
		`PRAGMA user_version = 6`,
	} {
		if _, err := db.Exec(q); err != nil {
			t.Fatal(err)
		}
	}
	db.Close()

	// Upgrade v6 -> v7 (creates pre-v7-from-v6-*.db), then write a v7 entry into live DB + WAL.
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Insert(Entry{
		ID: newID(), TS: utc(time.Now()), Project: "test",
		Author: "me", Kind: "note", Title: "V7 entry", Body: "After upgrade",
	}); err != nil {
		t.Fatal(err)
	}
	s.Close()

	safety, ver, err := Restore("test", "")
	if err != nil {
		t.Fatalf("Restore: %v", err)
	}
	if ver != 6 {
		t.Errorf("restored schema = %d, want 6", ver)
	}
	if safety == "" {
		t.Fatal("expected pre-restore safety backup path")
	}

	// Verify restored live DB is schema 6, healthy, and has original v6 table/rows without v7 entry.
	live, err := sql.Open("sqlite", "file:"+filepath.Join(dir, "journal.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer live.Close()
	var liveVer int
	live.QueryRow(`PRAGMA user_version`).Scan(&liveVer)
	if liveVer != 6 {
		t.Errorf("live schema after restore = %d, want 6", liveVer)
	}
	var qc string
	live.QueryRow(`PRAGMA quick_check`).Scan(&qc)
	if qc != "ok" {
		t.Errorf("live quick_check = %q, want ok", qc)
	}
	var count int
	live.QueryRow(`SELECT count(*) FROM entries`).Scan(&count)
	if count != 1 {
		t.Errorf("live entries after restore = %d, want 1", count)
	}

	// Verify pre-restore safety backup holds the v7 DB with 2 entries.
	safeDB, err := sql.Open("sqlite", "file:"+safety)
	if err != nil {
		t.Fatal(err)
	}
	defer safeDB.Close()
	var safeVer, safeCount int
	safeDB.QueryRow(`PRAGMA user_version`).Scan(&safeVer)
	safeDB.QueryRow(`SELECT count(*) FROM entries`).Scan(&safeCount)
	if safeVer != schemaVersion || safeCount != 2 {
		t.Errorf("safety backup schema=%d entries=%d, want %d and 2", safeVer, safeCount, schemaVersion)
	}
}

func TestRestoreRejectsCorruptBackup(t *testing.T) {
	home := t.TempDir()
	t.Setenv("JRNL_HOME", home)
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Insert(Entry{
		ID: newID(), TS: utc(time.Now()), Project: "test",
		Author: "me", Kind: "note", Title: "keep me", Body: "intact",
	}); err != nil {
		t.Fatal(err)
	}
	s.Close()

	badPath := filepath.Join(home, "corrupt.db")
	if err := os.WriteFile(badPath, []byte("not a sqlite database"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, _, err := Restore("test", badPath); err == nil {
		t.Fatal("expected Restore to reject corrupt backup")
	}

	s2, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s2.Close()
	n, _, _, _, err := s2.Stats(Filter{})
	if err != nil || n != 1 {
		t.Fatalf("live db should remain intact with 1 entry, got %d (%v)", n, err)
	}
}

func TestDoctorFindsMiseShim(t *testing.T) {
	e := newEnv(t)
	shimDir := t.TempDir()
	shim := filepath.Join(shimDir, "jrnl")
	os.WriteFile(shim, []byte("#!/bin/sh\nexec mise exec -- jrnl \"$@\"\n"), 0o755)
	e.path = shimDir + ":" + os.Getenv("PATH")
	if doc := e.must("", "doctor"); !strings.Contains(doc, "mise shim") {
		t.Errorf("doctor should warn on mise shim:\n%s", doc)
	}
}

func TestListShowsAge(t *testing.T) {
	e := newEnv(t)
	e.must("Recent entry", "add", "--tag", "work")
	e.must("Old entry", "add", "--tag", "work", "--at", "3 days ago")
	out := e.must("", "list")
	if !strings.Contains(out, "just now") || !strings.Contains(out, "3d ago") {
		t.Errorf("list should show ages:\n%s", out)
	}
}

func TestShowIsFrontMatterThenBody(t *testing.T) {
	e := newEnv(t)
	id := firstID(e.must("true\n\nSecond paragraph.", "add", "--kind", "decision", "--tag", "a"))
	out := e.must("", "show", id)
	if !strings.HasPrefix(out, "---\nid: "+id+"\ntitle: \"true\"\n") || !strings.HasSuffix(out, "---\n\ntrue\n\nSecond paragraph.\n") {
		t.Errorf("unexpected show output:\n%s", out)
	}
}

func TestProjectBranchAndCommitFromGit(t *testing.T) {
	repo := t.TempDir()
	git := func(dir string, args ...string) {
		t.Helper()
		cmd := exec.Command("git", args...)
		cmd.Dir = dir
		cmd.Env = append(os.Environ(), "GIT_CONFIG_GLOBAL=/dev/null", "GIT_AUTHOR_NAME=t", "GIT_AUTHOR_EMAIL=t@t", "GIT_COMMITTER_NAME=t", "GIT_COMMITTER_EMAIL=t@t")
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	git(repo, "init", "-b", "main")
	git(repo, "remote", "add", "origin", "git@github.com:acme/rocket.git")
	os.WriteFile(filepath.Join(repo, "a.txt"), []byte("hi"), 0o644)
	git(repo, "add", "a.txt")
	git(repo, "commit", "-m", "init")

	e := newEnv(t)
	e.dir = repo
	if where := strings.TrimSpace(e.must("", "where")); !strings.HasSuffix(where, "/acme-rocket") {
		t.Fatalf("where = %q, want suffix /acme-rocket", where)
	}
	id := firstID(e.must("In main repo", "add", "--tag", "git"))
	if out := e.must("", "show", id); !strings.Contains(out, `branch: "main"`) || !strings.Contains(out, "commit: ") {
		t.Errorf("show in repo:\n%s", out)
	}

	wt := filepath.Join(t.TempDir(), "wt")
	git(repo, "worktree", "add", "-b", "feat-x", wt)
	e.dir = wt
	if where := strings.TrimSpace(e.must("", "where")); !strings.HasSuffix(where, "/acme-rocket") {
		t.Fatalf("worktree where = %q, want suffix /acme-rocket", where)
	}
	id2 := firstID(e.must("In worktree", "add", "--tag", "git"))
	if out := e.must("", "show", id2); !strings.Contains(out, `branch: "feat-x"`) {
		t.Errorf("show in worktree:\n%s", out)
	}
	t.Run("changed paths belong to the caller's checkout", func(t *testing.T) {
		e.t = t
		old := firstID(e.must("Queue limits before rename", "add", "--tag", "git", "--file", "a.txt"))
		fresh := firstID(e.must("Queue limits for new worker", "add", "--tag", "git", "--file", "000 unrelated.txt", "--file", "src/new job.go"))
		other := firstID(e.must("Queue limits elsewhere", "add", "--tag", "git", "--file", "other/new job.go"))
		git(wt, "mv", "a.txt", "renamed file.txt")
		if err := os.Mkdir(filepath.Join(wt, "src"), 0o755); err != nil {
			t.Fatal(err)
		}
		e.dir = filepath.Join(wt, "src")
		if err := os.WriteFile(filepath.Join(e.dir, "new job.go"), []byte("package job"), 0o644); err != nil {
			t.Fatal(err)
		}
		for _, args := range [][]string{{"context", "--changed"}, {"search", "--changed", "--keyword", "queue"}, {"context", "--changed", "--literal", "Queue"}} {
			out := e.must("", args...)
			if !strings.Contains(out, old) || !strings.Contains(out, fresh) || strings.Contains(out, other) || !strings.Contains(out, "src/new job.go") {
				t.Errorf("%v lost changed paths: %s", args, out)
			}
		}
		e.dir = repo
		if got := e.must("", "search", "--changed", "queue"); got != "" {
			t.Errorf("clean checkout searched the whole project: %s", got)
		}
	})

}

func TestSupersedes(t *testing.T) {
	e := newEnv(t)
	old := firstID(e.must("Use cloud reranker", "add", "--kind", "decision", "--tag", "search"))
	newer := firstID(e.must("Stay fully air-gapped", "add", "--kind", "decision", "--tag", "search", "--supersedes", old[:14]))
	if out := e.must("", "show", old); !strings.Contains(out, "superseded_by: ["+newer+"]") {
		t.Errorf("old decision should list superseded_by:\n%s", out)
	}
	if out := e.must("", "show", newer); !strings.Contains(out, "supersedes: ["+old+"]") {
		t.Errorf("new decision should list supersedes:\n%s", out)
	}
	e.must("", "link", newer[:14], old[:14], "--rm")
	if out := e.must("", "show", old); strings.Contains(out, "superseded_by:") {
		t.Errorf("unlinked decision should not list superseded_by:\n%s", out)
	}
}

func TestReadingStartsNoJournal(t *testing.T) {
	e := newEnv(t)
	for _, args := range [][]string{{"list"}, {"search", "anything"}, {"stats"}, {"show", "01M"}, {"reindex"}} {
		if _, errOut, err := e.run("", args...); err == nil || !strings.Contains(errOut, "no journal") {
			t.Errorf("%v: want no-journal error, got %v %q", args, err, errOut)
		}
	}
	if _, err := os.Stat(filepath.Join(e.home, "test", "journal.db")); err == nil {
		t.Error("reading commands created journal.db")
	}
	if doc := e.must("", "doctor"); !strings.Contains(doc, "jrnl add") {
		t.Errorf("doctor before first entry:\n%s", doc)
	}
}

func TestAddRefusesUnknownKindAndBadTag(t *testing.T) {
	e := newEnv(t)
	if _, errOut, err := e.run("hi", "add", "--kind", "bogus"); err == nil || !strings.Contains(errOut, "--kind") {
		t.Errorf("unknown kind should fail: %v %q", err, errOut)
	}
	if _, errOut, err := e.run("hi", "add", "--tag", "two words"); err == nil || !strings.Contains(errOut, "--tag") {
		t.Errorf("multi-word tag should fail: %v %q", err, errOut)
	}
}

func TestInvalidProjectFlagRefused(t *testing.T) {
	e := newEnv(t)
	e.dir = t.TempDir()
	for _, bad := range []string{"../escape", "Foo_Bar"} {
		if _, errOut, err := e.run("", "where", "--project", bad); err == nil || !strings.Contains(errOut, "--project") {
			t.Errorf("--project %q should be refused, got %v %q", bad, err, errOut)
		}
	}
}

func TestAddEntryLengthLimit(t *testing.T) {
	e := newEnv(t)
	// Rejecting an oversize entry on a new project must not create journal.db.
	if _, errOut, err := e.run(strings.Repeat("a", 1501), "add", "--tag", "auth"); err == nil || !strings.Contains(errOut, "1501 characters (max 1500)") || !strings.Contains(errOut, "--link") {
		t.Fatalf("1,501 ASCII chars should fail with count and --link hint: %v %q", err, errOut)
	}
	if _, err := os.Stat(filepath.Join(e.home, "test", "journal.db")); err == nil {
		t.Fatal("failed oversize add created journal.db")
	}

	// Exactly 1,500 ASCII chars and 1,500 multi-byte UTF-8 runes (4,500 bytes) both succeed.
	e.must("Exact boundary\n\n"+strings.Repeat("x", 1500-len("Exact boundary\n\n")), "add", "--tag", "auth")
	e.must("UTF-8 boundary\n\n"+strings.Repeat("—", 1500-len("UTF-8 boundary\n\n")), "add", "--tag", "auth")

	// Explicit --title is capped at 160 runes, and counts toward the 1,500-rune limit
	// when not already a prefix of body.
	e.must("short body", "add", "--tag", "auth", "--title", strings.Repeat("t", 160))
	if _, errOut, err := e.run("short body", "add", "--tag", "auth", "--title", strings.Repeat("t", 161)); err == nil || !strings.Contains(errOut, "--title is 161 characters (max 160)") {
		t.Errorf("161-char --title should fail: %v %q", err, errOut)
	}
	title100 := strings.Repeat("h", 100)
	e.must(strings.Repeat("b", 1400), "add", "--tag", "auth", "--title", title100)
	if _, errOut, err := e.run(strings.Repeat("b", 1401), "add", "--tag", "auth", "--title", title100); err == nil || !strings.Contains(errOut, "1501 characters (max 1500)") {
		t.Errorf("100-char --title + 1,401-char separate body should fail: %v %q", err, errOut)
	}
	// Repeating line 1 of body in --title must not double-count line 1.
	shared := "Shared heading line"
	e.must(shared+"\n\n"+strings.Repeat("c", 1500-len(shared+"\n\n")), "add", "--tag", "auth", "--title", shared)
}

func TestAddTagsRequiredNormalizedAndDeduped(t *testing.T) {
	e := newEnv(t)
	if _, errOut, err := e.run("Untagged note", "add"); err == nil || !strings.Contains(errOut, "--tag is required") {
		t.Fatalf("missing --tag on empty project should fail: %v %q", err, errOut)
	}
	if _, err := os.Stat(filepath.Join(e.home, "test", "journal.db")); err == nil {
		t.Fatal("failed untagged add created journal.db")
	}

	e.must("First deploy note", "add", "--tag", "deploy")
	e.must("Second deploy note", "add", "--tag", "deploy", "--tag", "secrets", "--tag", "embeddings", "--tag", "op-agent")

	// Missing --tag on an existing journal lists existing tags with counts.
	if _, errOut, err := e.run("Missing tag again", "add"); err == nil || !strings.Contains(errOut, "deploy 2") || !strings.Contains(errOut, "secrets 1") {
		t.Errorf("missing --tag should list existing tag counts: %v %q", err, errOut)
	}

	// Leading '#' is normalized quietly to the existing tag.
	if _, errOut, err := e.run("Third deploy note", "add", "--tag", "#deploy"); err != nil || errOut != "" {
		t.Errorf("--tag #deploy should normalize quietly: %v %q", err, errOut)
	}
	if stats := e.must("", "stats"); !strings.Contains(stats, "deploy 3") || strings.Contains(stats, "#deploy") {
		t.Errorf("expected deploy 3 without #deploy:\n%s", stats)
	}

	// Non-slug tags (uppercase, spaces, underscores, bare '#') are refused.
	for _, bad := range []string{"Deploy", "two words", "op_agent", "#", ""} {
		if _, errOut, err := e.run("Bad tag format", "add", "--tag", bad); err == nil || !strings.Contains(errOut, "--tag") {
			t.Errorf("--tag %q should fail: %v %q", bad, err, errOut)
		}
	}

	// Morphological duplicates are refused against existing tags and within one command.
	for _, dup := range []string{"deploys", "deployment", "deployed", "op-agents"} {
		if _, errOut, err := e.run("Duplicate stem tag", "add", "--tag", dup); err == nil || !strings.Contains(errOut, "duplicates existing tag") {
			t.Errorf("--tag %q should be refused as stem duplicate: %v %q", dup, err, errOut)
		}
	}
	if _, errOut, err := e.run("Intra-command stem dup", "add", "--tag", "billing", "--tag", "billings"); err == nil || !strings.Contains(errOut, "duplicates") {
		t.Errorf("same-command stem duplicate should fail: %v %q", err, errOut)
	}

	// Distinct new areas that resemble an existing tag succeed with a stderr hint;
	// clearly unrelated new areas succeed quietly.
	if _, errOut, err := e.run("Broker setup", "add", "--tag", "secretd"); err != nil || !strings.Contains(errOut, `new tag "secretd"`) || !strings.Contains(errOut, "secrets 1") {
		t.Errorf("--tag secretd should succeed and hint secrets 1: %v %q", err, errOut)
	}
	if _, errOut, err := e.run("Typo near embeddings", "add", "--tag", "embddings"); err != nil || !strings.Contains(errOut, `new tag "embddings"`) || !strings.Contains(errOut, "embeddings 1") {
		t.Errorf("--tag embddings should succeed and hint embeddings 1: %v %q", err, errOut)
	}
	if _, errOut, err := e.run("Unrelated new area", "add", "--tag", "billing"); err != nil || errOut != "" {
		t.Errorf("unrelated new tag should succeed quietly: %v %q", err, errOut)
	}
}

func TestAddRefusesContinuationTitles(t *testing.T) {
	e := newEnv(t)
	for _, bad := range []string{
		"Auth migration (part 2)",
		"Part 1: Auth migration",
		"Auth migration pt. 2",
		"Auth migration — continued",
		"Continued: Auth migration",
		"Auth migration (cont'd)",
		"Auth migration (cont.)",
		"[2/3] Auth migration",
		"Auth migration [1/2]",
	} {
		if _, errOut, err := e.run(bad+"\n\nDetails.", "add", "--tag", "auth"); err == nil || !strings.Contains(errOut, "continuation") {
			t.Errorf("continuation title %q should be refused: %v %q", bad, err, errOut)
		}
	}
	for _, okTitle := range []string{
		"Recall reaches 25/27 on reworded questions (15/22 short)",
		"Phase 2 rollout of Traffic Control",
		"Container startup and continuous profiling",
		"Third-party webhook retry",
		"One base-32 digit per part (hair 9, skin 6)",
	} {
		e.must(okTitle+"\n\nDetails.", "add", "--tag", "auth")
	}
}

func TestCloseNoteLimitAndTagInheritance(t *testing.T) {
	e := newEnv(t)
	todo := firstID(e.must("Fix token expiry race", "add", "--kind", "todo", "--tag", "auth", "--tag", "review"))
	if _, errOut, err := e.run("", "close", todo[:14], "--note", strings.Repeat("n", 1501)); err == nil || !strings.Contains(errOut, "1501 characters (max 1500)") {
		t.Fatalf("oversize close --note should fail: %v %q", err, errOut)
	}
	if out := e.must("", "list", "--status", "open"); !strings.Contains(out, todo) {
		t.Fatalf("failed close --note should leave entry open:\n%s", out)
	}
	e.must("", "close", todo[:14], "--note", "Added mutex around refresh.")
	if out := e.must("", "list", "--kind", "log", "--tag", "review"); !strings.Contains(out, "Closed: Fix token expiry race") || !strings.Contains(out, "#auth") || !strings.Contains(out, "#review") {
		t.Errorf("closing log entry should inherit closed entry tags:\n%s", out)
	}
}

func TestInsightsSingleProjectTextAndJSON(t *testing.T) {
	e := newEnv(t)
	// Reading a project with no journal must fail without creating journal.db.
	if _, errOut, err := e.run("", "insights"); err == nil || !strings.Contains(errOut, "no journal") {
		t.Fatalf("insights on missing project should fail: %v %q", err, errOut)
	}
	if _, err := os.Stat(filepath.Join(e.home, "test", "journal.db")); err == nil {
		t.Fatal("insights created journal.db")
	}
	for _, bad := range [][]string{
		{"insights", "--section", "bogus"},
		{"insights", "--min-sim", "1.5"},
		{"insights", "--stale", "notaduration"},
		{"insights", "--limit", "0"},
	} {
		if _, _, err := e.run("", bad...); err == nil {
			t.Errorf("%v: expected validation error", bad)
		}
	}

	// Build a controlled journal directly with known vectors and timestamps.
	// Fixed JRNL_NOW in env is 2026-11-19T15:30:00+01:00 (14:30:00Z).
	t.Setenv("JRNL_HOME", e.home)
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	ins := func(ent Entry, vec []float32) {
		t.Helper()
		ent.Project = "test"
		ent.Author = "me"
		if err := s.Insert(ent); err != nil {
			t.Fatal(err)
		}
		if vec != nil {
			if err := s.SetVec(ent.ID, vec, localID); err != nil {
				t.Fatal(err)
			}
		}
	}
	// Decisions: d0 superseded by d1; d1 and d2 are active and unlinked (cos ~0.99);
	// d3 is active and linked to d1 so it must NOT show up as unlinked.
	ins(Entry{ID: "01DEC000000000000000000000", TS: "2026-11-01T10:00:00Z", Session: "s1", Kind: "decision", Title: "Old replaced rule", Body: "Old replaced rule", Tags: []string{"auth"}}, []float32{1, 0, 0, 0})
	ins(Entry{ID: "01DEC100000000000000000001", TS: "2026-11-05T10:00:00Z", Session: "s1", Kind: "decision", Title: "Floor lead owns floor", Body: "Floor lead owns floor", Tags: []string{"auth"}, Supersedes: []string{"01DEC000000000000000000000"}}, []float32{1, 0, 0, 0})
	ins(Entry{ID: "01DEC200000000000000000002", TS: "2026-11-10T10:00:00Z", Session: "s2", Kind: "decision", Title: "Hand moves win over floor lead", Body: "Hand moves win over floor lead", Tags: []string{"auth"}}, []float32{0.99, 0.14, 0, 0})
	ins(Entry{ID: "01DEC300000000000000000003", TS: "2026-11-11T10:00:00Z", Session: "s2", Kind: "decision", Title: "Linked auth follow-up", Body: "Linked auth follow-up", Tags: []string{"auth"}, Links: []string{"01DEC100000000000000000001", "01DEC200000000000000000002"}}, []float32{0.99, -0.14, 0, 0})

	// Bugs: economy.go hits 2 sessions (3 bugs) -> magnet; shakeout.go hits 1 session (2 bugs) -> excluded.
	// b1 (s1) and b3 (s2) share vector direction -> cross-session cluster;
	// b1 (s1) and b2 (s1) are in the same session -> excluded from cross-session cluster.
	ins(Entry{ID: "01BUG100000000000000000001", TS: "2026-11-05T12:00:00Z", Session: "s1", Kind: "bug", Title: "Economy overflow on load", Body: "Economy overflow on load", Tags: []string{"economy"}, Files: []string{"src/economy.go", "src/shakeout.go"}}, []float32{0, 1, 0, 0})
	ins(Entry{ID: "01BUG200000000000000000002", TS: "2026-11-05T13:00:00Z", Session: "s1", Kind: "bug", Title: "Economy second same-session bug", Body: "Economy second same-session bug", Tags: []string{"economy"}, Files: []string{"src/economy.go", "src/shakeout.go"}}, []float32{0, 1, 0, 0})
	ins(Entry{ID: "01BUG300000000000000000003", TS: "2026-11-12T12:00:00Z", Session: "s2", Kind: "bug", Title: "Economy drift after save", Body: "Economy drift after save", Tags: []string{"economy"}, Files: []string{"src/economy.go"}}, []float32{0, 0.98, 0.19, 0})

	// Open & closed work: t1 is 10d old (stale); t2 is today (fresh); t3 closed in 4h.
	ins(Entry{ID: "01OPN100000000000000000001", TS: "2026-11-09T14:30:00Z", Session: "s1", Kind: "todo", Title: "Stale phone tutorial bug", Body: "Stale phone tutorial bug", Status: "open", Tags: []string{"hud"}}, []float32{0, 0, 1, 0})
	ins(Entry{ID: "01OPN200000000000000000002", TS: "2026-11-19T12:00:00Z", Session: "s2", Kind: "todo", Title: "Fresh todo today", Body: "Fresh todo today", Status: "open", Tags: []string{"hud"}}, []float32{0, 0, 0, 1})
	ins(Entry{ID: "01CLS100000000000000000001", TS: "2026-11-18T10:00:00Z", Session: "s2", Kind: "todo", Title: "Closed todo", Body: "Closed todo", Status: "open", Tags: []string{"hud"}}, []float32{0, 0, 0, 1})
	if _, err := s.db.Exec(`UPDATE entries SET status = 'closed', closed_at = '2026-11-18T14:00:00Z' WHERE id = '01CLS100000000000000000001'`); err != nil {
		t.Fatal(err)
	}
	s.Close()

	// JSON output check.
	raw := e.must("", "insights", "--json")
	var got ProjectInsights
	if err := json.Unmarshal([]byte(raw), &got); err != nil {
		t.Fatalf("invalid JSON from insights --json: %v\n%s", err, raw)
	}
	if got.ActiveDecisions != 3 || got.SupersededDecisions != 1 {
		t.Errorf("decisions = %d active / %d superseded, want 3 / 1", got.ActiveDecisions, got.SupersededDecisions)
	}
	if len(got.UnlinkedDecisions) != 1 || got.UnlinkedDecisions[0].Newer.ID != "01DEC200000000000000000002" || got.UnlinkedDecisions[0].Older.ID != "01DEC100000000000000000001" {
		t.Errorf("unlinked_decisions = %+v, want only DEC2 -> DEC1", got.UnlinkedDecisions)
	}
	if !strings.Contains(got.UnlinkedDecisions[0].Hint, "jrnl link 01DEC20000 01DEC10000 --supersedes") {
		t.Errorf("unexpected hint: %q", got.UnlinkedDecisions[0].Hint)
	}
	if len(got.BugFiles) != 1 || got.BugFiles[0].Path != "src/economy.go" || got.BugFiles[0].Sessions != 2 || got.BugFiles[0].Bugs != 3 {
		t.Errorf("bug_files = %+v, want only src/economy.go (2 sessions, 3 bugs)", got.BugFiles)
	}
	if len(got.BugClusters) != 2 {
		t.Errorf("bug_clusters = %+v, want 2 cross-session pairs (b1-b3 and b2-b3, not b1-b2)", got.BugClusters)
	}
	if got.StaleOpenCount != 1 || len(got.StaleOpen) != 1 || got.StaleOpen[0].ID != "01OPN100000000000000000001" || got.StaleOpen[0].LaterSessions != 1 {
		t.Errorf("stale_open = %+v (count %d), want only OPN1 with 1 later session", got.StaleOpen, got.StaleOpenCount)
	}
	if got.CloseSpeed == nil || got.CloseSpeed.Closed != 1 || got.CloseSpeed.MedianHours != 4.0 {
		t.Errorf("close_speed = %+v, want 1 closed / 4.0h median", got.CloseSpeed)
	}

	// Section filter omits non-requested sections.
	openOnlyRaw := e.must("", "insights", "--section", "open", "--json")
	var openOnly ProjectInsights
	if err := json.Unmarshal([]byte(openOnlyRaw), &openOnly); err != nil {
		t.Fatal(err)
	}
	if len(openOnly.UnlinkedDecisions) != 0 || len(openOnly.BugFiles) != 0 || len(openOnly.StaleOpen) != 1 {
		t.Errorf("--section open leaked other sections: %+v", openOnly)
	}

	// Text output includes actionable hint and magnets, omits single-session shakeout.go.
	txt := e.must("", "insights")
	for _, want := range []string{"jrnl link 01DEC20000 01DEC10000 --supersedes", "src/economy.go", "Stale phone tutorial bug", "median 4.0h"} {
		if !strings.Contains(txt, want) {
			t.Errorf("text output missing %q:\n%s", want, txt)
		}
	}
	if strings.Contains(txt, "src/shakeout.go") {
		t.Errorf("single-session file should not appear as bug magnet:\n%s", txt)
	}
}

func TestInsightsAllPortfolioAndEchoes(t *testing.T) {
	e := newEnv(t)
	// Empty journal home returns valid empty JSON with exit 0.
	emptyRaw := e.must("", "insights", "--all", "--json")
	var emptyRep PortfolioInsights
	if err := json.Unmarshal([]byte(emptyRaw), &emptyRep); err != nil || len(emptyRep.Projects) != 0 {
		t.Fatalf("empty --all --json = %q err=%v", emptyRaw, err)
	}

	t.Setenv("JRNL_HOME", e.home)
	add := func(proj string, ent Entry, vec []float32) {
		t.Helper()
		s, err := Open(proj)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		ent.Project = proj
		ent.Author = "me"
		if err := s.Insert(ent); err != nil {
			t.Fatal(err)
		}
		if err := s.SetVec(ent.ID, vec, localID); err != nil {
			t.Fatal(err)
		}
	}
	add("proj-a", Entry{ID: "01PA0000000000000000000001", TS: "2026-11-10T10:00:00Z", Session: "sa", Kind: "decision", Title: "Mise shims off PATH", Body: "Mise shims off PATH", Tags: []string{"setup"}}, []float32{1, 0, 0, 0})
	add("proj-b", Entry{ID: "01PB0000000000000000000001", TS: "2026-11-11T10:00:00Z", Session: "sb", Kind: "decision", Title: "Claude uses mise shims", Body: "Claude uses mise shims", Tags: []string{"setup"}}, []float32{0.96, 0.28, 0, 0})
	add("proj-a", Entry{ID: "01PA0000000000000000000002", TS: "2026-11-05T10:00:00Z", Session: "sa", Kind: "bug", Title: "Staging RPC 403", Body: "Staging RPC 403", Status: "open", Tags: []string{"deploy"}}, []float32{0, 1, 0, 0})
	add("proj-b", Entry{ID: "01PB0000000000000000000002", TS: "2026-11-06T10:00:00Z", Session: "sb", Kind: "bug", Title: "Staging node unreachable", Body: "Staging node unreachable", Tags: []string{"deploy"}}, []float32{0, 0.95, 0.31, 0})

	raw := e.must("", "insights", "--all", "--json")
	var got PortfolioInsights
	if err := json.Unmarshal([]byte(raw), &got); err != nil {
		t.Fatalf("invalid portfolio JSON: %v\n%s", err, raw)
	}
	if len(got.Projects) != 2 || got.TotalEntries != 4 {
		t.Fatalf("projects=%d total=%d, want 2 and 4", len(got.Projects), got.TotalEntries)
	}
	if len(got.DecisionEchoes) != 1 || got.DecisionEchoes[0].A.Project == got.DecisionEchoes[0].B.Project {
		t.Errorf("decision_echoes = %+v, want 1 cross-project echo", got.DecisionEchoes)
	}
	if len(got.BugEchoes) != 1 || got.BugEchoes[0].A.Project == got.BugEchoes[0].B.Project {
		t.Errorf("bug_echoes = %+v, want 1 cross-project bug echo", got.BugEchoes)
	}
	if len(got.OpenBugs) != 1 || got.OpenBugs[0].Project != "proj-a" || got.OpenBugs[0].ID != "01PA0000000000000000000002" {
		t.Errorf("open_bugs = %+v, want proj-a open bug", got.OpenBugs)
	}

	filtered := e.must("", "insights", "--all", "--kind", "bug", "--status", "open", "--json")
	var bugs PortfolioInsights
	if err := json.Unmarshal([]byte(filtered), &bugs); err != nil || bugs.TotalEntries != 1 || len(bugs.Projects) != 1 || bugs.Projects[0].Project != "proj-a" || len(bugs.DecisionEchoes) != 0 {
		t.Errorf("portfolio filters leaked other records: %d entries, %v", bugs.TotalEntries, err)
	}
	scoped := e.must("", "insights", "--all", "--exclude", "01pa0000000000000000000002", "--exclude", "01PB0000000000000000000001", "--json")
	var remaining PortfolioInsights
	if err := json.Unmarshal([]byte(scoped), &remaining); err != nil || remaining.TotalEntries != 2 || len(remaining.OpenBugs) != 0 {
		t.Errorf("wrong portfolio exclusions: %d entries, %v", remaining.TotalEntries, err)
	}
	add("proj-c", Entry{ID: "01PC0000000000000000000001", TS: "2026-11-11T10:00:00Z", Kind: "log", Title: "Unrelated job"}, []float32{0, 0, 1, 0})
	scoped = e.must("", "insights", "--all", "--exclude", "01pc", "--json")
	if err := json.Unmarshal([]byte(scoped), &remaining); err != nil || remaining.TotalEntries != 4 {
		t.Errorf("prefix should exclude within its own project: %d entries, %v", remaining.TotalEntries, err)
	}
	txt := e.must("", "insights", "--all")
	for _, want := range []string{"proj-a", "proj-b", "Mise shims off PATH", "Staging RPC 403"} {
		if !strings.Contains(txt, want) {
			t.Errorf("portfolio text output missing %q:\n%s", want, txt)
		}
	}
}

func TestRmErases(t *testing.T) {
	e := newEnv(t)
	secret := "TOP_SECRET_TOKEN_XYZ_987654"
	id := firstID(e.must("Accidental leak: "+secret, "add", "--tag", "secrets"))
	e.must("Keep this normal note", "add", "--tag", "secrets")
	e.must("", "rm", id[:14])
	for _, name := range []string{"journal.db", "journal.db-wal"} {
		b, err := os.ReadFile(filepath.Join(e.home, "test", name))
		if err != nil {
			continue
		}
		if bytes.Contains(b, []byte(secret)) {
			t.Errorf("erased secret still present in %s", name)
		}
	}
}

func TestLikeWildcardsEscaped(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	e1 := Entry{ID: "01AAAAAAAAAAAAAAAAAAAAAAAA", TS: "2026-11-19T12:00:00Z", Project: "test", Kind: "note",
		Title: "one", Body: "one", Files: []string{"src/fooXbar.go"}}
	e2 := Entry{ID: "01BBBBBBBBBBBBBBBBBBBBBBBB", TS: "2026-11-19T12:01:00Z", Project: "test", Kind: "note",
		Title: "two", Body: "two", Files: []string{"src/foo_bar.go"}}
	for _, e := range []Entry{e1, e2} {
		if err := s.Insert(e); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := s.Resolve("%"); err == nil {
		t.Error("Resolve('%') should not match arbitrary entries")
	}
	if _, err := s.Resolve("01_"); err == nil {
		t.Error("Resolve('01_') should not treat _ as a wildcard")
	}
	es, err := s.List(Filter{File: "foo_bar.go"}, 10, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(es) != 1 || es[0].ID != e2.ID {
		t.Errorf("--file foo_bar.go matched %d entries, want only foo_bar.go", len(es))
	}
}

// Exercises incremental addSince + loadVecs, vector+keyword ranking, score
// gating, and queries with >255 distinct terms without needing the 128 MB model.
func TestMemIndexIncrementalAndManyTerms(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	var words []string
	for i := range 270 {
		words = append(words, fmt.Sprintf("tok%03d", i))
	}
	body := strings.Join(words, " ")
	e1 := Entry{ID: "01AAAAAAAAAAAAAAAAAAAAAAAA", TS: "2026-11-19T12:00:00Z", Project: "test", Kind: "note",
		Title: "many", Body: body}
	if err := s.Insert(e1); err != nil {
		t.Fatal(err)
	}
	idx, err := buildMemIndex(s, localID)
	if err != nil {
		t.Fatal(err)
	}
	if idx.missing() != 1 {
		t.Fatalf("want 1 missing vector, got %d", idx.missing())
	}
	// Store e1's vector after index build and load incrementally.
	if err := s.SetVec(e1.ID, []float32{1, 0, 0, 0}, localID); err != nil {
		t.Fatal(err)
	}
	if err := idx.loadVecs(s); err != nil {
		t.Fatal(err)
	}
	if idx.missing() != 0 {
		t.Fatalf("want 0 missing vectors after loadVecs, got %d", idx.missing())
	}
	// Insert a second entry with its vector and update incrementally via addSince.
	e2 := Entry{ID: "01BBBBBBBBBBBBBBBBBBBBBBBB", TS: "2026-11-19T12:01:00Z", Project: "test", Kind: "bug",
		Title: "Auth failure", Body: "Users could not sign in"}
	if err := s.Insert(e2); err != nil {
		t.Fatal(err)
	}
	if err := s.SetVec(e2.ID, []float32{0, 1, 0, 0}, localID); err != nil {
		t.Fatal(err)
	}
	if err := idx.addSince(s); err != nil {
		t.Fatal(err)
	}
	cands := idx.rank("unrelated", []float32{0, 1, 0, 0}, nil, "")
	if len(cands) != 1 || cands[0].id != e2.ID || cands[0].sim < 0.99 {
		t.Errorf("incremental vector match failed: %+v", cands)
	}
	// A query with 270 distinct terms must match all 270 without uint8 overflow.
	cands = idx.rank(body, nil, nil, "")
	if len(cands) == 0 || cands[0].id != e1.ID || !cands[0].allTerms {
		t.Errorf("270-term query failed allTerms check: %+v", cands)
	}
}

func TestPruneRemovesUnusedVectors(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	e := Entry{ID: newID(), TS: "2026-11-19T12:00:00Z", Project: "test", Kind: "note", Title: "Note", Body: "Note"}
	if err := s.Insert(e); err != nil {
		t.Fatal(err)
	}
	if err := s.SetVec(e.ID, []float32{1, 0, 0, 0}, localID); err != nil {
		t.Fatal(err)
	}
	if err := s.SetVec(e.ID, []float32{0, 1, 0, 0}, "old-model@local:deadbee"); err != nil {
		t.Fatal(err)
	}
	unused, err := s.Unused(localID)
	if err != nil || len(unused) != 1 || unused[0].Key != "old-model@local:deadbee" {
		t.Fatalf("Unused = %v %v", unused, err)
	}
	if err := s.Prune(localID); err != nil {
		t.Fatal(err)
	}
	unused, _ = s.Unused(localID)
	if len(unused) != 0 {
		t.Errorf("want 0 unused vectors after Prune, got %v", unused)
	}
	if w, _ := s.Waiting(localID); w != 0 {
		t.Errorf("current model vector should remain, waiting = %d", w)
	}
}

func TestServerUnloadSkipsBackfilling(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	sv := newServer()
	defer sv.stop()
	sv.projects["test"] = &served{s: s, used: time.Now().Add(-time.Hour), backfilling: true}
	sv.unload(time.Now())
	if sv.projects["test"] == nil {
		t.Fatal("unload closed a journal whose backfill is still running")
	}
	sv.projects["test"].backfilling = false
	sv.unload(time.Now())
	if sv.projects["test"] != nil {
		t.Fatal("unload did not close idle journal once backfill finished")
	}
}

func TestServeIndexAfterDeletingNewest(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	e1 := Entry{ID: "01AAAAAAAAAAAAAAAAAAAAAAAA", TS: "2026-11-19T12:00:00Z", Project: "test", Kind: "note", Title: "Alpha", Body: "alpha entry"}
	e2 := Entry{ID: "01BBBBBBBBBBBBBBBBBBBBBBBB", TS: "2026-11-19T12:01:00Z", Project: "test", Kind: "note", Title: "Beta", Body: "beta entry"}
	s.Insert(e1)
	s.Insert(e2)
	sv := newServer()
	defer sv.stop()
	sv.mu.Lock()
	p, err := sv.project("test")
	sv.mu.Unlock()
	if err != nil || len(p.idx.ids) != 2 {
		t.Fatalf("initial index: %v len=%d", err, len(p.idx.ids))
	}
	// Delete e2 and insert e3 (which reuses e2's SQLite rowid).
	if err := s.Delete(e2.ID); err != nil {
		t.Fatal(err)
	}
	e3 := Entry{ID: "01CCCCCCCCCCCCCCCCCCCCCCCC", TS: "2026-11-19T12:02:00Z", Project: "test", Kind: "note", Title: "Gamm", Body: "gamm entry"}
	if err := s.Insert(e3); err != nil {
		t.Fatal(err)
	}
	sv.mu.Lock()
	p, err = sv.project("test")
	sv.mu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(p.idx.ids, []string{e1.ID, e3.ID}) {
		t.Errorf("index missed delete+reinsert of last row: got %v", p.idx.ids)
	}
}

func TestOlderVersion(t *testing.T) {
	if !older("4.1.0", "4.1.1") || !older("dev", "4.1.0") || older("4.1.1", "4.1.0") || older("4.1.0", "dev") || older("4.1.0", "4.1.0") {
		t.Error("unexpected older() result")
	}
}

// --- Tests below use the real built-in model (128 MB) and skip where absent. ---

func TestBuiltInEmbedder(t *testing.T) {
	needLocalModel(t)
	e := newEnv(t)
	e.extra = []string{"JRNL_MODEL_DIR=" + localDir()}
	login := firstID(e.must("Users could not sign in after the token refresh.", "add", "--tag", "auth"))
	e.must("Chose Go over Bun for the CLI.", "add", "--kind", "decision", "--tag", "cli")
	if out := e.must("", "search", "--fast", "why do logins fail after refreshing credentials"); !strings.HasPrefix(out, login) {
		t.Errorf("a reworded question should find the sign-in entry first:\n%s", out)
	}
	if doc := e.must("", "doctor"); !strings.Contains(doc, "bge-small-en-v1.5 in this binary") || strings.Contains(doc, "waiting") {
		t.Errorf("doctor should show the built-in model with nothing waiting:\n%s", doc)
	}
}

func TestServeAndQueryEndToEnd(t *testing.T) {
	needLocalModel(t)
	e := newEnv(t)
	e.extra = []string{"JRNL_MODEL_DIR=" + localDir()}
	login := firstID(e.must("Users could not sign in after the token refresh.", "add", "--kind", "bug", "--tag", "auth"))
	dec := firstID(e.must("Keep jrnl completely offline with built-in embeddings.", "add", "--kind", "decision", "--tag", "embeddings"))

	e.must("", "serve", "--background")
	sock := filepath.Join(e.home, ".run", "jrnl.sock")
	for i := range 100 {
		if _, _, ok := runningServer(sock); ok {
			break
		}
		if i == 99 {
			t.Fatal("jrnl serve did not start")
		}
		time.Sleep(50 * time.Millisecond)
	}

	// Hook GET /search finds by meaning and respects exclude.
	v := url.Values{"project": {"test"}, "q": {"why do logins fail after refreshing credentials"}, "limit": {"5"}}
	r, err := socketClient(sock).Get("http://jrnl/search?" + v.Encode())
	if err != nil {
		t.Fatal(err)
	}
	b, _ := io.ReadAll(r.Body)
	r.Body.Close()
	if r.StatusCode != 200 || !strings.HasPrefix(string(b), login) {
		t.Fatalf("GET /search = %d %q, want %s", r.StatusCode, string(b), login)
	}
	v.Set("exclude", login)
	r, _ = socketClient(sock).Get("http://jrnl/search?" + v.Encode())
	b, _ = io.ReadAll(r.Body)
	r.Body.Close()
	if strings.Contains(string(b), login) {
		t.Errorf("excluded entry still returned: %q", string(b))
	}

	// CLI search routes through jrnl serve POST /query.
	if out := e.must("", "search", "--fast", "why do logins fail after refreshing credentials"); !strings.HasPrefix(out, login) {
		t.Errorf("CLI search via server:\n%s", out)
	}

	// Identical lookup words, different information needs. A hook must
	// stay quiet when there is no count, just like POST /query.
	v = url.Values{"project": {"test"}, "q": {"token refresh"}, "question": {"How many token refreshes failed?"}}
	r, err = socketClient(sock).Get("http://jrnl/search?" + v.Encode())
	if err != nil {
		t.Fatal(err)
	}
	b, _ = io.ReadAll(r.Body)
	r.Body.Close()
	if r.StatusCode != 200 || len(b) != 0 {
		t.Errorf("GET leaked a related note: %d %q", r.StatusCode, b)
	}
	if out := e.must("", "search", "--fast", "--json", "--question", v.Get("question"), v.Get("q")); !strings.Contains(out, "insufficient") || strings.Contains(out, login) {
		t.Errorf("unexpected POST result: %s", out)
	}
	v.Set("question", "What failed after the token refresh?")
	r, err = socketClient(sock).Get("http://jrnl/search?" + v.Encode())
	if err != nil {
		t.Fatal(err)
	}
	b, _ = io.ReadAll(r.Body)
	r.Body.Close()
	if r.StatusCode != 200 || !strings.HasPrefix(string(b), login) || !strings.Contains(string(b), "supported") {
		t.Errorf("GET missed the answer: %d %q", r.StatusCode, b)
	}

	// Adding a similar decision suggests superseding the earlier one.
	_, errOut, err := e.run("Keep jrnl air-gapped with only local built-in embeddings.", "add", "--kind", "decision", "--tag", "embeddings")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(errOut, dec) || !strings.Contains(errOut, "--supersedes") {
		t.Errorf("decision add should suggest superseding %s, stderr:\n%s", dec, errOut)
	}
}

func TestServeBackfill(t *testing.T) {
	needLocalModel(t)
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("p")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	login := Entry{ID: newID(), TS: time.Now().UTC().Format(time.RFC3339), Project: "p", Kind: "bug",
		Title: "Users could not sign in after the token refresh", Body: "Users could not sign in after the token refresh"}
	other := Entry{ID: newID(), TS: time.Now().UTC().Format(time.RFC3339), Project: "p", Kind: "decision",
		Title: "Chose Go over Bun for the CLI", Body: "Chose Go over Bun for the CLI"}
	for _, e := range []Entry{login, other} {
		if err := s.Insert(e); err != nil {
			t.Fatal(err)
		}
	}
	// One of them has a vector from an older embedder revision.
	if err := s.SetVec(other.ID, make([]float32, 8), "old-model@elsewhere"); err != nil {
		t.Fatal(err)
	}
	sv := newServer()
	sv.backfillDelay = 0
	defer sv.stop()
	q := "why do logins fail after refreshing credentials"
	for i := 0; ; i++ {
		sv.mu.Lock()
		hits, err := sv.search("p", q, 5)
		sv.mu.Unlock()
		if err != nil {
			t.Fatal(err)
		}
		if len(hits) > 0 && hits[0].Entry.ID == login.ID && slices.Contains(hits[0].Via, "vector") {
			break
		}
		if i == 100 {
			t.Fatalf("not found by meaning after 5 s of backfill: %v", hits)
		}
		time.Sleep(50 * time.Millisecond)
	}
	var n int
	s.db.QueryRow(`SELECT count(*) FROM vectors WHERE embedder = ?`, localID).Scan(&n)
	if n != 2 {
		t.Errorf("want both entries' vectors stored by localID, got %d", n)
	}
}

func TestBrokenModelWaits(t *testing.T) {
	needLocalModel(t)
	e := newEnv(t)
	broken := t.TempDir()
	os.WriteFile(filepath.Join(broken, "model.onnx"), []byte("junk"), 0o644)
	tok, _ := os.ReadFile(filepath.Join(localDir(), "tokenizer.json"))
	os.WriteFile(filepath.Join(broken, "tokenizer.json"), tok, 0o644)
	e.extra = []string{"JRNL_MODEL_DIR=" + broken}
	id := firstID(e.must("Users could not sign in after the token refresh.", "add", "--tag", "auth"))
	if doc := e.must("", "doctor"); !strings.Contains(doc, "1 item(s) waiting") {
		t.Errorf("the entry should wait for reindex:\n%s", doc)
	}
	e.extra = []string{"JRNL_MODEL_DIR=" + localDir()}
	if out := e.must("", "reindex"); !strings.Contains(out, "embedded 1 ") {
		t.Fatalf("reindex with the model fixed: %q", out)
	}
	if out := e.must("", "search", "--fast", "why do logins fail after refreshing credentials"); !strings.HasPrefix(out, id) {
		t.Errorf("not found by meaning after reindex:\n%s", out)
	}
}

func TestModelDownload(t *testing.T) {
	needLocalModel(t)
	var corrupt atomic.Bool
	hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		for _, f := range localFiles {
			if r.URL.Path == "/"+localRepo+"/resolve/"+localRev+"/"+f[1] {
				if corrupt.Load() && f[0] == "model.onnx" {
					io.WriteString(w, "<html>please log in to the hotel wifi</html>")
					return
				}
				http.ServeFile(w, r, filepath.Join(localDir(), f[0]))
				return
			}
		}
		http.NotFound(w, r)
	}))
	t.Cleanup(hub.Close)
	e := newEnv(t)
	dir := filepath.Join(t.TempDir(), "model")
	e.extra = []string{"JRNL_MODEL_DIR=" + dir, "JRNL_MODELS_URL=" + hub.URL}
	corrupt.Store(true)
	e.must("Users could not sign in after the token refresh.", "add", "--tag", "auth")
	if _, errOut, _ := e.run("", "reindex"); !strings.Contains(errOut, "SHA-256") {
		t.Errorf("a wrong file should be refused: %q", errOut)
	}
	if _, err := os.Stat(filepath.Join(dir, "model.onnx")); err == nil {
		t.Error("the wrong file was kept")
	}
	corrupt.Store(false)
	if out := e.must("", "reindex"); !strings.Contains(out, "embedded 1 ") {
		t.Fatalf("reindex after downloading: %q", out)
	}
}

func TestLocalTokenWindow(t *testing.T) {
	needLocalModel(t)
	p, err := local.load(false)
	if err != nil {
		t.Fatal(err)
	}
	code := strings.Repeat("src/server/services/ServiceMarket.luau:142 0x7f3e9ab2c4 ", 80)
	accents := strings.Repeat("Résumé café naïve façade über Ångström — ", 120)
	short := "Users could not sign in after the token refresh."
	in := []string{code, accents, short}
	out := fitTokens(p, in)
	batch := backends.NewBatch(len(out))
	defer batch.Destroy()
	backends.TokenizeInputs(batch, p.Model.Tokenizer, out)
	for i, x := range batch.Input {
		if n := len(x.TokenIDs); n > 512 {
			t.Errorf("text %d: %d tokens after cutting, want at most 512", i, n)
		}
		if !strings.HasPrefix(in[i], out[i]) || (i < 2 && len(out[i]) < 200) {
			t.Errorf("text %d: want a long prefix of the original, got %d bytes", i, len(out[i]))
		}
	}
	if out[2] != short {
		t.Errorf("short text changed: %q", out[2])
	}
	if _, err := local.embed([]string{code}, false); err != nil {
		t.Errorf("embedding long text: %v", err)
	}
}

func TestLocalResetDuringEmbedding(t *testing.T) {
	needLocalModel(t)
	texts := []string{"Users could not sign in after the token refresh.", "Chose Go over Bun for the CLI.",
		"Refunds failed when the card network timed out.", "The tutorial card stayed after the last step.", "Rival studios poach developers."}
	want, err := local.embed(texts, false)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	stop := make(chan struct{})
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stop:
				return
			default:
				local.reset()
			}
		}
	}()
	for range 5 {
		got, err := local.embed(texts, false)
		if err != nil {
			t.Fatal(err)
		}
		for i := range texts {
			if c := dot(got[i], want[i]); c < 0.9999 {
				t.Errorf("text %d: vector changed across a reset, cosine %.5f", i, c)
			}
		}
	}
	close(stop)
	wg.Wait()
}

func TestRejectEmptyID(t *testing.T) {
	e := newEnv(t)
	id := firstID(e.must("", "add", "--tag", "test", "Keep this entry"))
	if _, _, err := e.run("", "rm", ""); err == nil {
		t.Error("rm accepted an empty ID")
	}
	e.must("", "show", id)
}

func TestConflictingLinks(t *testing.T) {
	e := newEnv(t)
	id := firstID(e.must("", "add", "--tag", "test", "Original entry"))
	if _, _, err := e.run("", "add", "--tag", "test", "--link", id, "--supersedes", id[:12], "Conflicting entry"); err == nil {
		t.Error("accepted two link types for the same target")
	}
	if strings.Contains(e.must("", "list"), "Conflicting entry") {
		t.Error("conflicting entry was saved")
	}
}

func TestNegativeSearchLimit(t *testing.T) {
	e := newEnv(t)
	e.must("", "add", "--tag", "test", "Original entry")
	for _, mode := range []string{"--fast", "--newest"} {
		_, stderr, err := e.run("", "search", mode, "--limit", "-1", "original")
		if err == nil || !strings.Contains(stderr, "--limit") || strings.Contains(stderr, "panic:") {
			t.Errorf("%s: expected a limit error, got %v %s", mode, err, stderr)
		}
	}
}

func TestRestoreWhileOpen(t *testing.T) {
	e := newEnv(t)
	t.Setenv("JRNL_HOME", e.home)
	e.must("", "add", "--tag", "test", "Original entry")
	backup := strings.TrimSpace(e.must("", "backup"))
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	id := firstID(e.must("", "add", "--tag", "test", "Concurrent writer"))
	_, stderr, err := e.run("", "restore", "--yes", backup)
	s.Close()
	if err == nil || !strings.Contains(stderr, "in use") {
		t.Fatalf("expected restore to refuse an active journal, got %v %s", err, stderr)
	}
	e.must("", "show", id)
	e.must("", "restore", "--yes", backup)
	if _, _, err := e.run("", "show", id); err == nil {
		t.Error("restore after close did not replace the journal")
	}
}

func TestRestoreFutureSchema(t *testing.T) {
	e := newEnv(t)
	e.must("", "add", "--tag", "test", "Original entry")
	backup := strings.TrimSpace(e.must("", "backup"))
	db, err := sql.Open("sqlite", backup)
	if err != nil {
		t.Fatal(err)
	}
	_, err = db.Exec(fmt.Sprintf("PRAGMA user_version = %d", schemaVersion+1))
	db.Close()
	if err != nil {
		t.Fatal(err)
	}
	id := firstID(e.must("", "add", "--tag", "test", "Keep this entry"))
	if _, _, err := e.run("", "restore", "--yes", backup); err == nil {
		t.Error("restored an unsupported schema")
	}
	e.must("", "show", id)
}
