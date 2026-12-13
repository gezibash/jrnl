package main

import (
	"database/sql"
	"fmt"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestCodexJournalSessions(t *testing.T) {
	e := newEnv(t)
	e.extra = []string{"CLAUDE_CODE_SESSION_ID=", "CODEX_THREAD_ID=thread-a", "CODEX_SESSION_ID=ephemeral"}
	item := firstID(e.must("", "add", "--tag", "index", "--kind", "todo", "Rebuild the index"))
	e.extra = []string{"CLAUDE_CODE_SESSION_ID=", "CODEX_THREAD_ID=thread-b"}
	e.must("", "close", item, "--note", "Index rebuilt and verified")
	if got := e.must("", "list", "--session", "last"); !strings.Contains(got, item) || strings.Contains(got, "Closed:") {
		t.Errorf("wrong previous session: %s", got)
	}
	if got := e.must("", "list", "--session", "current", "--author", "codex"); !strings.Contains(got, "Closed:") || strings.HasPrefix(got, item) {
		t.Errorf("wrong current session: %s", got)
	}
	if got := e.must("", "sessions", "--session", "last"); !strings.Contains(got, "thread-a") || strings.Contains(got, "thread-b") {
		t.Errorf("sessions last: %s", got)
	}
}

func TestCloseRollsBackNoteOnFailure(t *testing.T) {
	e := newEnv(t)
	a := firstID(e.must("", "add", "--kind", "todo", "--tag", "work", "First open task"))
	b := firstID(e.must("", "add", "--kind", "todo", "--tag", "work", "Second open task"))
	db, err := sql.Open("sqlite", filepath.Join(e.home, "test", "journal.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if _, err := db.Exec(`CREATE TRIGGER abort_close BEFORE UPDATE OF status ON entries WHEN OLD.title = 'Second open task' BEGIN SELECT RAISE(ABORT, 'simulated failure'); END`); err != nil {
		t.Fatal(err)
	}
	if _, errOut, err := e.run("", "close", a, b, "--note", "Release verified"); err == nil || !strings.Contains(errOut, "simulated failure") {
		t.Fatalf("expected failure: %v %s", err, errOut)
	}
	if got := e.must("", "list", "--kind", "log"); got != "" {
		t.Errorf("orphan resolution: %s", got)
	}
	if got := e.must("", "list", "--status", "open"); !strings.Contains(got, a) || !strings.Contains(got, b) {
		t.Errorf("partial close: %s", got)
	}
}

func TestRetryCloseKeepsResolution(t *testing.T) {
	e := newEnv(t)
	id := firstID(e.must("", "add", "--kind", "todo", "--tag", "work", "Finish migration"))
	e.must("", "close", id, "--note", "Migration verified")
	original := e.must("", "show", id)
	e.must("", "close", id, "--note", "Migration verified")
	e.must("", "close", id)
	if got := e.must("", "show", id); got != original {
		t.Errorf("retry lost resolution\n%s\n%s", original, got)
	}
	if got := e.must("", "list", "--kind", "log"); strings.Count(got, "Closed:") != 1 {
		t.Errorf("duplicate resolution: %s", got)
	}
}

func TestConcurrentAddKey(t *testing.T) {
	e := newEnv(t)
	const n = 12
	ids := make(chan string, n)
	var wg sync.WaitGroup
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			out, stderr, err := e.run("", "add", "--key", "deploy-42", "--tag", "release", "--session", fmt.Sprint(i), "Canary passed")
			if err != nil {
				t.Errorf("keyed add: %v %.100s", err, stderr)
				return
			}
			ids <- strings.TrimSpace(out)
		}()
	}
	wg.Wait()
	close(ids)
	if t.Failed() {
		return
	}
	first := <-ids
	for id := range ids {
		if id != first {
			t.Fatalf("duplicate IDs: %s %s", first, id)
		}
	}
	if _, _, err := e.run("", "add", "--key", "deploy-42", "--tag", "release", "Different event"); err == nil {
		t.Error("accepted different event for same key")
	}
	if got := e.must("", "list"); strings.Count(got, "\n") != 1 || !strings.HasPrefix(got, first) {
		t.Fatalf("expected one entry: %s", got)
	}
	e.must("", "rm", first)
	if id := firstID(e.must("", "add", "--key", "deploy-42", "--tag", "release", "Canary passed")); id == first {
		t.Fatal("returned deleted ID")
	}
}

func TestSupersessionCycle(t *testing.T) {
	e := newEnv(t)
	a := firstID(e.must("", "add", "--tag", "api", "Original"))
	b := firstID(e.must("", "add", "--tag", "api", "--supersedes", a, "Replacement"))
	c := firstID(e.must("", "add", "--tag", "api", "--supersedes", b, "Latest"))
	if _, _, err := e.run("", "link", a, c, "--supersedes"); err == nil {
		t.Error("cycle hid all three entries")
	}
	if got := e.must("", "show", c); strings.Contains(got, "superseded_by:") {
		t.Errorf("lost current decision: %s", got)
	}
}

func TestAtomicMultiRemove(t *testing.T) {
	e := newEnv(t)
	a := firstID(e.must("", "add", "--tag", "work", "First item"))
	b := firstID(e.must("", "add", "--tag", "work", "Second item"))
	db, err := sql.Open("sqlite", filepath.Join(e.home, "test", "journal.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if _, err := db.Exec(`CREATE TRIGGER abort_delete BEFORE DELETE ON entries WHEN OLD.title = 'Second item' BEGIN SELECT RAISE(ABORT, 'simulated failure'); END`); err != nil {
		t.Fatal(err)
	}
	if _, stderr, err := e.run("", "rm", a, b); err == nil || !strings.Contains(stderr, "simulated failure") {
		t.Fatalf("expected failure: %v %s", err, stderr)
	}
	e.must("", "show", a, b)
}

func TestResolutionHistorySurvivesLinkEdits(t *testing.T) {
	e := newEnv(t)
	issue := firstID(e.must("", "add", "--kind", "todo", "--tag", "cache", "Fix runaway eviction"))
	e.must("", "close", issue, "--note", "Fixed the eviction threshold")
	fix := firstID(e.must("", "list", "--kind", "log"))
	for _, args := range [][]string{{"link", fix, issue}, {"link", "--supersedes", fix, issue}, {"link", "--rm", issue, fix}} {
		if _, _, err := e.run("", args...); err == nil {
			t.Errorf("lost the closure link through %v", args)
		}
	}
	e.must("", "reopen", issue)
	if out := e.must("", "search", "--current", "threshold"); out != "" {
		t.Errorf("historical fix still current: %s", out)
	}
	if out := e.must("", "show", "--thread", issue); !strings.Contains(out, fix) {
		t.Errorf("missing closure history: %s", out)
	}
}

func TestRestoreRejectsUnusableSQLite(t *testing.T) {
	for _, tc := range []struct{ name, damage string }{
		{"missing data table", "DROP TABLE tags"},
		{"orphan tag", "INSERT INTO tags VALUES ('missing','work')"},
		{"missing search state", "DELETE FROM meta WHERE k='links_gen'"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e := newEnv(t)
			e.must("", "add", "--tag", "work", "Before snapshot")
			backup := strings.TrimSpace(e.must("", "backup"))
			db, err := sql.Open("sqlite", backup)
			if err != nil {
				t.Fatal(err)
			}
			if _, err = db.Exec(tc.damage); err != nil {
				t.Fatal(err)
			}
			if err = db.Close(); err != nil {
				t.Fatal(err)
			}
			id := firstID(e.must("", "add", "--tag", "work", "Latest valid entry"))
			if _, _, err := e.run("", "restore", "--yes", backup); err == nil {
				t.Error("accepted an unusable journal")
			}
			e.must("", "show", id)
		})
	}
}

func TestConcurrentJournalSnapshots(t *testing.T) {
	e := newEnv(t)
	id := firstID(e.must("", "add", "--key", "event", "--tag", "work", "Saved event"))
	const n = 16
	files := make(chan string, n)
	var group sync.WaitGroup
	for range n {
		group.Add(1)
		go func() {
			defer group.Done()
			out, stderr, err := e.run("", "backup")
			if err != nil {
				t.Errorf("backup: %v %.150s", err, stderr)
				return
			}
			files <- strings.TrimSpace(out)
		}()
	}
	group.Wait()
	close(files)
	seen := map[string]bool{}
	var sample string
	for file := range files {
		if seen[file] {
			t.Errorf("two callers shared a snapshot %s", file)
		}
		seen[file] = true
		if _, err := validateBackupDB(file); err != nil {
			t.Errorf("unusable backup: %v", err)
		}
		sample = file
	}
	if len(seen) != n {
		t.Fatalf("got %d distinct snapshots, want %d", len(seen), n)
	}
	e.must("", "add", "--tag", "work", "After snapshot")
	e.must("", "restore", "--yes", sample)
	if replay := firstID(e.must("", "add", "--key", "event", "--tag", "work", "Saved event")); replay != id {
		t.Errorf("restored receipt duplicated %s as %s", id, replay)
	}
}
