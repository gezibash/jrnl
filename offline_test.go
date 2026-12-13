package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

// The offline binary has never seen this home. Even explicit update and
// reindex commands must leave both HTTP endpoints untouched.
func TestOfflineBinary(t *testing.T) {
	needLocalModel(t)
	home := t.TempDir()
	exe := filepath.Join(home, "jrnl")
	build := exec.Command("sh", "build-offline.sh", exe)
	build.Env = append(os.Environ(), "JRNL_MODEL_DIR="+localDir())
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("offline build: %s: %v", out, err)
	}
	var calls atomic.Int32
	hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		http.Error(w, "unexpected network", http.StatusBadGateway)
	}))
	defer hub.Close()
	quitServerAt(t, home)
	run := func(args ...string) string {
		t.Helper()
		cmd := exec.Command(exe, args...)
		cmd.Env = append(os.Environ(), "JRNL_HOME="+home, "JRNL_MODEL_DIR="+filepath.Join(home, "missing"), "JRNL_UPDATE_URL="+hub.URL, "JRNL_MODELS_URL="+hub.URL)
		out, err := cmd.CombinedOutput()
		if args[0] == "update" {
			if err == nil || !strings.Contains(string(out), "offline") {
				t.Errorf("%v: expected offline error, got %s", args, out)
			}
		} else if err != nil {
			t.Fatalf("%v: %v: %s", args, err, out)
		}
		return string(out)
	}
	run("update", "--check")
	run("update", "--check-bg")
	id := firstID(run("add", "--tag", "auth", "Users could not sign in after the token refresh."))
	if out := run("reindex"); !strings.Contains(out, "embedded 0 ") {
		t.Errorf("first write should embed without setup: %s", out)
	}
	if out := run("search", "--fast", "why do logins fail after refreshing credentials"); !strings.Contains(out, id) {
		t.Errorf("offline semantic lookup missed %s: %s", id, out)
	}
	// Check the same question before and after an incremental write.
	// Excluding the new answer must leave the original question unanswered.
	q := "How many macOS runners are reserved for release branches?"
	linux := firstID(run("add", "--tag", "ci", "We reserve six Linux runners for release branches."))
	if out := run("search", "--fast", q); out != "" {
		t.Errorf("wrong platform returned for a missing count: %s", out)
	}
	mac := firstID(run("add", "--tag", "ci", "We reserve two macOS runners for release branches."))
	if out := run("context", q); !strings.Contains(out, mac) || strings.Contains(out, linux) {
		t.Errorf("context should only include the requested count: %s", out)
	}
	var lookup queryResult
	const hint = "release runners"
	matches := run("search", "--fast", "--json", "--question", q, hint)
	if err := json.Unmarshal([]byte(matches), &lookup); err != nil || lookup.Assessment == nil || lookup.Assessment.Status != "supported" || len(lookup.Hits) != 1 || lookup.Hits[0].Entry.ID != mac || lookup.Hits[0].QuestionSim == nil || !strings.Contains(lookup.Hits[0].Passage, "two macOS") {
		t.Errorf("offline question reranking: %s", matches)
	}
	if out := run("context", "--json", "--question", q, "--exclude", mac, hint); !strings.Contains(out, "insufficient") || strings.Contains(out, linux) {
		t.Errorf("offline context returned unrelated evidence: %s", out)
	}
	var empty brief
	out := run("context", "--json", "--exclude", mac, q)
	if err := json.Unmarshal([]byte(out), &empty); err != nil || empty.Items == nil || len(empty.Items) != 0 {
		t.Errorf("context should stay empty after excluding the answer: %s", out)
	}
	// The unrelated clock shares "start" with the original question.
	// No agent keywords are needed to distinguish the two subjects.
	run("add", "--tag", "backup", "Nightly backups take 90 minutes. Reports start at 08:30 UTC.")
	if out := run("search", "--fast", "--tag", "backup", "--question", "What time do nightly backups start?"); out != "" {
		t.Errorf("report time passed as backup start: %s", out)
	}
	run("add", "--tag", "schedule", "Backup job starts at 02:30 UTC.")
	if out := run("search", "--fast", "--tag", "schedule", "--question", "How many backup jobs do we run?", "backup"); out != "" {
		t.Errorf("clock time passed as a count: %s", out)
	}
	if out := run("doctor"); !strings.Contains(out, "offline build") {
		t.Errorf("doctor did not report the offline build: %s", out)
	}
	if calls.Load() != 0 {
		t.Errorf("made %d external requests", calls.Load())
	}
}
