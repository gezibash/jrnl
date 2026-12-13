package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestContextFreshProject(t *testing.T) {
	e := newEnv(t)
	var response struct {
		Project string
		Items   []json.RawMessage
	}
	if err := json.Unmarshal([]byte(e.must("", "context", "--json")), &response); err != nil || response.Project != "test" || response.Items == nil || len(response.Items) > 0 {
		t.Fatalf("initial context: %v %+v", err, response)
	}
	if _, err := os.Stat(filepath.Join(e.home, "test", "journal.db")); !os.IsNotExist(err) {
		t.Fatalf("context created journal: %v", err)
	}
}

func TestContextResumesWork(t *testing.T) {
	e := newEnv(t)
	open := firstID(e.must("", "add", "--at", "last month", "--kind", "todo", "--tag", "sync", "Fix offline queue"))
	old := firstID(e.must("", "add", "--at", "last week", "--kind", "decision", "--tag", "sync", "Keep polling"))
	current := firstID(e.must("", "add", "--at", "yesterday", "--kind", "decision", "--tag", "sync", "--supersedes", old, "Use a file watcher\n\nPolling drained the battery"))
	last := firstID(e.must("", "add", "--session", "previous", "--tag", "sync", "Mobile rollout paused"))
	for i := range 12 {
		e.must("", "add", "--tag", "sync", fmt.Sprintf("Progress report %d", i))
	}
	out := e.must("", "context", "--limit", "5", "--tag", "sync")
	for _, want := range []string{open, current, last, "Polling drained the battery", "Progress report 11"} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q: %s", want, out)
		}
	}
	if strings.Contains(out, "Keep polling") || strings.Count(out, current) != 1 {
		t.Errorf("obsolete or repeated decision: %s", out)
	}
	if got := e.must("", "context", "--session", "last"); !strings.Contains(got, last) || strings.Contains(got, current) {
		t.Errorf("session leak: %s", got)
	}
	if got := e.must("", "context", "--status", "open"); !strings.Contains(got, open) || strings.Contains(got, current) {
		t.Errorf("status leak: %s", got)
	}
}

func TestContextFollowsChangesAndFixes(t *testing.T) {
	e := newEnv(t)
	old := firstID(e.must("", "add", "--kind", "decision", "--tag", "storage", "Use DynamoDB tables"))
	mid := firstID(e.must("", "add", "--kind", "decision", "--tag", "storage", "--supersedes", old, "Try another provider"))
	current := firstID(e.must("", "add", "--kind", "decision", "--tag", "storage", "--supersedes", mid, "Use SQLite on disk"))
	issue := firstID(e.must("", "add", "--kind", "bug", "--open", "--tag", "sync", "--file", "src/write.go", "Intermittent EBUSY"))
	e.must("", "close", issue, "--note", "Serialize saves. Verified with two processes.")
	out := e.must("", "context", "DynamoDB")
	if !strings.Contains(out, current) || strings.Contains(out, "Use DynamoDB") || strings.Contains(out, "another provider") {
		t.Fatalf("stale context: %s", out)
	}
	out = e.must("", "context", "EBUSY", "--file", "write.go")
	if !strings.Contains(out, "Serialize saves") || !strings.Contains(out, issue) {
		t.Errorf("missing resolution or source: %s", out)
	}
	if out = e.must("", "context", "unfoundxyz"); strings.Contains(out, "SQLite") || strings.Contains(out, "EBUSY") {
		t.Errorf("unrelated context: %s", out)
	}
	if out = e.must("", "search", "DynamoDB"); !strings.Contains(out, "superseded") || !strings.Contains(out, mid) {
		t.Errorf("search hides supersession: %s", out)
	}
	if out = e.must("", "search", "--current", "DynamoDB"); out != "" {
		t.Errorf("superseded search match: %s", out)
	}
	if out = e.must("", "show", "--thread", old); !strings.Contains(out, current) || !strings.Contains(out, mid) || strings.Contains(out, issue) {
		t.Errorf("thread: %s", out)
	}
}

func TestBoundedContext(t *testing.T) {
	e := newEnv(t)
	body := "Invalid cache key\n\n" + strings.Repeat("å🪐 <id> ", 130)
	id := firstID(e.must(body, "add", "--tag", "test", "--kind", "todo"))
	e.must("", "add", "--tag", "test", "--kind", "decision", "Switch cache")
	for _, n := range []int{320, 600, 1300} {
		for _, asJSON := range []bool{false, true} {
			args := []string{"context", "--budget", fmt.Sprint(n)}
			if asJSON {
				args = append(args, "--json")
			}
			out := e.must("", args...)
			if !utf8.ValidString(out) || utf8.RuneCountInString(out) > n || !strings.Contains(out, id) {
				t.Errorf("budget %d not respected: %.360s", n, out)
			}
			if asJSON && !json.Valid([]byte(out)) {
				t.Errorf("invalid JSON: %.360s", out)
			}
		}
	}
}

func TestContextAvoidsObsoleteResolutionsAndRepeatedTitles(t *testing.T) {
	e := newEnv(t)
	title := "Investigate the regression in background indexing for projects with thousands of very long file paths"
	id := firstID(e.must("", "add", "--kind", "todo", "--tag", "index", title+"\n\nWatch RSS under load"))
	e.must("", "close", id, "--note", "Fixed by old patch")
	e.must("", "reopen", id)
	out := e.must("", "context")
	if strings.Contains(out, "Fixed by old patch") || strings.Count(out, "Investigate the regression") != 1 || !strings.Contains(out, "Watch RSS") {
		t.Errorf("misleading handoff: %s", out)
	}
	e.must("", "close", id, "--note", "Fixed by new patch")
	out = e.must("", "context")
	if !strings.Contains(out, "Fixed by new patch") || strings.Contains(out, "Fixed by old patch") || strings.Count(out, "Fixed by new patch") != 1 || !strings.Contains(out, id) {
		t.Errorf("resolution context: %s", out)
	}
	if out := e.must("", "show", "--thread", id); !strings.Contains(out, "Fixed by old patch") || !strings.Contains(out, "Fixed by new patch") {
		t.Errorf("lost resolution history: %s", out)
	}
}

func TestContextUsesMatchingPassage(t *testing.T) {
	e := newEnv(t)
	id := firstID(e.must("", "add", "--tag", "cache", "Request cache details\n\n"+strings.Repeat("Cache metrics were collected. ", 26)+"Use fencing tokens when ownership changes."))
	out := e.must("", "context", "fencing")
	if !strings.Contains(out, id) || !strings.Contains(out, "fencing") || !strings.Contains(out, "ownership") {
		t.Errorf("lost matching passage: %s", out)
	}
}

func TestContextHonorsExclusionsAndReplacementFixes(t *testing.T) {
	e := newEnv(t)
	original := firstID(e.must("", "add", "--tag", "cache", "Prewarm memcached"))
	replacement := firstID(e.must("", "add", "--tag", "cache", "--supersedes", original, "Invalidate on writes"))
	if got := e.must("", "context", "--exclude", replacement[:18], "memcached"); strings.Contains(got, replacement) {
		t.Errorf("excluded successor returned: %s", got)
	}
	issue := firstID(e.must("", "add", "--kind", "todo", "--tag", "cache", "Fix EDEADLK"))
	e.must("", "close", issue, "--note", "Sleep after every retry")
	resolution := firstID(e.must("", "list", "--kind", "log"))
	if got := e.must("", "context", "--exclude", resolution, "EDEADLK"); strings.Contains(got, resolution) || strings.Contains(got, "Sleep after") {
		t.Errorf("excluded fix returned: %s", got)
	}
	final := firstID(e.must("", "add", "--tag", "cache", "--supersedes", resolution, "Respect lock order"))
	if got := e.must("", "context", "--kind", "todo", "EDEADLK"); strings.Contains(got, "Sleep after") || !strings.Contains(got, final) || !strings.Contains(got, issue) {
		t.Errorf("obsolete resolution returned: %s", got)
	}
}

func TestContextSharesTheBudget(t *testing.T) {
	e := newEnv(t)
	todo := firstID(e.must("", "add", "--kind", "todo", "--tag", "cache", "Investigate queue\n\n"+strings.Repeat("<&> ", 120)))
	fix := firstID(e.must("", "add", "--kind", "decision", "--tag", "cache", "Order by priority\n\n"+strings.Repeat("high first ", 60)))
	for _, args := range [][]string{{"context", "--budget", "470"}, {"context", "--budget", "650", "--json"}} {
		out := e.must("", args...)
		if !strings.Contains(out, todo) || !strings.Contains(out, fix) {
			t.Errorf("a long first record buried the other source: %s", out)
		}
	}
}

func TestContextAvoidsKeywordChaff(t *testing.T) {
	e := newEnv(t)
	e.must("", "add", "--tag", "cache", "Cache pass rate in staging")
	e.must("", "add", "--tag", "ui", "Animate tab transitions")
	target := firstID(e.must("", "add", "--tag", "cache", "Cache mutex leaked after timeout"))
	if out := e.must("", "context", "cache mutex"); !strings.Contains(out, target) || strings.Contains(out, "pass rate") {
		t.Errorf("partial words drowned the actual match: %s", out)
	}
	if out := e.must("", "context", "cache oversubscription"); strings.Contains(out, target) || strings.Contains(out, "pass rate") {
		t.Errorf("unsupported answer on a missing topic: %s", out)
	}
}

func TestCompactContextKeepsUsefulEvidence(t *testing.T) {
	e := newEnv(t)
	for i := 0; i < 8; i++ {
		e.must("", "add", "--kind", "todo", "--tag", "cache", fmt.Sprintf("Eviction issue %d\n\nWatch the worker count at peak traffic. %s", i, strings.Repeat("Load test. ", 25)))
	}
	got := e.must("", "context", "--budget", "575")
	if !strings.Contains(got, "Watch the worker count at peak traffic.") || utf8.RuneCountInString(got) > 575 {
		t.Errorf("need the evidence behind the headings: %s", got)
	}
}

func TestContextLiteralError(t *testing.T) {
	e := newEnv(t)
	issue := firstID(e.must("", "add", "--kind", "todo", "--tag", "api", "Investigate ERR-003 @proxy"))
	e.must("", "add", "--tag", "api", "Check ERR_003 proxy")
	e.must("", "close", issue, "--note", "Corrected proxy URL")
	got := e.must("", "context", "--literal", "ERR-003 @proxy")
	if !strings.Contains(got, "Corrected proxy URL") || strings.Contains(got, "ERR_003") {
		t.Errorf("literal current fix: %s", got)
	}
}
