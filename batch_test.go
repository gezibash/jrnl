package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBatchJournalWorkflow(t *testing.T) {
	e := newEnv(t)
	input := `[
		{"key":"queue-1","kind":"bug","open":true,"title":"Replayed jobs","body":"Worker restarted.\nQueue retained old jobs.","tags":["queue"],"files":["src/jobs.go"],"at":"yesterday"},
		{"key":"queue-2","kind":"decision","body":"Deduplicate by delivery ID","tags":["queue"],"links":["@queue-1"]},
		{"key":"queue-3","kind":"decision","body":"Check IDs before enqueue","tags":["queue"],"supersedes":["@queue-2"]}
	]`
	type result struct {
		ID       string
		Created  *bool
		Warnings []string
	}
	var ids []string
	for _, created := range []bool{true, false} {
		var response struct {
			Project string
			Results []result
		}
		raw := e.must(input, "add", "--json", "--batch", "--session", "investigation")
		if err := json.Unmarshal([]byte(raw), &response); err != nil || response.Project != "test" || len(response.Results) != 3 {
			t.Fatalf("batch response %v: %s", err, raw)
		}
		for i, r := range response.Results {
			if r.ID == "" || r.Created == nil || *r.Created != created || r.Warnings == nil {
				t.Fatalf("incomplete record %d: %s", i+1, raw)
			}
			if created {
				ids = append(ids, r.ID)
			} else if r.ID != ids[i] {
				t.Fatalf("replayed record %d got a new ID", i+1)
			}
		}
	}
	if out := e.must("", "list", "--session", "investigation"); strings.Count(out, "\n") != 3 {
		t.Errorf("duplicates or missing session: %s", out)
	}
	if out := e.must("", "list", "--file", "jobs.go", "--on", "yesterday", "--status", "open"); !strings.HasPrefix(out, ids[0]) {
		t.Errorf("lost structured fields: %s", out)
	}
	if out := e.must("", "show", "--thread", ids[1]); !strings.Contains(out, ids[0]) || !strings.Contains(out, ids[2]) || !strings.Contains(out, "Queue retained old jobs.") {
		t.Errorf("broken thread: %s", out)
	}
	if out := e.must("", "add", "--tag", "queue", "--kind", "decision", "--key", "queue-2", "--link", ids[0], "Deduplicate by delivery ID"); strings.TrimSpace(out) != ids[1] {
		t.Errorf("single retry of batch member: %s", out)
	}
}

func TestBatchFailureIsAtomic(t *testing.T) {
	e := newEnv(t)
	existing := firstID(e.must("", "add", "--tag", "cache", "--key", "existing", "Initial version"))
	const first = `[{"key":"new","body":"A fresh note","tags":["deploy"]},`
	for _, bad := range []string{
		`{"key":"existing","body":"Changed","tags":["cache"]}`,
		`{"body":"Dangling reference","tags":["cache"],"links":["missing"]}`,
		`{"body":"Unknown key","tags":["cache"],"links":["@unseen"]}`,
		`{"body":"Different spelling","tags":["deployments"]}`,
		`{"body":"Missing tag"}`,
		`{"body":"Too long","tags":["cache"],"title":"` + strings.Repeat("x", 161) + `"}`,
	} {
		out, stderr, err := e.run(first+bad+"]", "add", "--json", "--batch")
		var failure map[string]string
		if err == nil || out != "" || json.Unmarshal([]byte(stderr), &failure) != nil || !strings.Contains(failure["error"], "entry 2") {
			t.Errorf("missing batch error: %q %q %v", out, stderr, err)
		}
		if got := e.must("", "list"); strings.Count(got, "\n") != 1 || !strings.HasPrefix(got, existing) {
			t.Fatalf("partial write after %s: %s", bad, got)
		}
	}
	e.must("", "add", "--key", "new", "--tag", "cache", "Key was released by rollback")
}

func TestBadWriteInputDoesNotStartJournal(t *testing.T) {
	e := newEnv(t)
	for _, test := range []struct {
		body string
		args []string
	}{
		{"text", []string{"--key", "", "--tag", "test"}},
		{"text", []string{"--file", " ", "--tag", "test"}},
		{"text", []string{"--title", "accidental\nsecond line", "--tag", "test"}},
		{`[]`, []string{"--batch"}},
		{`{"body":"not a list"}`, []string{"--batch"}},
		{`[{"body":"A","tags":["test"],"typo":1}]`, []string{"--batch"}},
		{`[{"body":"A","tags":["test"]}] []`, []string{"--batch"}},
		{`[{"body":"A","tags":["test"]}]`, []string{"--batch", "--tag", "test"}},
		{`[{"body":"A","tags":["test"]}]`, []string{"--batch", "extra"}},
		{`[{"body":"A","tags":["test"],"key":" "}]`, []string{"--batch"}},
	} {
		if out, _, err := e.run(test.body, append([]string{"add"}, test.args...)...); err == nil || out != "" {
			t.Errorf("accepted malformed write %v: %q", test.args, out)
		}
	}
	if _, err := os.Stat(filepath.Join(e.home, "test", "journal.db")); !os.IsNotExist(err) {
		t.Errorf("created empty journal on validation failure: %v", err)
	}
}

func TestBatchOrderWithinSession(t *testing.T) {
	e := newEnv(t)
	input := `[{"body":"First observation","tags":["work"]},{"body":"Investigation","tags":["work"]},{"body":"Verified result","tags":["work"]}]`
	for range 4 {
		ids := strings.Fields(e.must(input, "add", "--batch"))
		if len(ids) != 3 {
			t.Fatalf("missing IDs: %v", ids)
		}
		if out := e.must("", "list", "--limit", "3"); !strings.HasPrefix(out, ids[2]) || strings.Index(out, ids[1]) > strings.Index(out, ids[0]) {
			t.Fatalf("entries reordered for %v: %s", ids, out)
		}
	}
}
