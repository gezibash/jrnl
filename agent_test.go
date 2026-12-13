package main

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestJSONJournalWorkflow(t *testing.T) {
	e := newEnv(t)
	add := []string{"add", "--json", "--kind", "todo", "--key", "case-a", "--tag", "auth", "--file", "src/login.go"}
	var ack struct {
		ID, Project string
		Created     bool
	}
	body := "Fix login failure\n\nReproduced on two tabs. Check quotes \" and 🛠."
	if err := json.Unmarshal([]byte(e.must(body, add...)), &ack); err != nil || ack.Project != "test" || !ack.Created || ack.ID == "" {
		t.Fatalf("add: %+v %v", ack, err)
	}
	id := ack.ID
	var replay struct {
		ID      string
		Created *bool
	}
	if err := json.Unmarshal([]byte(e.must(body, add...)), &replay); err != nil || replay.Created == nil || *replay.Created || replay.ID != id {
		t.Fatalf("retry: %+v %v", replay, err)
	}
	var result struct {
		Hits []struct {
			Entry struct {
				ID, Body, Status string
				Files            []string
			}
			Via       []string
			MatchFile string `json:"match_file"`
		}
	}
	if err := json.Unmarshal([]byte(e.must("", "search", "login.go", "--json")), &result); err != nil || len(result.Hits) != 1 {
		t.Fatalf("search: %+v %v", result, err)
	}
	h := result.Hits[0]
	if h.Entry.ID != id || h.Entry.Body != body || h.MatchFile != "src/login.go" || h.Entry.Status != "open" || len(h.Via) != 1 || h.Via[0] != "keyword" {
		t.Errorf("hit: %+v", h)
	}
	var receipt struct {
		Note string `json:"note_id"`
	}
	if err := json.Unmarshal([]byte(e.must("", "close", "--json", id, "--note", "Fixed race")), &receipt); err != nil || receipt.Note == "" {
		t.Fatalf("note receipt: %+v %v", receipt, err)
	}
	var show struct {
		Entries []struct {
			ID       string
			ClosedBy string `json:"closed_by"`
			Closes   []string
		}
	}
	if err := json.Unmarshal([]byte(e.must("", "show", id, receipt.Note, "--json")), &show); err != nil || len(show.Entries) != 2 || show.Entries[0].ClosedBy != receipt.Note || len(show.Entries[1].Closes) != 1 || show.Entries[1].Closes[0] != id {
		t.Errorf("show: %+v %v", show, err)
	}
	for _, tc := range []struct {
		key  string
		args []string
	}{
		{"entries", []string{"list", "--status", "open"}},
		{"hits", []string{"search", "unrelated"}},
		{"sessions", []string{"sessions", "--tag", "missing"}},
	} {
		var out map[string]json.RawMessage
		if err := json.Unmarshal([]byte(e.must("", append(tc.args, "--json")...)), &out); err != nil || string(out[tc.key]) != "[]" {
			t.Errorf("empty %s: %v %v", tc.key, out, err)
		}
	}
	for _, args := range [][]string{{"stats"}, {"reopen", id}, {"link", id, receipt.Note}, {"link", "--rm", id, receipt.Note}, {"rm", id}} {
		var out map[string]any
		if err := json.Unmarshal([]byte(e.must("", append(args, "--json")...)), &out); err != nil || out["project"] != "test" {
			t.Errorf("%v: %v %v", args, out, err)
		}
	}
}

func TestMachineErrorsDoNotMixWithResults(t *testing.T) {
	e := newEnv(t)
	id := firstID(e.must("", "add", "--tag", "test", "Keep private note out of a partial response"))
	for _, args := range [][]string{{"show", "--json", id, "missing"}, {"add", "--json", "No tag"}, {"search", "--json", "--unknown", "word"}, {"sessions", "--json", "--limit", "-3"}, {"insights", "--json", "--min-sim", "NaN"}, {"insights", "--json", "stray-arg"}, {"search", "--bad-flag", "--json"}} {
		out, stderr, err := e.run("", args...)
		var result map[string]string
		if err == nil || out != "" || json.Unmarshal([]byte(stderr), &result) != nil || result["error"] == "" {
			t.Errorf("%v stdout=%q stderr=%.150q err=%v", args, out, stderr, err)
		}
	}
}

func TestCommandHelpAndLiteralArguments(t *testing.T) {
	e := newEnv(t)
	for _, args := range [][]string{{"help", "search"}, {"search", "--help"}} {
		got := e.must("", args...)
		if !strings.Contains(got, "--fast") || strings.Contains(got, "jrnl restore") {
			t.Errorf("not focused search help: %.160s", got)
		}
	}
	// The test environment appends --project, so pass it explicitly before --.
	e.dir = t.TempDir()
	id := firstID(e.must("", "add", "--project", "test", "--tag", "trace", "--", "--verbose", "--debug", "--help"))
	if got := e.must("", "show", id, "--project", "test"); !strings.Contains(got, "--verbose --debug --help") {
		t.Error(got)
	}
}

func TestAgentDiscoveryAndScopedStats(t *testing.T) {
	e := newEnv(t)
	e.must("", "add", "--tag", "one", "--tag", "two", "First")
	e.must("", "add", "--tag", "two", "Second")
	var result struct {
		Total int
		By    map[string][]Count
	}
	if err := json.Unmarshal([]byte(e.must("", "stats", "--json", "--limit", "1")), &result); err != nil || result.Total != 2 || len(result.By["tag"]) != 1 || result.By["tag"][0].Key != "two" {
		t.Fatalf("top tags: %v %v", result, err)
	}
	if err := json.Unmarshal([]byte(e.must("", "stats", "--json", "--tag", "none")), &result); err != nil || result.Total != 0 || result.By["tag"] == nil || len(result.By["tag"]) != 0 {
		t.Errorf("empty tag filter: %v %v", result, err)
	}
	if out := e.must("", "help", "agent"); len(out) > 2400 {
		t.Fatalf("agent help too long for a quick reference: %d bytes", len(out))
	}
}
