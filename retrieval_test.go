package main

import (
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
)

func TestLiteralSearch(t *testing.T) {
	e := newEnv(t)
	id := firstID(e.must("", "add", "--tag", "db", "--at", "yesterday", "Driver broke\n\n"+strings.Repeat("Other diagnostic. ", 45)+"失败 ERR_X% :: [code=42] after retry."))
	e.must("", "add", "--tag", "db", "Driver logs ERRAX5 :: [code=42] after retry")
	e.must("", "add", "--tag", "db", "Driver logs err_x% :: [code=42] after retry")
	newer := firstID(e.must("", "add", "--tag", "prod", "Driver logs ERR_X% :: [code=42] after retry"))
	q := "ERR_X% :: [code=42]"
	got := e.must("", "search", "--literal", q, "--tag", "db")
	if !strings.HasPrefix(got, id) || !strings.Contains(got, q) || strings.Count(got, "(literal)") != 1 {
		t.Fatalf("literal: %s", got)
	}
	if got := e.must("", "search", q, "--literal", "--limit", "1"); !strings.HasPrefix(got, newer) {
		t.Errorf("default order: %s", got)
	}
	if got := e.must("", "search", q, "--literal", "--oldest", "--limit", "1"); !strings.HasPrefix(got, id) {
		t.Errorf("oldest: %s", got)
	}
	if got := e.must("", "search", "--literal", "[code=42]", "--exclude", id[:15], "--tag", "db"); strings.Contains(got, id) || strings.Count(got, "(literal)") != 2 {
		t.Errorf("exclude: %s", got)
	}
}

func TestSearchKeywordAndBranch(t *testing.T) {
	e := newEnv(t)
	id := firstID(e.must("", "add", "--tag", "cache", "Changed retry policy for internal requests"))
	var entries struct{ Entries []struct{ Branch string } }
	if err := json.Unmarshal([]byte(e.must("", "list", "--json")), &entries); err != nil || len(entries.Entries) != 1 {
		t.Fatal(err)
	}
	// No model should be needed for an identifier written as prose.
	if got := e.must("", "search", "--keyword", "RetryPolicy", "--branch", entries.Entries[0].Branch); !strings.HasPrefix(got, id) {
		t.Errorf("identifier: %s", got)
	}
	if got := e.must("", "search", "--keyword", "retry", "--branch", "other-branch"); got != "" {
		t.Errorf("branch leaked: %s", got)
	}
	if got := e.must("", "search", "--keyword", "retry", "--exclude", id); got != "" {
		t.Errorf("exclude leaked: %s", got)
	}
}

func TestSearchDateAndScore(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for i, d := range []struct {
		title string
		sim   float64
	}{
		{"Cache invalidation handled", .8}, {"Cache quotas", .25}, {"Unrelated migration", .22},
	} {
		id := fmt.Sprint(i)
		if err := s.Insert(Entry{ID: id, TS: fmt.Sprintf("2026-11-0%dT00:00:00Z", i+1), Title: d.title}); err != nil {
			t.Fatal(err)
		}
		if err := s.SetVec(id, []float32{float32(d.sim), float32(math.Sqrt(1 - d.sim*d.sim))}, "test"); err != nil {
			t.Fatal(err)
		}
	}
	idx, err := buildMemIndex(s, "test")
	if err != nil {
		t.Fatal(err)
	}
	embed := func(string) ([]float32, error) { return []float32{1, 0}, nil }
	for _, tc := range []struct {
		min  float64
		want int
	}{{-1, 2}, {0, 3}} {
		hits, _, err := rankHits(s, idx, query{Q: "cache", Limit: 3, MinScore: tc.min}, embed)
		if err != nil || len(hits) != tc.want {
			t.Errorf("weak vector-only match at minimum %v: got %v want %d, %v", tc.min, len(hits), tc.want, err)
		}
	}
	for _, fast := range []bool{false, true} {
		req := query{Q: "cache invalidation", Limit: 1, Order: "newest", Fast: fast, MinScore: -1}
		hits, _, err := rankHits(s, idx, req, embed)
		if err != nil {
			t.Fatal(err)
		}
		got := finishHits(req, hits)
		if len(got) != 1 || got[0].Entry.ID != "0" {
			t.Errorf("newest fast=%v returned irrelevant entry: %v", fast, got)
		}
		req.Order = ""
		// "cache" appears in two of three entries, so the rare complete
		// keyword exception in --fast cannot override this semantic cutoff.
		req.Q = "cache"
		req.MinScore = .95
		hits, _, err = rankHits(s, idx, req, embed)
		if err != nil || len(hits) != 0 {
			t.Errorf("explicit minimum ignored fast=%v: %v, %v", fast, hits, err)
		}
	}
}

func TestSearchFileBeatsKeywordFlood(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for i := range 45 {
		if err := s.Insert(Entry{ID: fmt.Sprint(i), Title: "login.go", Body: "Review login.go changes"}); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.Insert(Entry{ID: "target", Title: "Session writer race", Body: strings.Repeat("Long description of issue. ", 40), Files: []string{"internal/login.go"}}); err != nil {
		t.Fatal(err)
	}
	idx, err := buildMemIndex(s, localID)
	if err != nil {
		t.Fatal(err)
	}
	for _, q := range []string{"login.go", "./internal/login.go"} {
		hits, _, err := rankHits(s, idx, query{Q: q, Limit: 1, Fast: true, MinScore: -1}, func(string) ([]float32, error) { return []float32{1, 0}, nil })
		if err != nil || len(hits) != 1 || hits[0].Entry.ID != "target" || hits[0].MatchFile != "internal/login.go" {
			t.Errorf("lost attached %q: %v %v", q, hits, err)
		}
	}
}

func TestServeFiltersBeforeRanking(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	t.Setenv("JRNL_MODEL_DIR", filepath.Join(t.TempDir(), "empty"))
	t.Setenv("JRNL_MODELS_URL", "http://127.0.0.1:1")
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for i := range 45 {
		if err := s.Insert(Entry{ID: fmt.Sprint(i), Kind: "log", Title: "Cache migration"}); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.Insert(Entry{ID: "target", Kind: "decision", Title: "Switch storage", Body: strings.Repeat("Long description ", 40) + "cache"}); err != nil {
		t.Fatal(err)
	}
	sv := newServer()
	defer sv.stop()
	sv.qcache.put("cache", nil)
	sv.projects["test"] = &served{s: s, version: -1, backfilling: true}
	r := httptest.NewRequest(http.MethodGet, "/search?project=test&q=cache&kind=decision&limit=1", nil)
	w := httptest.NewRecorder()
	sv.ServeHTTP(w, r)
	if w.Code != 200 || !strings.HasPrefix(w.Body.String(), "target") {
		t.Errorf("decision missing: %d %s", w.Code, w.Body.String())
	}
}

func TestKeywordSearchScopesFallbackAndEvidence(t *testing.T) {
	e := newEnv(t)
	e.must("", "add", "--tag", "legacy", "RetryPolicy and webhoo")
	id := firstID(e.must("", "add", "--tag", "current", "--file", "api/server.go", "--file", "worker/webhook.go",
		"Webhook receiver\n\nRetry once after disconnect. "+strings.Repeat("Keep the connection open. ", 20)+"Use the retry policy to deduplicate deliveries."))
	for _, q := range []string{"RetryPolicy", "webhoo"} {
		if got := e.must("", "search", q, "--keyword", "--tag", "current"); !strings.HasPrefix(got, id) {
			t.Errorf("%q was blocked by an out-of-scope exact match: %q", q, got)
		}
	}
	if got := e.must("", "search", "retry policy", "--keyword", "--tag", "current"); !strings.Contains(got, "deduplicate") {
		t.Errorf("excerpt missed the explanation: %q", got)
	}
	if got := e.must("", "search", "webhook go", "--keyword", "--tag", "current"); !strings.Contains(got, "worker/webhook.go") {
		t.Errorf("extension hid the matching path: %q", got)
	}
}

func TestLiteralWhitespaceAndInvalidScore(t *testing.T) {
	e := newEnv(t)
	e.must("", "add", "--tag", "build", "command: go test")
	e.must("", "add", "--tag", "build", "command: gotest")
	if got := e.must("", "search", "--literal", " go "); strings.Contains(got, "gotest") || !strings.Contains(got, "go test") {
		t.Errorf("literal search discarded spaces: %q", got)
	}
	if _, _, err := e.run("", "search", "--min-score=-1", "test"); err == nil {
		t.Error("accepted an explicit negative minimum")
	}
}

func TestFastSearchDistinguishesIncidentalMentions(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for i := range 40 {
		e := Entry{ID: fmt.Sprint(i), Title: "Worker migration"}
		sim := .3
		switch i {
		case 0:
			e.Title = "Retrying failed workers"
			sim = .62
		case 1:
			e.Body = "Other projects rarely need retries"
			sim = .63
		}
		if err := s.Insert(e); err != nil {
			t.Fatal(err)
		}
		if err := s.SetVec(e.ID, []float32{float32(sim), float32(math.Sqrt(1 - sim*sim))}, "test"); err != nil {
			t.Fatal(err)
		}
	}
	idx, err := buildMemIndex(s, "test")
	if err != nil {
		t.Fatal(err)
	}
	req := query{Q: "retry deadline", Limit: 5, Fast: true, MinScore: -1}
	embed := func(string) ([]float32, error) { return []float32{1, 0}, nil }
	got, _, err := rankHits(s, idx, req, embed)
	if err != nil || len(got) != 1 || got[0].Entry.ID != "0" {
		t.Errorf("incidental mentions got through: %v %v", got, err)
	}
	req.Fast = false
	if all, _, err := rankHits(s, idx, req, embed); err != nil || len(all) != 2 {
		t.Errorf("broad search must keep both mentions: %v %v", all, err)
	}
}

func TestSearchPastedFileLocation(t *testing.T) {
	e := newEnv(t)
	id := firstID(e.must("", "add", "--tag", "jobs", "--file", "tools/cleanup.go", "--file", "worker/queue.go", "Sort by enqueue time"))
	e.must("", "add", "--tag", "db", "--file", "storage/queue.go", "Database queue")
	for _, path := range []string{"./worker/queue.go:42:9", "worker/queue.go#L17-L23"} {
		if out := e.must("", "search", "--keyword", path, "--limit", "1"); !strings.HasPrefix(out, id) || !strings.Contains(out, "worker/queue.go") {
			t.Errorf("diagnostic %q: %s", path, out)
		}
		if out := e.must("", "context", "--file", path); !strings.Contains(out, id) || !strings.Contains(out, "worker/queue.go") || strings.Contains(out, "Database queue") {
			t.Errorf("file-scoped handoff %q: %s", path, out)
		}
	}
	if out := e.must("", "search", "--literal", "worker/queue.go:42:9"); out != "" {
		t.Errorf("literal location changed: %s", out)
	}
}

func TestLargeSearchLimit(t *testing.T) {
	e := newEnv(t)
	var inputs []map[string]any
	for i := 0; i < 65; i++ {
		inputs = append(inputs, map[string]any{"body": fmt.Sprintf("Review migration %d", i), "tags": []string{"db"}})
	}
	input, err := json.Marshal(inputs)
	if err != nil {
		t.Fatal(err)
	}
	ids := strings.Fields(e.must(string(input), "add", "--batch"))
	for _, mode := range []string{"--keyword", "--newest", "--oldest"} {
		out := e.must("", "search", mode, "migration", "--limit", "60")
		if n := strings.Count(out, "(keyword)"); n != 60 {
			t.Errorf("%s silently stopped at %d matches", mode, n)
		}
		if mode == "--oldest" && !strings.HasPrefix(out, ids[0]) || mode == "--newest" && !strings.HasPrefix(out, ids[len(ids)-1]) {
			t.Errorf("wrong first hit for %s", mode)
		}
	}
	if n := strings.Count(e.must("", "search", "--keyword", "migration", "--limit", "99999999999"), "(keyword)"); n != 65 {
		t.Errorf("large limit: %d hits", n)
	}
}

func TestFastSearchDuringIndexing(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	// Simulate a server with a partially embedded journal. The newest
	// note matches both common words. A partial mention isn't sufficient.
	for i, title := range []string{"Cache size", "Server timeout", "Cache timeout", "Cache retries"} {
		if err := s.Insert(Entry{ID: fmt.Sprint(i), Title: title}); err != nil {
			t.Fatal(err)
		}
		if i < 2 {
			if err := s.SetVec(fmt.Sprint(i), []float32{0, 1}, "test"); err != nil {
				t.Fatal(err)
			}
		}
	}
	idx, err := buildMemIndex(s, "test")
	if err != nil {
		t.Fatal(err)
	}
	req := query{Q: "cache timeout", Fast: true, Limit: 5, MinScore: -1}
	embed := func(string) ([]float32, error) { return []float32{1, 0}, nil }
	hits, _, err := rankHits(s, idx, req, embed)
	if err != nil || len(hits) != 1 || hits[0].Entry.ID != "2" {
		t.Errorf("missing or misleading results while waiting for embeddings: %v %v", hits, err)
	}
	req.MinScore = .95
	hits, _, err = rankHits(s, idx, req, embed)
	if err != nil || len(hits) != 0 {
		t.Errorf("unindexed hit bypassed explicit minimum: %v %v", hits, err)
	}
}

func TestFastSearchLargeLimitWithVectors(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for i := range 64 {
		id := fmt.Sprint(i)
		if err := s.Insert(Entry{ID: id, Title: "Pool timeout under load"}); err != nil {
			t.Fatal(err)
		}
		if err := s.SetVec(id, []float32{1, 0}, "test"); err != nil {
			t.Fatal(err)
		}
	}
	idx, err := buildMemIndex(s, "test")
	if err != nil {
		t.Fatal(err)
	}
	hits, _, err := rankHits(s, idx, query{Q: "pool timeout", Fast: true, Limit: 50, MinScore: -1}, func(string) ([]float32, error) { return []float32{1, 0}, nil })
	if err != nil || len(hits) != 50 {
		t.Errorf("fast search returned %d of 50 exact matches: %v", len(hits), err)
	}
}
