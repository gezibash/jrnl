package main

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
)

// Equally good text matches normally prefer the newer ID. A follow-up
// citing the original investigation should win a tie with a duplicate.
func TestLinkedFollowup(t *testing.T) {
	e := newEnv(t)
	add := func(body string) string { return firstID(e.must("", "add", "--tag", "sync", body)) }
	seed := add("Queue timeout investigation")
	fix := add("Queue timeout fixed")
	duplicate := add("Queue timeout fixed")
	other := add("Unrelated work")
	search := func(want string, linked bool, flags ...string) {
		t.Helper()
		args := append([]string{"search", "--json", "--keyword", "queue timeout"}, flags...)
		var response struct {
			Hits []struct {
				Entry      Entry
				Confidence string
				Evidence   []string
			}
		}
		if err := json.Unmarshal([]byte(e.must("", args...)), &response); err != nil {
			t.Fatal(err)
		}
		if len(response.Hits) == 0 || response.Hits[0].Entry.ID != want {
			t.Fatalf("wanted %s first, got %+v", want, response)
		}
		for _, h := range response.Hits {
			if h.Entry.ID == other {
				t.Error("link alone made an unrelated note eligible")
			}
			if h.Confidence != "high" {
				t.Errorf("expected all query words to match without a model: %+v", h)
			}
			if slices.Contains(h.Evidence, "linked_followup") != (h.Entry.ID == fix && linked) {
				t.Errorf("incorrect link evidence: %v", h)
			}
		}
	}
	search(duplicate, false)
	e.must("", "link", fix, seed)
	e.must("", "link", other, seed)
	search(fix, true)
	search(duplicate, false, "--exclude", seed)
	search(duplicate, false, "--newest")
	e.must("", "link", fix, seed, "--rm")
	search(duplicate, false)
}

type rankedNote struct {
	id, title, body string
	sim             float64
}

// A unit vector [s, sqrt(1-s²)] has cosine s with the query [1, 0].
// Exercise the full ranking and result-loading path without a model.
func rankNotes(t *testing.T, notes []rankedNote) func(query) []Hit {
	t.Helper()
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	for _, note := range notes {
		if err := s.Insert(Entry{ID: note.id, Title: note.title, Body: note.body}); err != nil {
			t.Fatal(err)
		}
		v := []float32{float32(note.sim), float32(math.Sqrt(1 - note.sim*note.sim))}
		if err := s.SetVec(note.id, v, "test"); err != nil {
			t.Fatal(err)
		}
	}
	idx, err := buildMemIndex(s, "test")
	if err != nil {
		t.Fatal(err)
	}
	embed := func(string) ([]float32, error) { return []float32{1, 0}, nil }
	return func(req query) []Hit {
		t.Helper()
		hits, warnings, err := rankHits(s, idx, req, embed)
		if err != nil || len(warnings) > 0 {
			t.Fatal(err, warnings)
		}
		return hits
	}
}

func TestKeywordOutsideVectorShortlist(t *testing.T) {
	// The best lexical result clears the cosine floor even though more
	// than 30 generic notes are a little closer in vector space.
	notes := []rankedNote{{"main", "Queue cleanup", "", .83}}
	for i := range 40 {
		notes = append(notes, rankedNote{fmt.Sprint(i), "Release notes", "", .88})
	}
	search := rankNotes(t, notes)
	req := query{Q: "queue cleanup", MinScore: .80, Limit: 5}
	hits := search(req)
	if len(hits) == 0 || hits[0].Entry.ID != "main" || math.Abs(float64(hits[0].Sim)-.83) > .01 || !slices.Contains(hits[0].Evidence, "semantic") {
		t.Fatalf("threshold lost the best keyword result or its cosine: %v", hits)
	}
	req.MinScore = .86
	if hits = search(req); len(hits) == 0 || slices.ContainsFunc(hits, func(h Hit) bool { return h.Entry.ID == "main" }) {
		t.Errorf("higher cosine floor should remove that result: %v", hits)
	}
}

func TestBroadSearchKeepsCloserParaphrase(t *testing.T) {
	search := rankNotes(t, []rankedNote{
		{"main", "Fix startup crash", "", .76},
		{"side", "Startup logo design", "", .31},
		{"related", "Exit when launching the app", "", .56},
		{"noise", "Office supplies", "", .22},
	})
	req := query{Q: "startup crash", Limit: 5, MinScore: -1}
	hits := search(req)
	if len(hits) != 2 || hits[0].Entry.ID != "main" || hits[1].Entry.ID != "related" || hits[1].Confidence != "low" {
		t.Errorf("wanted the fix and the closer paraphrase without extra results: %v", hits)
	}
	req.Filter.Exclude = []string{"main", "side"}
	if hits := search(req); len(hits) != 0 {
		t.Errorf("weak neighbors alone must not create hits: %v", hits)
	}
}

func TestWeightedKeywordEvidence(t *testing.T) {
	search := rankNotes(t, []rankedNote{
		{"a", "Rollback", "Rollback the deployment safely", .61},
		{"b", "Team notes", strings.Repeat("Today we discussed release schedules and hiring. ", 20) + "Mentioned rollback.", .64},
	})
	hits := search(query{Q: "rollback instructions", Limit: 2, MinScore: -1})
	if len(hits) != 2 || hits[0].Entry.ID != "a" {
		t.Fatalf("incidental mention displaced the main topic: %+v", hits)
	}
}

func TestSemanticSeparation(t *testing.T) {
	for _, tc := range []struct {
		name      string
		top, rest float64
		want      int
	}{
		{"uniform background", .66, .62, 0},
		{"isolated paraphrase", .63, .43, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			notes := []rankedNote{{"main", "Enlarge the input font in Safari", "", tc.top}}
			for i := range 39 {
				notes = append(notes, rankedNote{fmt.Sprint(i), "Release notes", "", tc.rest})
			}
			search := rankNotes(t, notes)
			req := query{Q: "typing zooms on mobile", Limit: 5, Fast: true, MinScore: -1}
			hits := search(req)
			if len(hits) != tc.want || len(hits) > 0 && hits[0].Entry.ID != "main" {
				t.Errorf("got %v, want %d", hits, tc.want)
			}
			req.MinScore = .61
			if len(search(req)) == 0 {
				t.Error("explicit threshold must allow broader results")
			}
		})
	}
}

func TestLongPrompt(t *testing.T) {
	// The two shared words are common to many possible incidents.
	// A long request needs more support when all the scores look alike.
	notes := []rankedNote{{"queue", "Deployment queue", "Run one task at a time.", .68}}
	for i := range 39 {
		notes = append(notes, rankedNote{fmt.Sprint(i), "Release notes", "", .64})
	}
	search := rankNotes(t, notes)
	req := query{Q: "Check whether the deployment queue stalled during yesterday's outage and explain which customers lost uploads before recovery", Limit: 5, Fast: true, MinScore: -1}
	if got := search(req); len(got) > 0 {
		t.Errorf("no evidence of this incident: %v", got)
	}
	req.Q = "deployment queue"
	if got := search(req); len(got) == 0 || got[0].Entry.ID != "queue" {
		t.Errorf("lost the targeted lookup: %v", got)
	}
}

func TestPartialQuestion(t *testing.T) {
	for _, tc := range []struct{ q, related, answer, gap string }{
		{"How do I revoke a shared link?", "Create a shared link in Settings.", "Select Remove to revoke access.", "missing_action"},
		{"Can users edit drafts from the mobile app?", "Users edit drafts on the desktop.", "Tap Edit in the mobile app.", "missing_scope"},
		{"Can I protect backups with a password?", "Backups run at midnight.", "Set a password when creating the archive.", "missing_scope"},
	} {
		t.Run(tc.q, func(t *testing.T) {
			search := rankNotes(t, []rankedNote{
				{"related", "Setup", tc.related, .62},
				{"answer", "Settings", tc.answer, .64},
			})
			req := query{Q: tc.q, Limit: 5, MinScore: -1}
			if hits := search(req); !slices.ContainsFunc(hits, func(h Hit) bool {
				return h.Entry.ID == "related" && slices.Contains(h.Evidence, tc.gap)
			}) {
				t.Errorf("ordinary search should explain the gap: %v", hits)
			}
			req.Fast = true
			if hits := search(req); len(hits) != 1 || hits[0].Entry.ID != "answer" {
				t.Errorf("wanted just the supporting note: %v", hits)
			}
		})
	}
}

// Prioritize exact multi-word titles over scattered or reversed terms.
func TestTitleOrder(t *testing.T) {
	e := newEnv(t)
	add := func(body string) string { return firstID(e.must("", "add", "--tag", "queue", body)) }
	exact := add("Retry queue")
	phrase := add("Retry queue details")
	add("Queue retry details")
	add("Retry the stale queue")
	got := e.must("", "search", "--keyword", "--limit", "2", "retry queue")
	lines := strings.Split(strings.TrimSpace(got), "\n")
	if len(lines) != 2 || !strings.HasPrefix(lines[0], exact) || !strings.HasPrefix(lines[1], phrase) {
		t.Fatalf("expected exact title followed by adjacent words, got %s", got)
	}
}

func TestTypoFallback(t *testing.T) {
	e := newEnv(t)
	add := func(body string) string { return firstID(e.must("", "add", "--tag", "ops", body)) }
	backup := add("Database backup")
	outage := add("Database outage")
	for _, q := range []string{"backpu", "backp", "backupp", "backip", "database backpu"} {
		t.Run(q, func(t *testing.T) {
			var response struct {
				Hits     []Hit
				Warnings []string
			}
			if err := json.Unmarshal([]byte(e.must("", "search", "--keyword", "--json", q)), &response); err != nil {
				t.Fatal(err)
			}
			if len(response.Hits) != 1 || response.Hits[0].Entry.ID != backup || len(response.Warnings) == 0 || !strings.Contains(response.Warnings[0], "backup") ||
				response.Hits[0].Confidence != "medium" || !slices.Contains(response.Hits[0].Evidence, "spelling_correction") {
				t.Errorf("expected a disclosed typo match, got %+v", response)
			}
		})
	}
	if got := e.must("", "search", "--keyword", "outage backpu"); !strings.HasPrefix(got, outage) || strings.Contains(got, backup) {
		t.Errorf("a correction without a complete match silently broadened search: %s", got)
	}
	if got := e.must("", "context", "--keyword", "--json", "database backup"); !strings.Contains(got, `"confidence":"high"`) {
		t.Errorf("missing confidence for direct context match: %s", got)
	}
	for _, args := range [][]string{
		{"search", "--literal", "backpu"}, {"search", "--fast", "--keyword", "backpu"}, {"context", "--keyword", "backpu", "--json"},
		{"search", "--fast", "--min-score", "0", "database backpu"},
		{"search", "--keyword", "backpu.go"}, {"search", "--keyword", "backp2"}, {"search", "--keyword", "backpu", "--exclude", backup},
	} {
		if got := e.must("", args...); strings.Contains(got, backup) {
			t.Errorf("%v silently broadened: %s", args, got)
		}
	}
	bundle := add("Bundle support")
	bungle := add("Bungle support")
	if got := e.must("", "search", "--keyword", "bunkle"); got != "" {
		t.Errorf("guessed between competing corrections: %s", got)
	}
	if got := e.must("", "search", "--keyword", "bunkle", "--exclude", bungle); !strings.HasPrefix(got, bundle) {
		t.Errorf("excluded note blocked the only in-scope correction: %s", got)
	}
	add("Where the queue stalled")
	if _, warnings, err := e.run("", "search", "--keyword", "database wheer"); err != nil || warnings != "" {
		t.Errorf("a correction to a stopword silently dropped a term: %q %v", warnings, err)
	}
	id := add("Literal backpu token")
	if got := e.must("", "search", "--keyword", "backpu"); !strings.HasPrefix(got, id) || strings.Contains(got, backup) {
		t.Errorf("literal spelling lost priority: %s", got)
	}
}

// A close paraphrase of the topic can still omit the requested fact.
// Even a very high cosine must not let that entry consume the only slot.
func TestQuestionEvidence(t *testing.T) {
	for _, tc := range []struct{ q, related, answer, gap string }{
		{"What caused E041 on startup?", "E042 on startup means settings are missing.", "E041 means a corrupt settings file.", "missing_name"},
		{"How many Linux workers do we reserve?", "We reserve six Windows workers.", "Keep two Linux workers idle.", "missing_name"},
		{"How many macOS workers do we reserve?", "We reserve six Linux workers.", "Keep two macOS workers idle.", "missing_name"},
		{"How many workers do we reserve?", "We reserve workers on the server.", "Keep one worker idle.", "missing_quantity"},
		{"How long do we retain alerts?", "The last 20 alerts appear in the inbox.", "We keep alerts until logout.", "missing_duration"},
		{"How long do we cache failures?", "Cache only the latest 128MB of failures.", "Failures expire in 250ms.", "missing_duration"},
		{"Which version of Python is deployed?", "Python ships with the x86 worker.", "The worker runs Python 3.12.", "missing_version"},
		{"Which compiler version introduced the warning?", "The warning only appears in the x86 compiler.", "The warning first appeared in compiler v12.", "missing_version"},
		{"On which port does the dashboard listen?", "The dashboard has no login screen.", "The dashboard listens on localhost:8090.", "missing_port"},
		{"What time does the backup start?", "The backup takes 90 minutes in the local time zone.", "Start the backup at 04:30 UTC.", "missing_clock_time"},
		{"At what hour do we stop accepting orders?", "I am working on the order cutoff.", "Stop accepting orders at 6 pm.", "missing_clock_time"},
		{"How often do we refresh the cache?", "A cache refresh takes 2 seconds on each host.", "Refresh the cache every 5 minutes.", "missing_frequency"},
		{"How frequently are backups tested?", "Testing backups can take three days.", "Test the backups monthly.", "missing_frequency"},
		{"What does a storage upgrade cost?", "Each storage upgrade adds 100 GB.", "A storage upgrade costs €12 per month.", "missing_price"},
		{"How much do we pay for each export?", "The export job takes 12 minutes.", "Each export costs five cents.", "missing_price"},
		{"What's the price of a second seat?", "We can add 20 seats.", "A second seat comes at no charge.", "missing_price"},
		{"How often do we bill users?", "Generating each bill takes 4 seconds.", "We bill users on the first day of each month.", "missing_frequency"},
		{"How Many Attempts Do We Allow?", "We allow retries after failures.", "There is no retry limit.", "missing_quantity"},
		{"How   long do we keep sessions?", "We keep sessions encrypted.", "Sessions never expire.", "missing_duration"},
	} {
		t.Run(tc.q, func(t *testing.T) {
			search := rankNotes(t, []rankedNote{
				{"related", "Setup", tc.related, .93},
				{"answer", "Settings", tc.answer, .77},
			})
			req := query{Q: tc.q, MinScore: -1, Limit: 1}
			if h := search(req); len(h) != 1 || h[0].Entry.ID != "related" || h[0].Confidence != "low" || !slices.Contains(h[0].Evidence, tc.gap) {
				t.Errorf("ordinary search should explain the related hit: %+v", h)
			}
			req.Fast = true
			if h := search(req); len(h) != 1 || h[0].Entry.ID != "answer" {
				t.Errorf("fast search should find the supporting note: %+v", h)
			}
			req.Filter.Exclude = []string{"answer"}
			if h := search(req); len(h) != 0 {
				t.Errorf("no answer remains: %+v", h)
			}
			req.MinScore = .85
			if h := search(req); len(h) != 1 || h[0].Entry.ID != "related" {
				t.Errorf("explicit minimum should still return related hits: %+v", h)
			}
		})
	}
}

func TestQuestionParaphrases(t *testing.T) {
	// Protect cases where an exact verb or a clock reading would be
	// inappropriate, even when the embedding alone is weak.
	for _, tc := range []struct{ q, body string }{
		{"How do I restore backups?", "Recover from backups using the recover.sh script."},
		{"How can I get a login link?", "Request a login link on the account page."},
		{"What time zone do we use for billing?", "Billing uses the Europe/Paris time zone."},
	} {
		t.Run(tc.q, func(t *testing.T) {
			search := rankNotes(t, []rankedNote{{"note", "Settings", tc.body, .62}})
			if hits := search(query{Q: tc.q, Fast: true, MinScore: -1, Limit: 1}); len(hits) != 1 {
				t.Error("suppressed a supporting note")
			}
		})
	}
}
