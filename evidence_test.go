package main

import (
	"encoding/json"
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"
)

func TestQuestionLookup(t *testing.T) {
	e := newEnv(t)
	const question = "What time does the nightly backup start?"
	const topic = "nightly backup"
	duration := firstID(e.must("", "add", "--tag", "ops", "The nightly backup takes 90 minutes."))
	query := func(task string, flags ...string) (string, []string, []Hit) {
		t.Helper()
		var result queryResult
		cmd := []string{"search", "--json", "--keyword", "--question", task, topic}
		if err := json.Unmarshal([]byte(e.must("", append(cmd, flags...)...)), &result); err != nil {
			t.Fatal(err)
		}
		if result.Assessment == nil {
			t.Fatal("missing question assessment")
		}
		return result.Assessment.Status, result.Assessment.Reasons, result.Hits
	}
	if status, _, hits := query(question); status != "related" || len(hits) != 1 || hits[0].Support != "related" || hits[0].Entry.ID != duration || !slices.Contains(hits[0].Evidence, "missing_clock_time") {
		t.Fatalf("expected a related note and missing time, got %q %+v", status, hits)
	}
	if status, reasons, hits := query(question, "--fast"); status != "insufficient" || hits == nil || len(hits) > 0 || !slices.Contains(reasons, "missing_clock_time") {
		t.Fatalf("time unknown: %s %v %+v", status, reasons, hits)
	}
	if status, _, hits := query("How long does the nightly backup take?", "--fast"); status != "supported" || len(hits) != 1 || hits[0].Entry.ID != duration || !strings.Contains(hits[0].Passage, "90 minutes") {
		t.Fatalf("the same lookup should answer a duration: %s %+v", status, hits)
	}
	e.must("", "add", "--tag", "ops", "The nightly backup takes 90 minutes. Reports publish at 09:30.")
	if status, _, hits := query(question, "--fast"); status != "insufficient" || len(hits) != 0 {
		t.Fatalf("borrowed a time from another sentence: %s %+v", status, hits)
	}
	const quote = "The nightly backup starts at 21:30 UTC."
	id := firstID(e.must("", "add", "--tag", "ops", "--title", "Schedule", strings.Repeat("Other plans. ", 38)+quote+" Reports start at 09:30."))
	e.must("", "add", "--tag", "ops", "Nightly backup")
	if status, _, hits := query(question, "--limit", "1"); status != "supported" || len(hits) != 1 || hits[0].Entry.ID != id || hits[0].Passage != quote || !strings.Contains(hits[0].Entry.Body, hits[0].Passage) {
		t.Fatalf("want exact evidence before the result limit: %s %+v", status, hits)
	}
	if status, _, hits := query(question, "--limit", "0"); status == "supported" || len(hits) != 0 {
		t.Error("reported hidden evidence at limit zero")
	}
	if status, _, hits := query(question, "--oldest", "--limit", "1"); status != "related" || len(hits) != 1 || hits[0].Support != "related" {
		t.Errorf("summary disagrees with visible date-ordered hit: %s %+v", status, hits)
	}
	if status, _, hits := query(question, "--fast", "--exclude", id); status != "insufficient" || len(hits) != 0 {
		t.Errorf("excluded evidence leaked: %s %+v", status, hits)
	}
	if got := e.must("", "context", "--keyword", "--question", question, "--json", topic); !strings.Contains(got, quote) || strings.Contains(got, duration) {
		t.Errorf("wrong context: %s", got)
	}
	e.must("", "add", "--tag", "ops", "--kind", "decision", "--supersedes", id, "The schedule is under review.")
	if got := e.must("", "context", "--keyword", "--question", question, "--json", topic); !strings.Contains(got, "insufficient") || strings.Contains(got, id) {
		t.Errorf("unverified successor inherited support: %s", got)
	}
}

func TestQuestionInput(t *testing.T) {
	e := newEnv(t)
	const question = "Which version of Python is deployed?"
	id := firstID(e.must("", "add", "--tag", "deploy", "We deployed Python 3.12."))
	for _, name := range []string{"search", "context"} {
		if got := e.must("", name, "--keyword", "--json", "--question", question); !strings.Contains(got, id) || !strings.Contains(got, "supported") {
			t.Errorf("no separate keywords: %s", got)
		}
		for _, args := range [][]string{{"--question", "  ", "python"}, {"--literal", "--question", question, "python"}} {
			if _, msg, err := e.run("", append([]string{name}, args...)...); err == nil || !strings.Contains(msg, "--question") {
				t.Errorf("invalid arguments %v: %q %v", args, msg, err)
			}
		}
	}
}

func TestQuestionSameSubject(t *testing.T) {
	for _, tc := range []struct{ name, title, body, lookup, question, want string }{
		{"time belongs to reports", "", "Nightly backups take 90 minutes. Reports start at 08:30.", "nightly backups", "What time do nightly backups start?", ""},
		{"time is only in a proposal", "", "Should the nightly backups start at 08:30?", "nightly backups", "What time do nightly backups start?", ""},
		{"subject on first line", "", "Nightly backups\n\n21:30 UTC.", "nightly backups", "What time do nightly backups start?", "21:30 UTC."},
		{"subject in heading", "Nightly backups", "21:30 UTC.", "nightly backups", "What time do nightly backups start?", "21:30 UTC."},
		{"shared auxiliary", "", "Only editors can change billing.", "change billing", "Can I change the font size?", ""},
		{"related task", "", "The release token is created in the admin panel.", "release token", "How do I revoke a release token?", ""},
		{"another platform", "Linux workers", "Reserve six workers for production.", "workers", "How many macOS workers do we reserve?", ""},
		{"clock is not a count", "", "Backup jobs start at 02:30 UTC.", "backup", "How many backup jobs do we run?", ""},
		{"count with a clock", "", "Three backup jobs start at 02:30 UTC.", "backup", "How many backup jobs do we run?", "Three backup jobs"},
		{"duration is not a count", "", "Archived builds expire after 90 days.", "archived builds", "How many builds have we archived?", ""},
		{"heading supplies the name", "Linux worker pool", "Keep six workers available during the day.", "workers", "How many Linux workers are available during the day?", "six workers"},
		{"question as heading", "Why did builds fail?", "The compiler was missing.", "builds", "Why did builds fail?", "compiler was missing"},
		{"unanswered question", "", "Why did builds fail?", "builds", "Why did builds fail?", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e := newEnv(t)
			args := []string{"add", "--tag", "ops"}
			if tc.title != "" {
				args = append(args, "--title", tc.title)
			}
			e.must("", append(args, tc.body)...)
			var r queryResult
			if err := json.Unmarshal([]byte(e.must("", "search", "--keyword", "--fast", "--json", "--question", tc.question, tc.lookup)), &r); err != nil {
				t.Fatal(err)
			}
			if tc.want == "" {
				if len(r.Hits) > 0 || r.Assessment == nil || r.Assessment.Status != "insufficient" {
					t.Errorf("accepted insufficient evidence: %+v", r)
				}
			} else if len(r.Hits) != 1 || !strings.Contains(r.Hits[0].Passage, tc.want) || !strings.Contains(tc.body, r.Hits[0].Passage) {
				t.Errorf("missing passage with %q: %+v", tc.want, r)
			}
		})
	}
}

func TestQuestionBudget(t *testing.T) {
	e := newEnv(t)
	const task = "What time does the archive run?"
	const detail = "The archive runs at 17:30 UTC, except on Fridays when it runs at 16:00 UTC."
	e.must("", "add", "--title", "Schedule", "--tag", "ops", detail)
	cmd := []string{"context", "--keyword", "--json", "--question", task, "archive"}
	whole := e.must("", cmd...)
	if !strings.Contains(whole, detail) {
		t.Fatalf("missing qualification: %s", whole)
	}
	if _, msg, err := e.run("", append(cmd, "--budget", strconv.Itoa(len(whole)-1))...); err == nil || !strings.Contains(msg, "--budget") {
		t.Errorf("clipped a qualification: err=%v %s", err, msg)
	}
	e.must("", "add", "--title", "Schedule", "--tag", "ops", "The archive runs at 16:30 UTC, except on Fridays when it runs at 15:00 UTC.")
	limited := e.must("", append(cmd, "--budget", strconv.Itoa(len(whole)))...)
	var out brief
	if err := json.Unmarshal([]byte(limited), &out); err != nil || len(out.Items) != 1 || !strings.HasSuffix(out.Items[0].Detail, "00 UTC.") || len(limited) > len(whole) {
		t.Errorf("expected one complete source: %s", limited)
	}
}

func TestQuestionVectorRanking(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("study")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	const model = "fixture"
	for i, id := range []string{"a", "b", "c"} {
		if err := s.Insert(Entry{ID: id, Title: "Backup", Body: "Backup uses compression on disk " + id + "."}); err != nil {
			t.Fatal(err)
		}
		which := model
		if id == "c" {
			which = "another-model"
		}
		if err := s.SetVec(id, [][]float32{{1, 0}, {0, 1}, {3, 4}}[i], which); err != nil {
			t.Fatal(err)
		}
	}
	idx, err := buildMemIndex(s, model)
	if err != nil {
		t.Fatal(err)
	}
	const task = "Which backup uses compression?"
	var calls []string
	embed := func(text string) ([]float32, error) {
		calls = append(calls, text)
		if text == task {
			return []float32{3, 4}, nil
		}
		return []float32{.75, .66}, nil
	}
	req := query{Q: "backup", Limit: 1, Fast: true, MinScore: -1}
	ordinary, err := rankedQuery(s, idx, req, embed)
	if err != nil || len(ordinary.Hits) != 1 || ordinary.Hits[0].Entry.ID != "a" || ordinary.Assessment != nil {
		t.Fatalf("ordinary nearest neighbor: %+v %v", ordinary, err)
	}
	req.Question = task
	req.Limit = 3
	calls = nil
	result, err := rankedQuery(s, idx, req, embed)
	if err != nil || len(result.Hits) != 3 || !slices.Equal(calls, []string{req.Q, task}) {
		t.Fatalf("want one embedding per distinct input, got %v, hits %v: %v", calls, result.Hits, err)
	}
	// Unit axes dotted with (3,4)/5. The second axis should win the
	// combined ranking despite the first being closer to the lookup.
	for i, id := range []string{"b", "a", "c"} {
		hit := result.Hits[i]
		if hit.Entry.ID != id {
			t.Fatalf("rank %d: want %q, got %q", i+1, id, hit.Entry.ID)
		}
		if id == "c" {
			if hit.QuestionSim != nil {
				t.Error("mixed model revisions")
			}
		} else if hit.QuestionSim == nil || math.Abs(float64(*hit.QuestionSim)-[]float64{.8, .6}[i]) > 1e-6 {
			t.Errorf("bad cosine on %s: %+v", id, hit)
		}
	}
	req.Limit = 1
	req.Filter.Exclude = []string{"b"}
	filtered, err := rankedQuery(s, idx, req, embed)
	if err != nil || len(filtered.Hits) != 1 || filtered.Hits[0].Entry.ID != "a" {
		t.Errorf("excluded neighbor leaked: %+v %v", filtered, err)
	}
	calls = nil
	req.Q = task
	if _, err := rankedQuery(s, idx, req, embed); err != nil || len(calls) != 1 {
		t.Errorf("same input embedded twice: %v %v", calls, err)
	}
}

func TestQuestionWeakNeighbors(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("distant")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	e := Entry{ID: "x", Title: "Editors", Body: "Editors can change the billing contact."}
	if err := s.Insert(e); err != nil {
		t.Fatal(err)
	}
	if err := s.SetVec(e.ID, []float32{0, 1}, "fixture"); err != nil {
		t.Fatal(err)
	}
	idx, err := buildMemIndex(s, "fixture")
	if err != nil {
		t.Fatal(err)
	}
	// Two shared words, but both vectors are perpendicular to this
	// unrelated result. A partial text match cannot promote it to proof.
	req := query{Q: "contact printer change", Question: "Where do I change printer contact details?", Fast: true, Limit: 1, MinScore: -1}
	res, err := rankedQuery(s, idx, req, func(string) ([]float32, error) { return []float32{1, 0}, nil })
	if err != nil || len(res.Hits) > 0 || res.Assessment == nil || res.Assessment.Status != "insufficient" {
		t.Errorf("weak neighbor accepted as evidence: %+v %v", res, err)
	}
}
