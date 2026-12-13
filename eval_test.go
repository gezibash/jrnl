package main

// Measures search on real journals, with questions kept outside this
// repository because they describe private projects:
//
//	JRNL_EVAL=~/.journal/eval.json go test -run TestEval -v
//
// The file is a list of sets, each run against one journal in ~/.journal.
// The original development sets use this format:
//
//	[{"name": "long questions", "project": "owner-repo", "questions": [
//	  {"q": "why did logins fail after the deploy", "want": ["01M7…", "01M8…"]},
//	  {"q": "kubernetes pod keeps restarting"}]}]
//
// want lists the entries that answer q, picked by reading and never from
// search output; a question without want is unrelated, and nothing should
// be shown for it. at (RFC 3339) is when a real prompt was typed: entries
// written later, often because of it, are left out of its search. It needs
// the built-in embedding model, and skips without it.
//
// Sets with "reviewed": true use the same answers, near and missing fields
// as the public answer fixtures. Each requires an as-of timestamp. Keep
// questions, evidence and judgments outside this repository. For agent
// lookups q is the search text, question the earlier user task, and
// topical maps insufficient sources to verbatim passages.

import (
	"database/sql"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

type evalSet struct {
	Name, Project string
	Reviewed      bool
	Questions     []evalQuestion
}

type evalQuestion struct {
	judgment
	At, Question string
	Topical      map[string]string
	Want         []string // prior local sets used an ID list, no quotes
}

// Never count a missing label as a negative in a reviewed set. Require
// real source text and check eligibility against the historical index.
func (q evalQuestion) reviewedIDs(s *Store, idx *memIndex) ([]string, error) {
	if q.At == "" || strings.TrimSpace(q.Q) == "" || q.Want != nil {
		return nil, fmt.Errorf("expected a timestamped query with explicit labels")
	}
	if q.Question != "" && strings.TrimSpace(q.Question) == "" || q.Topical != nil && q.Question == "" {
		return nil, fmt.Errorf("expected an original task with the lookup")
	}
	if len(q.Answers) == 0 {
		if strings.TrimSpace(q.Missing) == "" {
			return nil, fmt.Errorf("missing explanation for negative label")
		}
		if _, ok := idx.docByID[q.Near]; q.Near != "" && !ok {
			return nil, fmt.Errorf("distractor unavailable at question time")
		}
	} else if q.Near != "" || q.Missing != "" {
		return nil, fmt.Errorf("conflicting labels")
	}
	check := func(id, quote string) error {
		if _, ok := idx.docByID[id]; !ok {
			return fmt.Errorf("source unavailable at question time")
		}
		e, err := s.Get(id)
		if err != nil {
			return err
		}
		if strings.TrimSpace(quote) == "" || !(strings.Contains(e.Body, quote) || strings.Contains(e.Title, quote)) {
			return fmt.Errorf("evidence is not a verbatim passage")
		}
		return nil
	}
	for id, quote := range q.Topical {
		if _, ok := q.Answers[id]; ok {
			return nil, fmt.Errorf("same source marked sufficient and insufficient")
		}
		if err := check(id, quote); err != nil {
			return nil, err
		}
	}
	var ids []string
	for id, quote := range q.Answers {
		if err := check(id, quote); err != nil {
			return nil, err
		}
		ids = append(ids, id)
	}
	return ids, nil
}

func TestEval(t *testing.T) {
	path := os.Getenv("JRNL_EVAL")
	if path == "" {
		t.Skip("JRNL_EVAL not set")
	}
	if rest, ok := strings.CutPrefix(path, "~/"); ok {
		home, _ := os.UserHomeDir()
		path = filepath.Join(home, rest)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var sets []evalSet
	if err := json.Unmarshal(b, &sets); err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	if len(sets) == 0 {
		t.Fatal("no evaluation sets")
	}
	needLocalModel(t)
	var total struct{ positive, found, wrongOnly, negative, falseHits, highFalse int }
	var paired struct{ positive, found, negative, falseHits, wrongOnly, near, broad, accepted int }
	for _, set := range sets {
		if err := checkProject(set.Project); err != nil {
			t.Fatal(err)
		}
		if len(set.Questions) == 0 {
			t.Fatalf("%s: no questions", set.Name)
		}
		// A copy is measured, never the journal itself: opening one with
		// this code upgrades its schema, and an installed jrnl that is
		// older would then refuse it.
		home, _ := os.UserHomeDir()
		src := filepath.Join(home, ".journal", set.Project, "journal.db")
		if h := os.Getenv("JRNL_EVAL_HOME"); h != "" {
			src = filepath.Join(h, set.Project, "journal.db")
		}
		if _, err := os.Stat(src); err != nil {
			t.Skipf("no journal %s here", set.Project)
		}
		tmp := t.TempDir()
		if err := os.Mkdir(filepath.Join(tmp, set.Project), 0o700); err != nil {
			t.Fatal(err)
		}
		ro, err := sql.Open("sqlite", "file:"+src+"?mode=ro")
		if err != nil {
			t.Fatal(err)
		}
		_, err = ro.Exec(`VACUUM INTO ?`, filepath.Join(tmp, set.Project, "journal.db"))
		ro.Close()
		if err != nil {
			t.Fatalf("copy %s: %v", src, err)
		}
		t.Setenv("JRNL_HOME", tmp)
		s, err := Open(set.Project)
		if err != nil {
			t.Fatal(err)
		}
		full, err := buildMemIndex(s, localID)
		if err != nil {
			t.Fatal(err)
		}
		var pos, neg, first, top5, shown, leaks, vectors, entries, wanted int
		var fastFirst, high, highLeaks int
		for i, e := range set.Questions {
			idx := full
			if e.At != "" {
				idx = replayIndex(t, s, e.At)
			}
			if set.Reviewed {
				e.Want, err = e.reviewedIDs(s, idx)
				if err != nil {
					t.Fatalf("%s case %d: %v", set.Name, i+1, err)
				}
			} else if e.Answers != nil || e.Near != "" || e.Missing != "" || e.Question != "" || e.Topical != nil {
				t.Fatalf("%s case %d: explicit labels require a reviewed set", set.Name, i+1)
			}
			v, err := local.embed([]string{formatQuery(e.Q)}, false)
			if err != nil {
				t.Fatal(err)
			}
			// Count what search actually returns at --limit 5. The raw
			// shortlist can include neighbors filtered before display.
			req := query{Q: e.Q, Limit: 5, MinScore: -1}
			cands, _ := idx.searchCandidates(req, v[0], nil)
			req.Fast = true
			kept, _ := idx.searchCandidates(req, v[0], nil)
			if e.Question != "" {
				req.Question = e.Question
				result, err := rankedQuery(s, idx, req, func(text string) ([]float32, error) {
					if text == e.Q {
						return v[0], nil
					}
					vec, err := local.embed([]string{formatQuery(text)}, false)
					if err != nil {
						return nil, err
					}
					return vec[0], nil
				})
				if err != nil || len(result.Warn) > 0 || result.Assessment == nil {
					t.Fatalf("paired search at case %d: %v, %d warnings", i+1, err, len(result.Warn))
				}
				if len(e.Want) > 0 {
					paired.positive++
					if slices.ContainsFunc(result.Hits, func(h Hit) bool { return slices.Contains(e.Want, h.Entry.ID) }) {
						paired.found++
					} else if len(result.Hits) > 0 {
						paired.wrongOnly++
					}
				} else {
					paired.negative++
					if len(result.Hits) > 0 {
						paired.falseHits++
					}
				}
				if len(e.Topical) > 0 {
					paired.near++
					if slices.ContainsFunc(cands, func(c candidate) bool { return e.Topical[c.id] != "" }) {
						paired.broad++
					}
					if slices.ContainsFunc(result.Hits, func(h Hit) bool { return e.Topical[h.Entry.ID] != "" }) {
						paired.accepted++
					}
				}
			}
			entries += len(kept)
			for _, k := range kept {
				if slices.Contains(e.Want, k.id) {
					wanted++
				}
			}
			if len(e.Want) == 0 {
				neg++
				if slices.ContainsFunc(kept, func(c candidate) bool { return c.confidence == highConfidence }) {
					highLeaks++
				}
				if len(kept) > 0 {
					leaks++
					t.Logf("%s case %d: unanswered, returned %d notes", set.Name, i+1, len(kept))
				}
				continue
			}
			pos++
			if len(kept) > 0 && slices.Contains(e.Want, kept[0].id) {
				fastFirst++
			}
			if slices.ContainsFunc(kept, func(c candidate) bool {
				return c.confidence == highConfidence && slices.Contains(e.Want, c.id)
			}) {
				high++
			}
			sims := idx.similarities(v[0])
			if best := topK(sims, 1); len(best) == 1 && slices.Contains(e.Want, idx.ids[best[0]]) {
				vectors++
			}
			at := slices.IndexFunc(cands, func(c candidate) bool { return slices.Contains(e.Want, c.id) })
			if at == 0 {
				first++
			}
			if at >= 0 && at < 5 {
				top5++
			}
			if slices.ContainsFunc(kept, func(c candidate) bool { return slices.Contains(e.Want, c.id) }) {
				shown++
			} else {
				if len(kept) > 0 {
					total.wrongOnly++
				}
				t.Logf("%s case %d: fast miss (in ordinary top five: %t)", set.Name, i+1, at >= 0)
			}
		}
		total.positive += pos
		total.found += shown
		total.negative += neg
		total.falseHits += leaks
		total.highFalse += highLeaks
		fmt.Printf("%-15s %s, %d entries: first %d/%d (by vectors alone %d), top five %d/%d | gated: shown %d/%d, unrelated shown %d/%d, %d of %d entries shown wanted | fast first %d, high %d/%d, high unrelated %d/%d\n",
			set.Name, set.Project, len(full.ids), first, pos, vectors, top5, pos, shown, pos, leaks, neg, wanted, entries, fastFirst, high, pos, highLeaks, neg)
		s.Close()
	}
	if paired.positive+paired.negative > 0 {
		t.Logf("[PAIR] answers=%d/%d wrong-only=%d unanswered with a hit=%d/%d topical in broad=%d/%d topical accepted=%d/%d",
			paired.found, paired.positive, paired.wrongOnly, paired.falseHits, paired.negative, paired.broad, paired.near, paired.accepted, paired.near)
	}
	t.Logf("[EVAL] fast answers=%d/%d wrong-only=%d unanswered with a hit=%d/%d (high=%d)",
		total.found, total.positive, total.wrongOnly, total.falseHits, total.negative, total.highFalse)
}

// The two actual creation times encoded in these ULIDs are 100ms and
// 900ms after midnight. The later decision was backdated to the day before.
func TestReplayBeforeQuestion(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("history")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	old := Entry{ID: "01JGFJJZ340000000000000000", TS: "2025-01-01T00:00:00Z", Title: "Use a single worker"}
	later := Entry{ID: "01JGFJJZW40000000000000000", TS: "2024-12-31T12:00:00Z", Title: "Use multiple workers"}
	for _, e := range []Entry{old, later} {
		if err := s.Insert(e); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.Link(later.ID, old.ID, "supersedes"); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ at, want string }{
		{"2025-01-01T01:00:00.500+01:00", old.ID},
		{"2025-01-01T00:00:00.900Z", old.ID},
		{"2025-01-01T00:00:01Z", later.ID},
		{"2025-01-01T00:00:00.050Z", ""},
	} {
		idx := replayIndex(t, s, tc.at)
		got, _ := idx.searchCandidates(query{Q: "worker", Keyword: true, Fast: true, Limit: 1, MinScore: -1}, nil, nil)
		id := ""
		if len(got) > 0 {
			id = got[0].id
		}
		if id != tc.want {
			t.Errorf("at %s got %q, want %q", tc.at, id, tc.want)
		}
		if tc.want == old.ID {
			if hits, _ := idx.searchCandidates(query{Q: "multiple", Keyword: true, Limit: 1, MinScore: -1}, nil, nil); len(hits) > 0 {
				t.Error("a future decision affected an earlier search")
			}
			q := evalQuestion{judgment: judgment{Q: "How many workers?", Answers: map[string]string{old.ID: "single worker"}}, At: tc.at}
			if ids, err := q.reviewedIDs(s, idx); err != nil || !slices.Equal(ids, []string{old.ID}) {
				t.Errorf("lost a valid quote: %v, %v", ids, err)
			}
			q.Answers = map[string]string{later.ID: "multiple workers"}
			if _, err := q.reviewedIDs(s, idx); err == nil {
				t.Error("accepted a future answer")
			}
			q.Answers = map[string]string{old.ID: "five workers"}
			if _, err := q.reviewedIDs(s, idx); err == nil {
				t.Error("accepted invented evidence")
			}
			q.Answers = nil
			if _, err := q.reviewedIDs(s, idx); err == nil {
				t.Error("counted an unreviewed question as negative")
			}
			q.Q, q.Missing, q.Near = "Who runs the worker?", "No owner named", later.ID
			if _, err := q.reviewedIDs(s, idx); err == nil {
				t.Error("accepted a future distractor")
			}
			q.Near = old.ID
			if ids, err := q.reviewedIDs(s, idx); err != nil || len(ids) > 0 {
				t.Errorf("lost a valid negative: %v, %v", ids, err)
			}
			q.Q, q.Question = "worker", q.Q
			for _, tc := range []struct {
				id, quote string
				valid     bool
			}{
				{old.ID, "single worker", true},
				{old.ID, "five workers", false},
				{later.ID, "multiple workers", false},
			} {
				q.Topical = map[string]string{tc.id: tc.quote}
				if _, err := q.reviewedIDs(s, idx); (err == nil) != tc.valid {
					t.Errorf("unexpected topical label result for %q: %v", tc.quote, err)
				}
			}
			q.Near, q.Missing = "", ""
			q.Topical = map[string]string{old.ID: "single worker"}
			q.Answers = q.Topical
			if _, err := q.reviewedIDs(s, idx); err == nil {
				t.Error("same note cannot be both sufficient and only topical")
			}
		}
	}
}

// Rebuild against just the entries that existed at the time. Filtering a
// full index still lets future words, document frequencies and superseding
// notes change the result. A temporary table on the private copy's single
// connection shadows main.entries while the index loads. All other index
// loaders already ignore unknown document IDs on a cold build.
func replayIndex(t *testing.T, s *Store, at string) *memIndex {
	t.Helper()
	when, err := time.Parse(time.RFC3339Nano, at)
	if err != nil {
		t.Fatal(err)
	}
	// The first ten digits of a ULID encode its creation millisecond.
	// Keep backdated notes out. Conservatively omit same-ms writes.
	const digits = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
	var prefix [10]byte
	ms := when.UnixMilli()
	for i := len(prefix) - 1; i >= 0; i-- {
		prefix[i] = digits[ms&31]
		ms >>= 5
	}
	_, err = s.db.Exec("CREATE TEMP TABLE entries AS SELECT * FROM main.entries WHERE julianday(ts) < julianday(?) AND id < ? ORDER BY rowid", when.UTC().Format(time.RFC3339Nano), string(prefix[:]))
	if err != nil {
		t.Fatal(err)
	}
	idx, err := buildMemIndex(s, localID)
	if _, dropErr := s.db.Exec("DROP TABLE temp.entries"); dropErr != nil {
		t.Fatal(dropErr)
	}
	if err != nil {
		t.Fatal(err)
	}
	return idx
}
