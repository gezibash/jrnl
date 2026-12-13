package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// Keep evidence out of indexed text. Answers maps each independently
// sufficient source to a verbatim passage. Missing explains a negative.
// Near names a tempting source which lacks the requested fact.
type judgment struct {
	Q       string
	Answers map[string]string
	Missing string
	Near    string
}

type answerSet struct {
	Notes     []struct{ ID, Title, Body string }
	Questions []judgment
}

func readAnswers(t *testing.T, path string, seen map[string]string) answerSet {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var set answerSet
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&set); err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	if dec.Decode(new(any)) != io.EOF || len(set.Notes) == 0 || len(set.Questions) == 0 {
		t.Fatalf("%s: expected one nonempty journal and question set", path)
	}
	unique := func(text string) {
		key := strings.ToLower(strings.Join(strings.Fields(text), " "))
		if other := seen[key]; key == "" || other != "" {
			t.Fatalf("%s: blank or duplicate text %q (also in %s)", path, text, other)
		}
		seen[key] = path
	}
	bodies := map[string]string{}
	for _, n := range set.Notes {
		if strings.TrimSpace(n.ID) == "" || bodies[n.ID] != "" || strings.TrimSpace(n.Title) == "" {
			t.Fatalf("%s: invalid or duplicate source %q", path, n.ID)
		}
		unique(n.Body)
		bodies[n.ID] = n.Body
	}
	for _, q := range set.Questions {
		unique(q.Q)
		if len(q.Answers) == 0 {
			if strings.TrimSpace(q.Missing) == "" || (q.Near != "" && bodies[q.Near] == "") {
				t.Fatalf("%s: %q needs a missing fact and a valid distractor if specified", path, q.Q)
			}
			continue
		}
		if q.Missing != "" || q.Near != "" {
			t.Fatalf("%s: conflicting labels on %q", path, q.Q)
		}
		for id, quote := range q.Answers {
			if strings.TrimSpace(quote) == "" || !strings.Contains(bodies[id], quote) {
				t.Fatalf("%s: %q lacks quoted evidence in %q", path, q.Q, id)
			}
		}
	}
	return set
}

// Approximate an agent shortening a question to search terms. Freeze
// the omissions independently of the ranker's vocabulary. No source IDs,
// passage labels or knowledge of which questions have answers enter here.
func shortLookup(q string) string {
	omit := strings.Fields("a an the and or of to in on at for with by from is are was were be it this that what why how when where who do does did i we you my our which could should would can will just have has had they them their any those its also many long much may")
	var words []string
	for _, w := range strings.Fields(strings.Trim(q, " ?!.")) {
		if !slices.Contains(omit, strings.ToLower(w)) {
			words = append(words, w)
		}
	}
	if len(words) == 0 {
		return q
	}
	return strings.Join(words, " ")
}

var updateAnswerVectors = flag.Bool("update-answer-vectors", false, "re-embed the public answer fixtures with the pinned local model")

// Replay the same int8 vectors as memIndex. Ordinary tests need neither
// network access nor a model. A digest covers the actual inputs, model
// revision and vector bytes. Labels never go into the embedder.
func (set answerSet) vectors(t *testing.T, path string) [][]float32 {
	t.Helper()
	const dim = 384
	var texts []string
	for _, note := range set.Notes {
		texts = append(texts, formatDoc(note.Title, note.Body))
	}
	for _, q := range set.Questions {
		texts = append(texts, formatQuery(q.Q))
	}
	for _, q := range set.Questions {
		texts = append(texts, formatQuery(shortLookup(q.Q)))
	}
	path = strings.TrimSuffix(path, ".json") + ".vec"
	digest := func(data []byte) []byte {
		h := sha256.New()
		input, err := json.Marshal(append([]string{localID}, texts...))
		if err != nil {
			t.Fatal(err)
		}
		h.Write(input)
		h.Write(data)
		return h.Sum(nil)
	}
	if *updateAnswerVectors {
		vs, err := local.embed(texts, false)
		if err != nil {
			t.Fatal(err)
		}
		var data []byte
		for _, v := range vs {
			if len(v) != dim {
				t.Fatalf("%s: unexpected embedding dimension %d", path, len(v))
			}
			q, scale := quantizeQuery(nil, v)
			var buf [4]byte
			binary.LittleEndian.PutUint32(buf[:], math.Float32bits(scale))
			data = append(data, buf[:]...)
			for _, x := range q {
				data = append(data, byte(x))
			}
		}
		if err := os.WriteFile(path, append(digest(data), data...), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	raw, err := os.ReadFile(path)
	if err != nil || len(raw) != sha256.Size+len(texts)*(4+dim) || !bytes.Equal(raw[:sha256.Size], digest(raw[sha256.Size:])) {
		t.Fatalf("%s: missing, stale or corrupt vectors. See testdata/answers/README.md", path)
	}
	raw = raw[sha256.Size:]
	out := make([][]float32, len(texts))
	for i := range out {
		scale := math.Float32frombits(binary.LittleEndian.Uint32(raw))
		out[i] = make([]float32, dim)
		for j, x := range raw[4 : 4+dim] {
			out[i][j] = float32(int8(x)) * scale
		}
		raw = raw[4+dim:]
	}
	return out
}

type lookupStats struct {
	found, first, quoted, wrong, near, far, excluded int
}

// Compare the same lookup with and without the user's original question.
// Score whether the actual excerpt contains a labeled quote separately
// from retrieving the right entry.
func (a *lookupStats) measure(t *testing.T, s *Store, idx *memIndex, q judgment, quotes map[string]string, want []string, hintVec, questionVec []float32, paired bool) {
	t.Helper()
	req := query{Q: shortLookup(q.Q), Fast: true, Limit: 5, MinScore: -1}
	if paired {
		req.Question = q.Q
	}
	search := func(exclude []string) []Hit {
		t.Helper()
		req.Filter.Exclude = exclude
		result, err := rankedQuery(s, idx, req, func(text string) ([]float32, error) {
			if text == q.Q {
				return questionVec, nil
			}
			if text != req.Q {
				t.Fatalf("unexpected query %q", text)
			}
			return hintVec, nil
		})
		if err != nil || len(result.Warn) > 0 {
			t.Fatalf("%q: %v %v", q.Q, err, result.Warn)
		}
		if paired && (result.Assessment == nil || (result.Assessment.Status == "supported") != (len(result.Hits) > 0)) {
			t.Fatalf("inconsistent assessment for %q", q.Q)
		}
		for _, h := range result.Hits {
			if slices.Contains(exclude, h.Entry.ID) {
				t.Fatalf("returned an excluded note for %q", q.Q)
			}
			if paired && (h.Support != "supported" || h.Passage == "" || !(strings.Contains(h.Entry.Title, h.Passage) || strings.Contains(h.Entry.Body, h.Passage))) {
				t.Fatalf("missing verbatim passage for %q", q.Q)
			}
		}
		return result.Hits
	}
	hits := search(nil)
	if len(want) == 0 {
		if len(hits) > 0 {
			if q.Near != "" {
				a.near++
			} else {
				a.far++
			}
		}
		return
	}
	if at := slices.IndexFunc(hits, func(h Hit) bool { return quotes[h.Entry.ID] != "" }); at >= 0 {
		a.found++
		if at == 0 {
			a.first++
		}
		if slices.ContainsFunc(hits, func(h Hit) bool {
			quote := quotes[h.Entry.ID]
			return quote != "" && strings.Contains(h.Passage, quote)
		}) {
			a.quoted++
		}
	} else if len(hits) > 0 {
		a.wrong++
	}
	if len(search(want)) > 0 {
		a.excluded++
	}
}

type answerStats struct {
	short, paired                                   lookupStats
	positive, first, broad, fastFirst, found, wrong int
	near, nearHits, distractor, highNear            int
	far, farHits, withheldHits                      int
}

func (a *answerStats) measure(t *testing.T, path string, set answerSet) {
	t.Helper()
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("fixture")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	vs := set.vectors(t, path)
	ids := map[string]string{}
	for i, n := range set.Notes {
		// The ranker only sees ordinary entry fields and opaque IDs.
		id := fmt.Sprintf("01TEST%020d", i+1)
		ids[n.ID] = id
		if err := s.Insert(Entry{ID: id, Title: n.Title, Body: n.Body, Kind: "note", Project: "fixture"}); err != nil {
			t.Fatal(err)
		}
		if err := s.SetVec(id, vs[i], localID); err != nil {
			t.Fatal(err)
		}
	}
	idx, err := buildMemIndex(s, localID)
	if err != nil {
		t.Fatal(err)
	}
	for i, q := range set.Questions {
		quotes := map[string]string{}
		var want []string
		for id, quote := range q.Answers {
			want = append(want, ids[id])
			quotes[ids[id]] = quote
		}
		qi := len(set.Notes) + i
		a.short.measure(t, s, idx, q, quotes, want, vs[qi+len(set.Questions)], vs[qi], false)
		a.paired.measure(t, s, idx, q, quotes, want, vs[qi+len(set.Questions)], vs[qi], true)
		search := func(fast bool, exclude []string) []Hit {
			t.Helper()
			req := query{Q: q.Q, Fast: fast, MinScore: -1, Limit: 5, Filter: Filter{Exclude: exclude}}
			hits, warnings, err := rankHits(s, idx, req, func(text string) ([]float32, error) {
				if text != q.Q {
					t.Fatalf("unexpected query %q", text)
				}
				return vs[len(set.Notes)+i], nil
			})
			if err != nil || (fast && len(warnings) > 0) {
				t.Fatalf("%q: %v %v", q.Q, err, warnings)
			}
			for _, h := range hits {
				if slices.Contains(exclude, h.Entry.ID) {
					t.Fatalf("%q: returned an excluded answer", q.Q)
				}
			}
			return hits
		}
		fast := search(true, nil)
		if len(want) == 0 {
			if q.Near != "" {
				a.near++
				if len(fast) > 0 {
					a.nearHits++
					if slices.ContainsFunc(fast, func(h Hit) bool { return h.Entry.ID == ids[q.Near] }) {
						a.distractor++
					}
					if slices.ContainsFunc(fast, func(h Hit) bool { return h.Confidence == highConfidence }) {
						a.highNear++
					}
				}
			} else {
				a.far++
				if len(fast) > 0 {
					a.farHits++
				}
			}
			if len(fast) > 0 {
				t.Logf("false hit %q -> %q (%s, %.3f). Missing: %s", q.Q, fast[0].Entry.Title, fast[0].Confidence, fast[0].Sim, q.Missing)
			}
			continue
		}
		a.positive++
		correct := func(h Hit) bool { return slices.Contains(want, h.Entry.ID) }
		broad := search(false, nil)
		if len(broad) > 0 && correct(broad[0]) {
			a.first++
		}
		if slices.ContainsFunc(broad, correct) {
			a.broad++
		}
		if len(fast) > 0 && correct(fast[0]) {
			a.fastFirst++
		}
		if slices.ContainsFunc(fast, correct) {
			a.found++
		} else {
			if len(fast) > 0 {
				a.wrong++
			}
			t.Logf("miss %q, wanted %v", q.Q, q.Answers)
		}
		if other := search(true, want); len(other) > 0 {
			a.withheldHits++
			t.Logf("withheld %q -> %q", q.Q, other[0].Entry.Title)
		}
	}
}

// Each limit is a rate per 48 questions, so new cases are scored too.
// Keep the ceilings independent: dropping everything must fail recall,
// while always returning the closest note must fail the negative sets.
func (a answerStats) check(t *testing.T, bar answerStats) {
	t.Helper()
	if a.positive < 48 || a.near < 48 || a.far < 12 {
		t.Fatalf("incomplete labels: %d positives, %d close negatives, %d off-topic", a.positive, a.near, a.far)
	}
	check := func(name string, errors, total, ceiling int) {
		t.Helper()
		if allowed := ceiling * total / 48; errors > allowed {
			t.Errorf("%s: %d/%d, maximum %d/%d", name, errors, total, allowed, total)
		}
	}
	check("missed at one", a.positive-a.first, a.positive, 48-bar.first)
	check("missed at five", a.positive-a.broad, a.positive, 48-bar.broad)
	check("fast missed at one", a.positive-a.fastFirst, a.positive, 48-bar.fastFirst)
	check("fast missed at five", a.positive-a.found, a.positive, 48-bar.found)
	check("fast returned only wrong notes", a.wrong, a.positive, bar.wrong)
	check("missing detail", a.nearHits, a.near, bar.nearHits)
	check("high confidence with missing detail", a.highNear, a.near, bar.highNear)
	check("answer excluded", a.withheldHits, a.positive, bar.withheldHits)
	check("off topic", a.farHits, a.far, 0)
	check("paired miss at one", a.positive-a.paired.first, a.positive, 48-bar.paired.first)
	check("paired miss at five", a.positive-a.paired.found, a.positive, 48-bar.paired.found)
	check("paired source without its answer passage", a.paired.found-a.paired.quoted, a.positive, 0)
	check("paired wrong only", a.paired.wrong, a.positive, bar.paired.wrong)
	check("paired missing detail", a.paired.near, a.near, bar.paired.near)
	check("paired excluded", a.paired.excluded, a.positive, bar.paired.excluded)
	check("paired off topic", a.paired.far, a.far, 0)
}

func TestAnswerability(t *testing.T) {
	bars := map[string]answerStats{
		"dev": {
			first: 42, broad: 47, fastFirst: 41, found: 45, wrong: 1, nearHits: 27, highNear: 19, withheldHits: 21,
			paired: lookupStats{first: 41, found: 45, wrong: 1, near: 24, excluded: 19},
		},
		"holdout": {
			first: 44, broad: 48, fastFirst: 43, found: 44, wrong: 1, nearHits: 36, highNear: 26, withheldHits: 21,
			paired: lookupStats{first: 42, found: 44, wrong: 0, near: 31, excluded: 16},
		},
	}
	seen := map[string]string{}
	for _, split := range []string{"dev", "holdout"} {
		files, err := filepath.Glob(filepath.Join("testdata", "answers", split, "*.json"))
		if err != nil || len(files) == 0 {
			t.Fatalf("missing %s datasets: %v", split, err)
		}
		sets := make([]answerSet, len(files))
		for i, path := range files {
			sets[i] = readAnswers(t, path, seen)
		}
		t.Run(split, func(t *testing.T) {
			var a answerStats
			for i, path := range files {
				a.measure(t, path, sets[i])
			}
			t.Logf("[REPORT] %s first=%d/%d broad=%d fast-first=%d fast=%d wrong-only=%d near=%d/%d (distractor=%d high=%d) off-topic=%d/%d withheld=%d/%d",
				split, a.first, a.positive, a.broad, a.fastFirst, a.found, a.wrong, a.nearHits, a.near, a.distractor, a.highNear, a.farHits, a.far, a.withheldHits, a.positive)
			t.Logf("[PAIR] %s short → paired first=%d→%d found=%d→%d quoted=%d wrong-only=%d→%d near=%d→%d off-topic=%d→%d withheld=%d→%d",
				split, a.short.first, a.paired.first, a.short.found, a.paired.found, a.paired.quoted, a.short.wrong, a.paired.wrong, a.short.near, a.paired.near, a.short.far, a.paired.far, a.short.excluded, a.paired.excluded)
			a.check(t, bars[split])
		})
	}
}
