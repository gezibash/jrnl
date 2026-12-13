package main

import (
	"slices"
	"strings"
)

const (
	keywordWeight = .06 // maximum contribution of normalized BM25 to a hybrid score
	kwCandidates  = 30
	vecCandidates = 30
)

type Hit struct {
	Entry       Entry    `json:"entry"`
	Score       float64  `json:"score"`
	Sim         float32  `json:"similarity,omitempty"`
	Via         []string `json:"via"`
	Confidence  string   `json:"confidence"`
	Evidence    []string `json:"evidence"`
	Snippet     string   `json:"snippet,omitempty"`
	MatchFile   string   `json:"match_file,omitempty"`
	Support     string   `json:"support,omitempty"`
	Passage     string   `json:"passage,omitempty"`
	QuestionSim *float32 `json:"question_similarity,omitempty"`
}

// Words too common to mean anything. With OR between terms, "a beeping tone"
// made every entry containing "a" a keyword hit, and that outranked the right
// one.
var stopwords = map[string]bool{
	"a": true, "an": true, "the": true, "and": true, "or": true, "of": true, "to": true,
	"in": true, "on": true, "at": true, "for": true, "with": true, "by": true, "from": true,
	"is": true, "are": true, "was": true, "were": true, "be": true, "it": true, "this": true,
	"that": true, "what": true, "why": true, "how": true, "when": true, "where": true, "who": true,
	"do": true, "does": true, "did": true, "i": true, "we": true, "you": true, "my": true, "our": true,
}

// candidate is a ranked search result before its entry is loaded.
type candidate struct {
	id                      string
	doc                     int32
	matched, titleMatches   int
	titleExact, titlePhrase bool
	linked                  bool
	confidence, gap         string
	score                   float64
	sim                     float32
	via                     []string
	vectorRank              int  // 1-based rank in the semantic shortlist
	pending                 bool // still waiting for an embedding
	exactFile               bool
	complete                bool // matches every query term
	allTerms                bool // complete, including a rare term
	specific                bool // rare indexed term or uncommon title term
}

// allowed is the IDs of the entries that match f, or nil when f has no
// conditions: what a filtered search may return.
func (s *Store) allowed(f Filter) (map[string]bool, error) {
	w, args, err := f.where()
	if err != nil || w == "1=1" {
		return nil, err
	}
	rows, err := s.db.Query(`SELECT e.id FROM entries e WHERE `+w, args...)
	if err != nil {
		return nil, err
	}
	ids, err := scanIDs(rows)
	if err != nil {
		return nil, err
	}
	only := map[string]bool{}
	for _, id := range ids {
		only[id] = true
	}
	return only, nil
}

// hits loads the entries of ranked candidates in batch, each with the passage
// of its body that has a word of q.
func (s *Store) hits(cands []candidate, q string) ([]Hit, error) {
	if len(cands) == 0 {
		return nil, nil
	}
	ids := make([]string, len(cands))
	for i, c := range cands {
		ids[i] = c.id
	}
	entries, err := s.getMany(ids)
	if err != nil {
		return nil, err
	}
	byID := make(map[string]Entry, len(entries))
	for _, e := range entries {
		byID[e.ID] = e
	}
	terms := queryTerms(q)
	if len(terms) == 1 {
		terms = append(terms, identifierTerms(q)...)
	}
	match := newMatcher(terms)
	fileQuery := fileKey(q)
	hits := make([]Hit, 0, len(entries))
	for _, c := range cands {
		e, ok := byID[c.id]
		if !ok {
			continue
		}
		var matchFile string
		best := 0
		for _, f := range e.Files {
			path := fileKey(f)
			if path == fileQuery {
				matchFile = f
				break
			}
			if strings.HasSuffix(path, "/"+fileQuery) {
				matchFile, best = f, len(terms)+1
			} else if n := match.count(f); n > best {
				matchFile, best = f, n
			}
		}
		hits = append(hits, Hit{Entry: e, Score: c.score, Sim: c.sim, Via: c.via, Confidence: c.confidence, Evidence: c.evidence(), Snippet: match.snippet(entryDetail(e)), MatchFile: matchFile})
	}
	return hits, nil
}

// A distinctive keyword can corroborate a weaker semantic match.
// Rare complete matches pass even without a useful embedding.
const (
	keywordFloor     float32 = .58
	semanticFloor    float32 = .65
	highConfidence           = "high"
	mediumConfidence         = "medium"
	lowConfidence            = "low"
)

// Confidence describes match evidence, not the probability that the note
// answers the question. Compute it before link bonuses or user overrides.
func assessMatches(cs []candidate, hasVec bool, terms int) {
	var top, eighth, tail float32
	for _, c := range cs {
		switch c.vectorRank {
		case 1:
			top = c.sim
		case 8:
			eighth = c.sim
		case vecCandidates:
			tail = c.sim
		}
	}
	// A single shared word in a cluster of similar notes is weak
	// evidence. Look for a result corroborated by two terms, or one
	// that stands out above the background for this particular query.
	anchored := tail == 0
	// Long prompts often share a couple of incidental terms with many
	// notes. If even the best result blends into the background, require
	// the same term coverage we use for a strong keyword match.
	diffuse := terms >= 12 && tail > 0 && top < .70 && top-tail < .09
	for i := range cs {
		c := &cs[i]
		c.confidence = lowConfidence
		if c.exactFile || c.allTerms || (c.complete && (!hasVec || c.pending)) {
			if c.allTerms && c.sim >= keywordFloor {
				anchored = true
			}
			c.confidence = highConfidence
			continue
		}
		if !hasVec || c.vectorRank == 0 {
			continue
		}
		if diffuse && c.matched*3 < terms {
			c.gap = "weak_coverage"
			continue
		}
		// A clear paraphrase can have no words in common. Require a
		// substantial lead over both near and distant neighbors.
		if c.vectorRank == 1 && c.matched == 0 && tail > 0 && c.sim >= .60 && c.sim-eighth >= .08 && c.sim-tail >= .10 {
			c.confidence = mediumConfidence
			anchored = true
			continue
		}
		if c.sim < semanticFloor && (!c.specific || c.sim < keywordFloor || tail > 0 && (c.sim-tail < .03 || top-tail < .06)) {
			continue
		}
		c.confidence = mediumConfidence
		if c.sim >= .72 || c.specific && c.matched >= 2 && c.matched*3 >= terms {
			c.confidence = highConfidence
		}
		if c.sim >= .67 || c.matched >= 2 || c.sim-tail >= .09 || c.specific && c.sim-tail >= .08 {
			anchored = true
		}
	}
	if !anchored {
		for i := range cs {
			if cs[i].confidence == mediumConfidence {
				cs[i].confidence = lowConfidence
			}
		}
	}
}

func (c candidate) evidence() []string {
	out := make([]string, 0, 5)
	if c.exactFile {
		out = append(out, "exact_file")
	}
	if c.complete {
		out = append(out, "all_terms")
	} else if c.matched > 0 {
		out = append(out, "partial_terms")
	}
	if c.titleExact {
		out = append(out, "exact_title")
	} else if c.titlePhrase {
		out = append(out, "title_phrase")
	} else if c.titleMatches > 0 {
		out = append(out, "title")
	}
	if c.sim > 0 {
		out = append(out, "semantic")
	}
	if c.linked {
		out = append(out, "linked_followup")
	}
	if c.gap != "" {
		out = append(out, c.gap)
	}
	return out
}

func (c candidate) vectorOnly() bool {
	return c.vectorRank > 0 && len(c.via) == 1
}

// Words and strong neighbors decide how many results to show. Let a
// paraphrase within one BM25 boost of the usual floor displace a worse
// word match, without filling empty slots with weak neighbors.
func broadMatches(cands []candidate) []candidate {
	slots := 0
	kept := cands[:0]
	for _, c := range cands {
		if !c.vectorOnly() || c.sim >= keywordFloor {
			slots++
		} else if c.sim < keywordFloor-keywordWeight {
			continue
		}
		kept = append(kept, c)
	}
	return kept[:slots]
}

func fastMatches(cands []candidate, minScore float64) []candidate {
	return slices.DeleteFunc(cands, func(c candidate) bool {
		if minScore >= 0 {
			// An explicit minimum bypasses automatic confidence rules.
			return !c.exactFile && !c.allTerms && c.sim < float32(minScore)
		}
		return c.confidence == lowConfidence
	})
}

// literalHits searches raw text, including punctuation, without loading the
// embedding model or reducing strings to tokens. SQL handles ordering and
// limiting so a literal search can reach beyond the ranking shortlists.
func (s *Store) literalHits(req query) ([]Hit, error) {
	f := req.Filter
	f.literal = req.Q
	es, err := s.List(f, req.Limit, req.Order == "oldest")
	if err != nil {
		return nil, err
	}
	hits := make([]Hit, 0, len(es))
	for _, e := range es {
		h := Hit{Entry: e, Via: []string{"literal"}, Confidence: highConfidence, Evidence: []string{"literal"}}
		for _, file := range e.Files {
			if strings.Contains(file, req.Q) {
				h.MatchFile = file
				break
			}
		}
		if before, after, ok := strings.Cut(entryDetail(e), req.Q); ok {
			left := []rune(before)
			if len(left) > 60 {
				before = "…" + string(left[len(left)-60:])
			}
			h.Snippet = before + "[" + req.Q + "]" + truncate(after, 100)
		}
		hits = append(hits, h)
	}
	return hits, nil
}

// The first line often supplies the title. Spend the preview on what
// follows it, without changing the stored body or the JSON entry.
func entryDetail(e Entry) string {
	first, rest, _ := strings.Cut(e.Body, "\n")
	if strings.TrimSpace(strings.TrimLeft(first, "# ")) == e.Title {
		return strings.TrimSpace(rest)
	}
	return e.Body
}

// Use the index tokenizer for snippets and file suggestions too, so camel
// case, acronyms and stemming work the same way in the result as in search.
type matcher struct {
	want   map[string]bool
	cache  tokenCache
	tokens []weightedTok
}

func newMatcher(terms []string) *matcher {
	m := &matcher{want: make(map[string]bool, len(terms)), cache: tokenCache{}}
	for _, t := range terms {
		m.want[t] = true
	}
	return m
}

func (m *matcher) count(path string) int {
	m.tokens = appendTokens(m.tokens[:0], path, 1, m.cache, nil)
	seen := map[string]bool{}
	for _, tok := range m.tokens {
		if m.want[tok.t] {
			seen[tok.t] = true
		}
	}
	return len(seen)
}

func snippet(body string, terms []string) string {
	return newMatcher(terms).snippet(body)
}

// Prefer the smallest passage that covers the most distinct query terms.
// A generic word in the title often precedes the actual answer by a page.
func (m *matcher) snippet(body string) string {
	if len(m.want) == 0 || body == "" {
		return ""
	}
	const window = 16
	words := strings.Fields(body)
	last := map[string]int{}
	first, end, best := 0, 0, 0
	for i, word := range words {
		m.tokens = appendTokens(m.tokens[:0], word, 1, m.cache, nil)
		found := false
		for _, tok := range m.tokens {
			if m.want[tok.t] {
				last[tok.t] = i
				found = true
			}
		}
		if !found {
			continue
		}
		if !strings.HasPrefix(word, "[") {
			words[i] = "[" + word + "]"
		}
		start := i
		for term, j := range last {
			if i-j >= window {
				delete(last, term)
			} else {
				start = min(start, j)
			}
		}
		if len(last) > best || len(last) == best && i-start < end-first {
			first, end, best = start, i, len(last)
		}
		if best == len(m.want) && first == end && i >= first+window {
			break
		}
	}
	if best == 0 {
		return ""
	}
	from := max(0, first-min(6, window-(end-first+1)))
	to := min(len(words), from+window)
	s := strings.Join(words[from:to], " ")
	if from > 0 {
		s = "…" + s
	}
	if to < len(words) {
		s += "…"
	}
	return s
}
