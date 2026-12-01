package main

import "slices"

const (
	rrfK          = 60 // standard reciprocal-rank-fusion constant
	kwCandidates  = 30
	vecCandidates = 30
)

type Hit struct {
	Entry     Entry
	Score     float64
	Sim       float32  // meaning score: cosine of the vector match, 0 for keyword only
	Via       []string // "keyword", "vector"
	Snippet   string
	MatchFile string // first attached file matching query terms, if any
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
	id       string
	score    float64
	sim      float32
	via      []string
	allTerms bool // the entry has every query term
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
	var want map[string]bool
	if len(terms) > 0 {
		want = make(map[string]bool, len(terms))
		for _, t := range terms {
			want[t] = true
		}
	}
	hits := make([]Hit, 0, len(entries))
	for _, c := range cands {
		e, ok := byID[c.id]
		if !ok {
			continue
		}
		var matchFile string
		if len(want) > 0 {
			for _, f := range e.Files {
				if textMatchesTerms(f, want) {
					matchFile = f
					break
				}
			}
		}
		hits = append(hits, Hit{Entry: e, Score: c.score, Sim: c.sim, Via: c.via, Snippet: snippet(e.Body, terms), MatchFile: matchFile})
	}
	return hits, nil
}

// gate decides which fast-search candidates are shown: those with every
// query term, one of them rare (an identifier such as RetryPolicy, which
// an embedding model places poorly), those both signals found with a meaning
// score of at least both, or the vector alone with at least alone.
type gate struct{ both, alone float32 }

// bge-small-en-v1.5 ([CLS] pooling) through jrnl serve's ranking:
// dual-signal agreement (keyword+vector) uses a lower threshold (0.58) than
// vector-only matches (0.65) to keep unrelated queries out while admitting
// true hybrid matches.
var localGate = gate{0.58, 0.65}

func (g gate) keep(c candidate) bool {
	both := slices.Contains(c.via, "keyword") && slices.Contains(c.via, "vector")
	return c.allTerms || (both && c.sim >= g.both) || c.sim >= g.alone
}

// gateCut keeps the candidates that pass the gate (all of them without a
// query vector), at most limit.
func gateCut(cands []candidate, hasVec bool, g gate, limit int) []candidate {
	if hasVec {
		cands = slices.DeleteFunc(cands, func(c candidate) bool { return !g.keep(c) })
	}
	if len(cands) > limit {
		cands = cands[:limit]
	}
	return cands
}
