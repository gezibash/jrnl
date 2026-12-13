package main

import (
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strings"
)

func (c *cli) cmdSearch(args []string) error {
	fs, project := c.flags("search")
	f, limit := filterFlags(fs)
	changed := fs.Bool("changed", false, "")
	newest := fs.Bool("newest", false, "")
	oldest := fs.Bool("oldest", false, "")
	question := fs.String("question", "", "")
	fast := fs.Bool("fast", false, "")
	keyword := fs.Bool("keyword", false, "")
	literal := fs.Bool("literal", false, "")
	minScore := fs.Float64("min-score", -1, "")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	if *limit < 0 {
		return errors.New("search: --limit cannot be negative")
	}
	if math.IsNaN(*minScore) || *minScore > 1 || (*minScore < 0 && flagSet(fs, "min-score")) {
		return errors.New("--min-score must be between 0 and 1")
	}
	if (*keyword || *literal) && *minScore >= 0 {
		return errors.New("--min-score requires semantic search")
	}
	if *literal && (*keyword || *fast) {
		return errors.New("--literal cannot be combined with --keyword or --fast")
	}
	*question = strings.TrimSpace(*question)
	if flagSet(fs, "question") && (*question == "" || *literal) {
		return errors.New("search: --question needs a nonempty question and cannot be combined with --literal")
	}
	req := query{Question: *question, Keyword: *keyword, Literal: *literal, Q: strings.Join(pos, " "), Filter: *f, Limit: *limit, Fast: *fast,
		MinScore: *minScore, Me: currentSession()}
	if !req.Literal {
		req.Q = strings.TrimSpace(req.Q)
	}
	if req.Q == "" {
		req.Q = req.Question
	}
	if req.Q == "" {
		return fmt.Errorf("search: give a query")
	}
	switch {
	case *newest && *oldest:
		return fmt.Errorf("search: pick one of --newest and --oldest")
	case *newest:
		req.Order = "newest"
	case *oldest:
		req.Order = "oldest"
	}
	req.Project = *project
	if req.Project == "" {
		req.Project = detectGit().project
	}
	if err := checkProject(req.Project); err != nil {
		return err
	}
	if *changed {
		req.Filter.Changed, err = changedFiles()
		if err != nil {
			return err
		}
	}
	res, err := runSearch(req)
	if err != nil {
		return err
	}
	if c.json {
		out := map[string]any{"project": req.Project, "hits": array(res.Hits), "warnings": array(res.Warn)}
		if res.Assessment != nil {
			out["assessment"] = res.Assessment
		}
		return emit(out)
	}
	printWarnings(res.Warn)
	printHits(os.Stdout, res.Hits)
	return nil
}

// runSearch uses the same ranking with and without a resident server.
func runSearch(req query) (queryResult, error) {
	if _, err := os.Stat(filepath.Join(journalHome(), req.Project, "journal.db")); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return queryResult{}, noJournal{req.Project}
		}
		return queryResult{}, err
	}
	if err := req.Filter.pinDates(); err != nil {
		return queryResult{}, err
	}
	if req.Literal {
		s, err := Open(req.Project)
		if err != nil {
			return queryResult{}, err
		}
		defer s.Close()
		if err := req.Filter.resolve(s, req.Me, false); err != nil {
			return queryResult{}, err
		}
		hits, err := s.literalHits(req)
		return queryResult{Hits: finishHits(req, hits)}, err
	}
	if res, ok, err := serverQuery(req); err != nil || ok {
		return res, err
	}
	s, err := Open(req.Project)
	if err != nil {
		return queryResult{}, err
	}
	defer s.Close()
	embedder := localID
	if req.Keyword {
		embedder = ""
	}
	idx, err := buildMemIndex(s, embedder)
	if err != nil {
		return queryResult{}, err
	}
	return rankedQuery(s, idx, req, nil)
}

// query is one text search, as a command sends it to jrnl serve.
type query struct {
	Version, Embedder      string
	Project, Q, Question   string
	Filter                 Filter
	Limit                  int
	Order                  string // "", newest or oldest
	Fast, Keyword, Literal bool
	MinScore               float64
	Me                     string // the caller's session, for --session last
}

type queryResult struct {
	Assessment *assessment `json:"assessment,omitempty"`
	Hits       []Hit
	Warn       []string
}

func printWarnings(warns []string) {
	for _, w := range warns {
		fmt.Fprintln(os.Stderr, "jrnl: "+w)
	}
}

func localQueryVector(q string) ([]float32, error) {
	v, err := embedTexts([]string{formatQuery(q)}, false, false)
	if err != nil {
		return nil, err
	}
	return v[0], nil
}

func rankedQuery(s *Store, idx *memIndex, req query, embedQ func(string) ([]float32, error)) (queryResult, error) {
	hits, warnings, err := rankHits(s, idx, req, embedQ)
	if err != nil {
		return queryResult{}, err
	}
	result := queryResult{Warn: warnings}
	if req.Question != "" {
		result.Hits, result.Assessment = idx.assessQuestion(req, hits)
	} else {
		result.Hits = finishHits(req, hits)
	}
	return result, nil
}

// rankHits embeds the lookup locally and retrieves in-scope candidates.
func rankHits(s *Store, idx *memIndex, r query, embedQ func(string) ([]float32, error)) (hits []Hit, warns []string, err error) {
	f := r.Filter
	if err := f.resolve(s, r.Me, false); err != nil {
		return nil, nil, err
	}
	only, err := s.allowed(f)
	if err != nil || (only != nil && len(only) == 0) {
		return nil, nil, err
	}
	var qvec []float32
	var embErr error
	if !r.Keyword {
		if embedQ == nil {
			embedQ = localQueryVector
		}
		qvec, embErr = embedQ(r.Q)
		if embErr != nil && !errors.Is(embErr, errNoModel) {
			warns = append(warns, fmt.Sprintf("keyword search only: %v", embErr))
		}
	}
	cands, words := idx.searchCandidates(r, qvec, only)
	hits, err = s.hits(cands, words)
	if err != nil {
		return nil, nil, err
	}
	if words != r.Q && len(hits) > 0 {
		warns = append(warns, fmt.Sprintf("spelling correction: searched for %q", words))
		for i := range hits {
			if hits[i].Confidence == highConfidence {
				hits[i].Confidence = mediumConfidence
			}
			hits[i].Evidence = append(hits[i].Evidence, "spelling_correction")
		}
	}
	if errors.Is(embErr, errNoModel) && r.MinScore > 0 {
		warns = append(warns, "--min-score needs embeddings (run jrnl reindex once)")
	} else if len(hits) == 0 && !r.Fast && errors.Is(embErr, errNoModel) {
		warns = append(warns, "no keyword match; search by meaning is off (run `jrnl reindex` once)")
	}
	if r.Question != "" && len(hits) > 0 && len(qvec) > 0 && len(idx.vecDoc) > 0 {
		// Reuse the query vector for a question with no separate lookup.
		if r.Question != r.Q {
			qvec, err = embedQ(r.Question)
			if err != nil {
				warns = append(warns, fmt.Sprintf("question checked by words only: %v", err))
				return hits, warns, nil
			}
		}
		if err := s.questionScores(hits, idx.embedder, qvec); err != nil {
			return nil, nil, err
		}
	}
	return hits, warns, nil
}

// searchCandidates applies the same evidence rules for CLI, server and
// evaluation. Date ordering waits for the entries' timestamps in finishHits.
func (idx *memIndex) searchCandidates(r query, qvec []float32, only map[string]bool) ([]candidate, string) {
	words := r.Q
	if !r.Fast && r.Order == "" && r.MinScore < 0 {
		words = idx.corrected(r.Q, only)
	}
	cands := idx.rankLimit(words, qvec, only, r.Order, r.Limit)
	if words != r.Q {
		// A spelling guess must explain the whole query in this scope.
		// If it cannot, keep the original partial and semantic matches.
		cands = slices.DeleteFunc(cands, func(c candidate) bool { return !c.complete })
		if len(cands) == 0 {
			words = r.Q
			cands = idx.rankLimit(words, qvec, only, r.Order, r.Limit)
		}
	}
	switch {
	case r.Fast && (r.Question == "" || r.MinScore >= 0):
		// Zero widens semantic recall. Without embeddings, keep
		// requiring a complete keyword match or exact file.
		if r.MinScore == 0 && (len(qvec) == 0 || len(idx.vecDoc) == 0) {
			r.MinScore = -1
		}
		cands = fastMatches(cands, r.MinScore)
	case r.MinScore > 0:
		cands = slices.DeleteFunc(cands, func(c candidate) bool { return c.sim < float32(r.MinScore) })
	case r.MinScore < 0 && r.Order != "":
		// Date sorting discards the relevance ranking, so it needs
		// stronger semantic evidence.
		cands = slices.DeleteFunc(cands, func(c candidate) bool {
			return c.vectorOnly() && c.sim < semanticFloor
		})
	case r.MinScore < 0:
		cands = broadMatches(cands)
	}
	// A related match must not consume a result slot before evidence is checked.
	if r.Question == "" && r.Order == "" && len(cands) > r.Limit {
		cands = cands[:r.Limit]
	}
	return cands, words
}

// finishHits orders and trims ranked hits.
func finishHits(r query, hits []Hit) []Hit {
	if r.Order != "" {
		sort.SliceStable(hits, func(i, j int) bool {
			if hits[i].Entry.TS == hits[j].Entry.TS {
				if r.Order == "oldest" {
					return hits[i].Entry.ID < hits[j].Entry.ID
				}
				return hits[i].Entry.ID > hits[j].Entry.ID
			}
			if r.Order == "oldest" {
				return hits[i].Entry.TS < hits[j].Entry.TS
			}
			return hits[i].Entry.TS > hits[j].Entry.TS
		})
	}
	if len(hits) > r.Limit {
		hits = hits[:r.Limit]
	}
	for i := range hits {
		if path := r.Filter.matchedFile(hits[i].Entry.Files); path != "" {
			hits[i].MatchFile = path
		}
	}
	return hits
}

func printHits(w io.Writer, hits []Hit) {
	for _, h := range hits {
		fmt.Fprintf(w, "%s  (%s)\n", summaryLine(h.Entry), strings.Join(h.Via, "+"))
		if h.Support != "" {
			fmt.Fprintf(w, "    %s: %s\n", h.Support, oneLine(h.Passage))
		} else if h.Snippet != "" {
			fmt.Fprintf(w, "    %s\n", oneLine(h.Snippet))
		} else if detail := entryDetail(h.Entry); detail != "" {
			fmt.Fprintf(w, "    %s\n", truncate(oneLine(detail), 160))
		}
		if h.MatchFile != "" {
			fmt.Fprintf(w, "    file: %s\n", h.MatchFile)
		}
	}
}

// Resolve the worktree on the client. A long-lived server may have been
// started in another repository entirely. Git reports repository-relative,
// NUL-delimited paths even when run from a subdirectory.
func changedFiles() (map[string]bool, error) {
	out, err := exec.Command("git", "--no-optional-locks", "status", "--porcelain=v1", "-z", "--untracked-files=all", "--renames").Output()
	if err != nil {
		return nil, fmt.Errorf("--changed needs a Git working tree: git status: %w", err)
	}
	paths := map[string]bool{}
	data := string(out)
	for data != "" {
		record, rest, ok := strings.Cut(data, "\x00")
		if !ok || len(record) < 4 || record[2] != ' ' {
			return nil, errors.New("unexpected git status record")
		}
		paths[record[3:]] = true
		data = rest
		if strings.ContainsAny(record[:2], "RC") {
			old, rest, ok := strings.Cut(data, "\x00")
			if !ok {
				return nil, errors.New("missing original path in git status")
			}
			paths[old] = true
			data = rest
		}
	}
	return paths, nil
}

func (f Filter) matchedFile(files []string) string {
	if f.File != "" {
		want := fileKey(f.File)
		for _, path := range files {
			if key := fileKey(path); key == want || strings.HasSuffix(key, "/"+want) {
				return path
			}
		}
	}
	if f.Changed != nil {
		for _, path := range files {
			if f.Changed[strings.TrimPrefix(path, "./")] {
				return path
			}
		}
	}
	return ""
}
