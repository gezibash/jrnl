package main

import (
	"database/sql"
	_ "embed"
	"slices"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	_ "modernc.org/sqlite/vec"
)

//go:embed SQLITE-VEC-LICENSE
var vectorLicense string

// Confidence measures retrieval. Support measures evidence for an explicit
// question. A strong match to the lookup words can still be only a lead.
type assessment struct {
	Status  string   `json:"status"`
	Reasons []string `json:"reasons,omitempty"`
}

// Keep the in-memory shortlist. At most one extra embedding is needed,
// even for many hits. Read only the stored vectors for those hits and
// the selected model. A missing vector is different from zero similarity.
func (s *Store) questionScores(hits []Hit, model string, vector []float32) error {
	const batchSize = 256
	for len(hits) > 0 {
		batch := hits[:min(len(hits), batchSize)]
		hits = hits[len(batch):]
		args := []any{encodeVec(vector), model, len(vector) * 4}
		byID := make(map[string]*Hit, len(batch))
		for i := range batch {
			id := batch[i].Entry.ID
			byID[id] = &batch[i]
			args = append(args, id)
		}
		rows, err := s.db.Query("SELECT entry_id, 1.0-vec_distance_cosine(vec, ?) FROM vectors WHERE embedder=? AND length(vec)=? AND entry_id IN ("+inMarks(len(batch))+")", args...)
		if err != nil {
			return err
		}
		for rows.Next() {
			var id string
			var score sql.NullFloat64
			if err := rows.Scan(&id, &score); err != nil {
				rows.Close()
				return err
			}
			if score.Valid {
				v := float32(score.Float64)
				byID[id].QuestionSim = &v
			}
		}
		if err := rows.Err(); err != nil {
			return err
		}
	}
	return nil
}

// Check the entire in-scope shortlist before the result limit. A merely
// related note must not displace the only source with supporting evidence.
func (m *memIndex) assessQuestion(req query, hits []Hit) ([]Hit, *assessment) {
	// Out-of-scope aliases cannot impose a name requirement on a
	// filtered search. Use the same input set as the passage checks.
	check := parseQuestion(req.Question, func(term string) bool {
		return slices.ContainsFunc(hits, func(h Hit) bool { return mentions(m.postings[term], m.docByID[h.Entry.ID]) })
	})
	// An interrogative such as "can" is not evidence of the subject.
	terms := queryTerms(directQuestion.ReplaceAllString(req.Question, ""))
	var anchors []string
	if req.Q != req.Question && check.need != 0 {
		anchors = queryTerms(req.Q)
	}
	cache := make(tokenCache)
	var reasons []string
	for i := range hits {
		h := &hits[i]
		// Give a distinct lookup and the full question equal weight.
		// Avoid diluting lexical and link bonuses for identical inputs.
		if req.Question != req.Q && h.QuestionSim != nil {
			h.Score = (h.Score + float64(*h.QuestionSim)) / 2
		}
		passage, reason := check.supportingPassage(h, terms, anchors, m.titleTerms[m.docByID[h.Entry.ID]], cache)
		h.Passage = passage
		if reason == "" {
			h.Support = "supported"
			continue
		}
		h.Support = "related"
		if !slices.Contains(h.Evidence, reason) {
			h.Evidence = append(h.Evidence, reason)
		}
		if !slices.Contains(reasons, reason) {
			reasons = append(reasons, reason)
		}
	}
	if req.Fast {
		hits = slices.DeleteFunc(hits, func(h Hit) bool { return h.Support != "supported" })
	}
	if req.Order == "" {
		sort.SliceStable(hits, func(i, j int) bool {
			a, b := hits[i], hits[j]
			if a.Support != b.Support {
				return a.Support == "supported"
			}
			return a.Score > b.Score
		})
	}
	if req.Limit == 0 && len(hits) > 0 {
		reasons = []string{"limit_zero"}
	}
	hits = finishHits(req, hits)
	if slices.ContainsFunc(hits, func(h Hit) bool { return h.Support == "supported" }) {
		return hits, &assessment{Status: "supported"}
	}
	if len(hits) > 0 {
		return hits, &assessment{Status: "related", Reasons: reasons}
	}
	if len(reasons) == 0 {
		reasons = []string{"no_matches"}
	}
	return hits, &assessment{Status: "insufficient", Reasons: reasons}
}

// Match a requested value in one sentence. An independent heading
// like "Linux pool" can supply the subject for a sentence below it.
// A title copied from a paragraph must not link unrelated sentences.
func (q questionCheck) supportingPassage(h *Hit, terms, anchors, title []string, cache tokenCache) (string, string) {
	body := strings.TrimSpace(h.Entry.Body)
	heading := strings.TrimSpace(h.Entry.Title)
	if first, rest, ok := strings.Cut(body, "\n"); ok && strings.TrimSpace(first) == heading && !strings.HasSuffix(heading, ".") {
		body = strings.TrimSpace(rest)
	} else if strings.HasPrefix(body, heading) {
		title = nil
		heading = ""
	}
	best, related := "", ""
	bestCount, relatedCount := -1, -1
	hasNames := false
	bestDirect := -1
	var tokens []weightedTok
	for _, text := range []string{body, heading} {
		for text != "" {
			line, rest := takePassage(text)
			text = rest
			if line == "" {
				continue
			}
			var clues factClues
			tokens = appendTokens(tokens[:0], line, 1, cache, &clues)
			contains := func(term string) bool {
				return slices.ContainsFunc(tokens, func(t weightedTok) bool { return t.t == term })
			}
			count, direct := 0, 0
			for _, term := range terms {
				if contains(term) {
					direct++
					count++
				} else if slices.Contains(title, term) {
					count++
				}
			}
			if direct > relatedCount {
				related, relatedCount = line, direct
			}
			if slices.ContainsFunc(q.names, func(name string) bool {
				return !contains(name) && !slices.Contains(title, name)
			}) {
				continue
			}
			hasNames = true
			if strings.HasSuffix(line, "?") || strings.HasSuffix(line, "？") {
				continue
			}
			if q.need != 0 && (clues&q.need == 0 || direct == 0 && line != body) {
				continue
			}
			if q.count && clues&(duration|clockTime|price) != 0 && !hasCount(line) {
				continue
			}
			if count > bestCount || count == bestCount && direct > bestDirect {
				best, bestCount, bestDirect = line, count, direct
			}
		}
	}
	if !hasNames && len(q.names) > 0 {
		return related, "missing_name"
	}
	if q.need != 0 && bestCount < 0 {
		return related, q.gap
	}
	if bestCount <= 0 {
		return related, "missing_passage"
	}

	sim := float32(0)
	if h.QuestionSim != nil {
		sim = *h.QuestionSim
	}
	matches := func(words []string) bool {
		match := newMatcher(words)
		return match.count(best) > 0 || match.count(heading) > 0
	}
	// "Reports start at 8" may share a verb with "What time do
	// backups start?" while the backup sentence supplies no time.
	if q.need != 0 && bestDirect <= 1 && relatedCount >= bestCount {
		// A stronger sentence can legitimately establish the scope
		// ("using mirrors") for a measurement in the next sentence.
		if len(anchors) > 0 && !matches(anchors) || relatedCount > bestCount && newMatcher(q.scope).count(related) == 0 {
			return related, "missing_passage"
		}
	}
	if sim < .67 || bestCount*2 >= len(terms) {
		if q.action != "" && !matches([]string{q.action}) {
			return related, "missing_action"
		}
		if len(q.scope) >= 2 && !matches(q.scope) {
			return related, "missing_scope"
		}
	}
	// Similarity alone cannot rescue a weak neighbor. Require a
	// concrete requested value in a sentence matching the question.
	// With no vectors, check coverage of the actual words below.
	if h.Confidence == lowConfidence && h.QuestionSim != nil && (sim < semanticFloor || q.need == 0 || bestDirect == 0) {
		return related, "weak_lookup"
	}
	if len(terms) >= 12 && bestCount*3 < len(terms) && sim < semanticFloor {
		return related, "weak_coverage"
	}
	if bestCount*2 < len(terms) && sim < keywordFloor {
		return related, "weak_question_match"
	}
	// A fix or qualification often follows a description of the problem.
	// Preserve that context for short notes instead of quoting only a title.
	if body != "" && utf8.RuneCountInString(body) <= 360 && (q.need == 0 || strings.Contains(body, best)) {
		return body, ""
	}
	return best, ""
}

// "Expire builds after 90 days" and "start at 02:30" say nothing
// about how many builds there are. Look for a separate count without
// splitting clock readings into two numbers.
func hasCount(line string) bool {
	words := strings.Fields(strings.ToLower(line))
	for i, w := range words {
		words[i] = strings.Trim(w, ".,!?()[]{}")
	}
	for i, w := range words {
		if w == "" || clueWords[w]&quantity == 0 && strings.IndexFunc(w, func(r rune) bool { return !unicode.IsDigit(r) }) >= 0 {
			continue
		}
		if i+1 < len(words) {
			unit := words[i+1]
			if clueWords[unit]&(duration|price) != 0 || unit == "am" || unit == "pm" || unit == "utc" {
				continue
			}
		}
		return true
	}
	return false
}

// Do not split decimal numbers, versions or file extensions.
func takePassage(s string) (string, string) {
	n := 0
	for i, r := range s {
		if n == 360 {
			return strings.TrimSpace(s[:i]), s[i:]
		}
		n++
		if r == '\n' || r == '.' || r == '!' || r == '?' {
			end := i + 1
			next, _ := utf8.DecodeRuneInString(s[end:])
			if r == '\n' || unicode.IsSpace(next) {
				return strings.TrimSpace(s[:end]), s[end:]
			}
		}
	}
	return strings.TrimSpace(s), ""
}
