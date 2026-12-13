package main

import (
	"slices"
	"strings"
)

// Try one spelling correction on short, plain-word discovery queries. Never
// rewrite identifiers, paths, numbers, prefixes or ambiguous spellings.
func (m *memIndex) corrected(q string, only map[string]bool) string {
	words := strings.Fields(q)
	if len(words) == 0 || len(words) > 4 {
		return q
	}
	missing := -1
	for i, w := range words {
		if !plainWord(w) {
			return q
		}
		term := stem(w)
		if stopwords[w] || len(m.postings[term]) > 0 {
			continue
		}
		if missing != -1 || len(w) < 5 || len(w) > 24 {
			return q
		}
		if j, _ := slices.BinarySearch(m.vocabulary, term); j < len(m.vocabulary) && strings.HasPrefix(m.vocabulary[j], term) {
			return q
		}
		missing = i
	}
	if missing < 0 {
		return q
	}
	match := m.correction(words[missing], only)
	if match == "" {
		return q
	}
	words[missing] = match
	return strings.Join(words, " ")
}

func plainWord(word string) bool {
	for i := range len(word) {
		if word[i] < 'a' || word[i] > 'z' {
			return false
		}
	}
	return true
}

// Look up possible edits instead of scanning the journal's vocabulary.
// Two different corrections are ambiguous. Repeated letters can produce
// the same spelling several times, so only count distinct matches.
func (m *memIndex) correction(w string, only map[string]bool) string {
	var match string
	try := func(word string) bool {
		if _, ok := m.spellings[word]; !ok || word == w {
			return true
		}
		// Ignore alternatives that only appear outside the filter.
		if only != nil && !slices.ContainsFunc(m.postings[stem(word)], func(p posting) bool {
			return only[m.ids[p.doc]]
		}) {
			return true
		}
		if match == "" {
			// Keep just the match. All other trial strings stay on the stack.
			match = strings.Clone(word)
		}
		return word == match
	}
	for i := 0; i <= len(w); i++ {
		if i < len(w) && !try(w[:i]+w[i+1:]) {
			return ""
		}
		if i+1 < len(w) && !try(w[:i]+w[i+1:i+2]+w[i:i+1]+w[i+2:]) {
			return ""
		}
		for c := 'a'; c <= 'z'; c++ {
			if !try(w[:i] + string(c) + w[i:]) {
				return ""
			}
			if i < len(w) && !try(w[:i]+string(c)+w[i+1:]) {
				return ""
			}
		}
	}
	return match
}
