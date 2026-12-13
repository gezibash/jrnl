package main

import (
	"regexp"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

// A relevant note can still lack the fact a question asks for. Keep a
// byte of clues from its title and body. File paths, tags and the entry
// timestamp must not accidentally supply a number or a duration.
type factClues uint8

const (
	quantity factClues = 1 << iota
	duration
	release
	port
	clockTime
	frequency
	price
)

var clueWords = func() map[string]factClues {
	words := make(map[string]factClues)
	add := func(kind factClues, list string) {
		for _, word := range strings.Fields(list) {
			words[word] |= kind
		}
	}
	add(quantity, `zero one two three four five six seven eight nine ten eleven twelve
		thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty
		fifty sixty seventy eighty ninety hundred thousand million billion single double
		once twice dozen half few several none no free nothing unlimited unbounded uncapped`)
	add(duration, `ms sec secs second seconds min mins minute minutes hour hours day days
		week weeks month months year years millisecond milliseconds
		hourly daily weekly monthly yearly forever indefinitely immediately until since
		whenever permanently instant`)
	add(quantity|duration, "never always depends")
	add(release, "latest stable nightly lts")
	add(port, "default dynamic ephemeral random disabled unassigned")
	add(clockTime, "noon midnight midday sunrise sunset")
	add(frequency, "every once twice hourly daily nightly weekly monthly quarterly yearly annually always never whenever manually continuously")
	add(price, "usd eur gbp yen dollar dollars cent cents euro euros penny pence free complimentary nothing")
	return words
}()

// Use whole tokens before stemming or splitting identifiers. "one"
// stems to "on", and the digits in x86 are neither a count nor a version.
func wordClue(w string) factClues {
	if len(w) > 1 && w[0] == 'v' && w[1] >= '0' && w[1] <= '9' {
		return release
	}
	i := 0
	for i < len(w) && w[i] >= '0' && w[i] <= '9' {
		i++
	}
	switch i {
	case 0:
		return clueWords[w]
	case len(w):
		if len(w) <= 5 && (len(w) < 5 || w <= "65535") {
			return quantity | release | port
		}
		return quantity | release
	}
	switch w[i:] {
	case "am", "pm", "utc":
		return quantity | clockTime
	case "usd", "eur", "gbp":
		return quantity | price
	case "ns", "us", "ms", "s", "sec", "secs", "m", "min", "mins", "h", "hr", "hrs", "d", "w", "y":
		return quantity | duration
	}
	return quantity
}

var (
	directQuestion = regexp.MustCompile(`(?i)^(?:how|what(?:['’]s)?|which|where|who|why|when|can|could|should|would|will|does|do|did|is|are|was|were|has|have|(?:at|on|in) (?:what|which))\s`)
	asksAction     = regexp.MustCompile(`(?i)^how (?:do|can|should|could) (?:we|i|you) ([a-z]+) (.+)$`)
	noCharge       = regexp.MustCompile(`(?i)^\s+(?:(?:extra|additional) )?(?:charge|cost|fee)\b`)
	perPeriod      = regexp.MustCompile(`(?i)^\s+(?:second|minute|hour|day|week|month|quarter|year)\b`)
	clockSuffix    = regexp.MustCompile(`(?i)^(?::[0-5][0-9]|[ \t]*(?:am|pm|utc))\b`)
)

// Only the title and body contribute clues. Check adjacent words and
// punctuation before tokenization drops the currency sign or colon.
func contextualClue(term, before, word, after string) factClues {
	switch term {
	case "no":
		if noCharge.MatchString(after) {
			return price
		}
	case "each", "per":
		if perPeriod.MatchString(after) {
			return frequency
		}
	}
	if word[0] < '0' || word[0] > '9' {
		return 0
	}
	r, _ := utf8.DecodeLastRuneInString(strings.TrimRight(before, " \t"))
	next, _ := utf8.DecodeRuneInString(strings.TrimLeft(after, " \t"))
	if unicode.Is(unicode.Sc, r) || unicode.Is(unicode.Sc, next) {
		return price
	}
	if (len(word) == 1 || len(word) == 2 && word <= "23") && clockSuffix.MatchString(after) {
		return clockTime
	}
	return 0
}

var requestedFacts = []struct {
	clue     factClues
	gap      string
	question *regexp.Regexp
}{
	{clockTime, "missing_clock_time", regexp.MustCompile(`(?i)^(?:at )?(?:what|which) (?:time|hour)(?: (?:of|does|do|did|is|was|are|were|should|can|will|would|must)\b|$)`)},
	{frequency, "missing_frequency", regexp.MustCompile(`(?i)^(?:how (?:often|frequently)|what (?:is the )?frequency)\b`)},
	{duration, "missing_duration", regexp.MustCompile(`(?i)^(?:how long|(?:what|which) (?:is the )?(?:delay|interval|timeout|duration))\b`)},
	{port, "missing_port", regexp.MustCompile(`(?i)^(?:(?:on|at) )?(?:what|which) (?:is the )?(?:tcp |udp )?port\b`)},
	{price, "missing_price", regexp.MustCompile(`(?i)^(?:how much (?:does|do|will|did|would|should) .*?\b(?:cost|pay|charge|spend)\b|what (?:is the )?(?:cost|price|fee)\b|what .* (?:cost|price|fee)s?$)`)},
	{quantity, "missing_quantity", regexp.MustCompile(`(?i)^(?:how (?:many|much|big|large|far|wide|deep|heavy|tall)|(?:(?:at|on|in) )?(?:what|which) (?:is the )?(?:amount|weight|number of|percentage|fraction|size|year))\b`)},
	{release, "missing_version", regexp.MustCompile(`(?i)^(?:what|which) (?:version (?:of|did|do|does|is|was|were|are|will|can|should|has|have)|(?:\w+ ){1,3}version)\b`)},
}

// In "edit drafts from the mobile app", matching drafts alone
// tells us little about the requested platform. Check only the last
// qualifier, and only for weak partial matches. Strong paraphrases
// and short topic lookups do not need this lexical support.
func questionScope(words []string) []string {
	for i := len(words) - 2; i > 0; i-- {
		switch strings.ToLower(words[i]) {
		case "for", "on", "in", "from", "with", "without", "using", "via", "into", "under", "before", "after", "during", "when", "if", "to":
			return queryTerms(strings.Join(words[i+1:], " "))
		}
	}
	return nil
}

func mentions(ps []posting, doc int32) bool {
	_, ok := slices.BinarySearchFunc(ps, doc, func(p posting, d int32) int { return int(p.doc) - int(d) })
	return ok
}

// A lookup may use different words from the question it is meant
// to answer. Keep its constraints independent of the retrieval terms.
type questionCheck struct {
	need         factClues
	count        bool
	gap, action  string
	names, scope []string
}

func parseQuestion(q string, present func(string) bool) questionCheck {
	if !directQuestion.MatchString(q) {
		return questionCheck{}
	}
	words := strings.FieldsFunc(q, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
	if strings.EqualFold(words[0], "what") && len(words) > 1 && strings.EqualFold(words[1], "s") {
		words[1] = "is"
	}
	q = strings.Join(words, " ")
	var need factClues
	var gap string
	for _, fact := range requestedFacts {
		if fact.question.MatchString(q) {
			need, gap = fact.clue, fact.gap
			break
		}
	}
	// Require explicit codes such as E041. Capitalization also suggests
	// names, except in title case. Allow acronyms (RAM vs memory) and
	// unknown camel-case aliases (iPhone vs iOS) for general questions.
	// A specific value must mention the requested name even if no
	// in-scope note does. A Linux quota cannot supply a macOS quota.
	words = words[1:]
	prose := slices.ContainsFunc(words, func(w string) bool {
		first, _ := utf8.DecodeRuneInString(w)
		return unicode.IsLower(first)
	})
	var names []string
	for _, w := range words {
		if len(w) < 3 {
			continue
		}
		first, _ := utf8.DecodeRuneInString(w)
		if !unicode.IsLetter(first) {
			continue
		}
		lower := strings.ToLower(w)
		code := strings.IndexFunc(w, unicode.IsDigit) >= 0
		if !code && (!prose || stopwords[lower] || lower == w || strings.ToUpper(w) == w) {
			continue
		}
		term := stem(lower)
		if need != 0 || code || unicode.IsUpper(first) || present(term) {
			names = append(names, term)
		}
	}
	scope := questionScope(words)
	var action string
	// A short request like "restore backups" can be answered entirely
	// by synonyms. Require a verb only for a more specific object.
	if match := asksAction.FindStringSubmatch(q); match != nil && len(queryTerms(match[2])) >= 2 {
		switch verb := strings.ToLower(match[1]); verb {
		case "get", "make", "see", "find", "use":
		default:
			action = stem(verb)
		}
	}
	// "How many builds?" asks for a count, "How many days?" a duration.
	count := need == quantity && len(words) > 1 && strings.EqualFold(words[0], "many") && clueWords[strings.ToLower(words[1])]&duration == 0
	return questionCheck{need: need, gap: gap, action: action, names: names, scope: scope, count: count}
}

// Lower confidence before the fast filter and result limit. Ordinary
// discovery keeps the same order and exposes the gap in JSON evidence.
func (m *memIndex) checkQuestion(q string, cs []candidate, allow []bool) {
	if len(cs) == 0 {
		return
	}
	check := parseQuestion(q, func(term string) bool { return hasPosting(m.postings[term], allow) })
	if check.need == 0 && len(check.names) == 0 && len(check.scope) == 0 && check.action == "" {
		return
	}
	for i := range cs {
		c := &cs[i]
		if c.exactFile {
			continue
		}
		if check.need != 0 && m.clues[c.doc]&check.need == 0 {
			c.gap = check.gap
		}
		for _, name := range check.names {
			if !mentions(m.postings[name], c.doc) {
				c.gap = "missing_name"
				break
			}
		}
		if c.gap == "" && !c.complete && c.matched > 0 && c.vectorRank > 0 && c.sim < .67 {
			switch {
			case check.action != "" && !mentions(m.postings[check.action], c.doc):
				c.gap = "missing_action"
			case len(check.scope) >= 2 || len(check.scope) == 1 && c.matched == 1 && c.sim < semanticFloor:
				if !slices.ContainsFunc(check.scope, func(term string) bool { return mentions(m.postings[term], c.doc) }) {
					c.gap = "missing_scope"
				}
			}
		}
		if c.gap != "" {
			c.confidence = lowConfidence
		}
	}
}
