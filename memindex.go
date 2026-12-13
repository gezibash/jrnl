package main

import (
	"database/sql"
	"encoding/binary"
	"math"
	"regexp"
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

// memIndex is everything jrnl searches, in memory: an inverted index of each
// entry's words for BM25F, and the int8-quantized vectors stored for its text.
type memIndex struct {
	ids        []string
	docByID    map[string]int32
	titleLower []string   // lowercased title per doc, for phrase matching
	titleTerms [][]string // distinct indexed terms per title
	clues      []factClues
	ts         []string // when each entry happened, for --newest and --oldest
	postings   map[string][]posting
	spellings  map[string]struct{} // original words before stemming
	vocabulary []string            // sorted terms for prefix lookup
	fileDocs   map[string][]int32  // repository path and basename
	docLen     []int32
	norm       []float32 // BM25's length factor per entry: k1*(1-b+b*len/avg)
	totalLen   int64
	maxRowid   int64             // entries' last rowid, to add new entries alone
	deletedGen int64             // meta.deleted_gen when built, to spot deletes in O(1)
	linksGen   int64             // meta.links_gen when links were synced
	superseded []bool            // doc has an incoming supersedes link
	followups  map[int32][]int32 // note -> entries explicitly citing it with --link

	// Vectors made by embedder, at most one per entry: row i belongs to
	// entry vecDoc[i] and is vecs[i*dim:(i+1)*dim] times scale[i]. int8
	// keeps a quarter of float32's memory; cosine moves < 0.01.
	// docVec[doc] gives the vector row index, or -1 if unembedded.
	embedder string
	dim      int
	vecs     []int8
	scale    []float32
	vecDoc   []int32
	docVec   []int32
	has      []bool // entry has a vector; one without waits for backfill
}

const bm25k1, bm25b = 1.2, 0.75

// rareShare: a term in at most this share of entries is rare enough that
// matching every query term counts on its own.
var rareShare = 0.03

type posting struct {
	doc int32
	tf  int32
}

type rankScratch struct {
	scores    []float32
	matched   []uint16
	specific  []bool
	sims      []float32
	allow     []bool
	allowDocs []int32
	prefSeen  []uint16
}

var rankPool = sync.Pool{New: func() any { return &rankScratch{} }}

// buildMemIndex indexes every entry's searchable text (title, body, tags,
// files) and loads the vectors embedder stored for them.
func buildMemIndex(s *Store, embedder string) (*memIndex, error) {
	var gen int64
	if err := s.db.QueryRow(`SELECT v FROM meta WHERE k = 'deleted_gen'`).Scan(&gen); err != nil {
		return nil, err
	}
	m := &memIndex{
		docByID:    map[string]int32{},
		postings:   map[string][]posting{},
		spellings:  map[string]struct{}{},
		fileDocs:   map[string][]int32{},
		embedder:   embedder,
		deletedGen: gen,
		linksGen:   -1,
	}
	return m, m.addSince(s)
}

// A link edit or completed embedding can change search results even when
// no new entries were written.
func (m *memIndex) addSince(s *Store) error {
	// Read the generation before indexing entries. If a linked entry
	// commits during the scan, the next refresh must still see the edit.
	var gen int64
	if err := s.db.QueryRow(`SELECT v FROM meta WHERE k = 'links_gen'`).Scan(&gen); err != nil {
		return err
	}
	if err := m.indexNewEntries(s); err != nil {
		return err
	}
	if gen != m.linksGen {
		if err := m.syncLinks(s); err != nil {
			return err
		}
		m.linksGen = gen
	}
	return m.loadVecs(s)
}

func (m *memIndex) indexNewEntries(s *Store) error {
	cold := len(m.ids) == 0
	rows, err := s.db.Query(`SELECT rowid, id, title, body, ts FROM entries WHERE rowid > ? ORDER BY rowid`, m.maxRowid)
	if err != nil {
		return err
	}
	var ids, titles, bodies, tss []string
	for rows.Next() {
		var id, title, body, ts string
		if err := rows.Scan(&m.maxRowid, &id, &title, &body, &ts); err != nil {
			rows.Close()
			return err
		}
		ids = append(ids, id)
		titles = append(titles, title)
		bodies = append(bodies, body)
		tss = append(tss, ts)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return err
	}
	nNew := len(ids)
	if nNew == 0 {
		return nil
	}

	baseDoc := int32(len(m.ids))
	if cold {
		m.docByID = make(map[string]int32, nNew)
	}
	m.ids = append(m.ids, ids...)
	m.titleLower = slices.Grow(m.titleLower, nNew)
	for _, t := range titles {
		m.titleLower = append(m.titleLower, strings.ToLower(t))
	}
	m.ts = append(m.ts, tss...)
	m.has = append(m.has, make([]bool, nNew)...)
	m.superseded = append(m.superseded, make([]bool, nNew)...)
	docVecStart := len(m.docVec)
	m.docVec = append(m.docVec, make([]int32, nNew)...)
	for i := docVecStart; i < len(m.docVec); i++ {
		m.docVec[i] = -1
	}
	for i, id := range ids {
		m.docByID[id] = baseDoc + int32(i)
	}

	docTags, err := m.loadFieldRows(s, `tags`, `tag`, cold, baseDoc, ids, nNew)
	if err != nil {
		return err
	}
	docFiles, err := m.loadFieldRows(s, `files`, `path`, cold, baseDoc, ids, nNew)
	if err != nil {
		return err
	}

	m.clues = append(m.clues, make([]factClues, nNew)...)
	m.titleTerms = append(m.titleTerms, make([][]string, nNew)...)
	docs := make([]docTerms, nNew)
	var spellingMu sync.Mutex
	parallel(nNew, 256, func(lo, hi int) {
		cache := make(tokenCache, 512)
		buf := make([]weightedTok, 0, 256)
		for i := lo; i < hi; i++ {
			buf = buf[:0]
			tw := int32(3)
			if strings.HasPrefix(bodies[i], titles[i]) {
				tw = 2 // avoid 4x counting words already in line 1 of body
			}
			clues := &m.clues[int(baseDoc)+i]
			buf = appendTokens(buf, titles[i], tw, cache, clues)
			// Use the same identifier splitting and stemming for title
			// evidence as for the rest of the index.
			title := make([]string, 0, len(buf))
			for _, tok := range buf {
				if !slices.Contains(title, tok.t) {
					title = append(title, tok.t)
				}
			}
			m.titleTerms[int(baseDoc)+i] = title
			buf = appendTokens(buf, bodies[i], 1, cache, clues)
			for _, tag := range docTags[i] {
				buf = appendTokens(buf, tag, 3, cache, nil)
			}
			for _, path := range docFiles[i] {
				buf = appendTokens(buf, path, 2, cache, nil)
			}
			docs[i] = packWeightedTerms(buf)
		}
		spellingMu.Lock()
		for word := range cache {
			if len(word) >= 4 && len(word) <= 25 && plainWord(word) && !stopwords[word] {
				m.spellings[word] = struct{}{}
			}
		}
		spellingMu.Unlock()
	})

	oldTerms := len(m.vocabulary)
	m.docLen = slices.Grow(m.docLen, nNew)
	for i, d := range docs {
		doc := baseDoc + int32(i)
		for j, t := range d.terms {
			ps := m.postings[t]
			if len(ps) == 0 {
				m.vocabulary = append(m.vocabulary, t)
			}
			m.postings[t] = append(ps, posting{doc, d.tf[j]})
		}
		for _, path := range docFiles[i] {
			key := fileKey(path)
			m.addFileDoc(key, doc)
			if slash := strings.LastIndexByte(key, '/'); slash >= 0 {
				m.addFileDoc(key[slash+1:], doc)
			}
		}
		m.docLen = append(m.docLen, d.n)
		m.totalLen += int64(d.n)
	}
	if len(m.vocabulary) != oldTerms {
		slices.Sort(m.vocabulary)
	}
	avg := float64(m.totalLen) / float64(len(m.ids))
	if cap(m.norm) < len(m.ids) {
		m.norm = make([]float32, len(m.ids))
	} else {
		m.norm = m.norm[:len(m.ids)]
	}
	for i, n := range m.docLen {
		m.norm[i] = float32(bm25k1 * (1 - bm25b + bm25b*float64(n)/avg))
	}
	return nil
}

func (m *memIndex) loadFieldRows(s *Store, table, col string, cold bool, baseDoc int32, ids []string, nNew int) ([][]string, error) {
	out := make([][]string, nNew)
	if cold {
		rows, err := s.db.Query(`SELECT entry_id, ` + col + ` FROM ` + table)
		if err != nil {
			return nil, err
		}
		defer rows.Close()
		for rows.Next() {
			var id, val string
			if err := rows.Scan(&id, &val); err != nil {
				return nil, err
			}
			if doc, ok := m.docByID[id]; ok {
				out[doc] = append(out[doc], val)
			}
		}
		return out, rows.Err()
	}
	for start := 0; start < nNew; start += 500 {
		batch := ids[start:min(start+500, nNew)]
		rows, err := s.db.Query(`SELECT entry_id, `+col+` FROM `+table+` WHERE entry_id IN (`+inMarks(len(batch))+`)`, anyStrings(batch)...)
		if err != nil {
			return nil, err
		}
		for rows.Next() {
			var id, val string
			if err := rows.Scan(&id, &val); err != nil {
				rows.Close()
				return nil, err
			}
			if doc, ok := m.docByID[id]; ok && doc >= baseDoc {
				out[doc-baseDoc] = append(out[doc-baseDoc], val)
			}
		}
		if err := rows.Err(); err != nil {
			rows.Close()
			return nil, err
		}
		rows.Close()
	}
	return out, nil
}

// syncLinks loads both kinds of ranking evidence from one SQLite snapshot.
// Closing links are historical after a reopen. Context checks those against
// the live task instead of counting them as endorsements.
func (m *memIndex) syncLinks(s *Store) error {
	clear(m.superseded)
	m.followups = make(map[int32][]int32)
	rows, err := s.db.Query(`SELECT src, dst, type FROM links WHERE type IN ('supersedes','relates')`)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var src, dst, kind string
		if err := rows.Scan(&src, &dst, &kind); err != nil {
			return err
		}
		from, srcOK := m.docByID[src]
		to, dstOK := m.docByID[dst]
		if !srcOK || !dstOK || from == to {
			continue
		}
		if kind == "supersedes" {
			m.superseded[to] = true
		} else {
			m.followups[to] = append(m.followups[to], from)
		}
	}
	return rows.Err()
}

// loadVecs reads stored vectors for entries that have none yet. On a cold
// build it scans all vectors in one query; on incremental updates it fetches
// only the missing entry IDs by primary key.
func (m *memIndex) loadVecs(s *Store) error {
	if m.embedder == "" {
		return nil // standalone --keyword search
	}
	var want []string
	for doc, ok := range m.has {
		if !ok {
			want = append(want, m.ids[doc])
		}
	}
	if len(want) == 0 {
		return nil
	}
	if len(want) == len(m.ids) {
		rows, err := s.db.Query(`SELECT entry_id, vec FROM vectors WHERE embedder = ?`, m.embedder)
		if err != nil {
			return err
		}
		return m.scanVecs(rows, len(want))
	}
	for start := 0; start < len(want); start += 500 {
		batch := want[start:min(start+500, len(want))]
		args := make([]any, 0, len(batch)+1)
		args = append(args, m.embedder)
		for _, id := range batch {
			args = append(args, id)
		}
		rows, err := s.db.Query(`SELECT entry_id, vec FROM vectors WHERE embedder = ? AND entry_id IN (`+inMarks(len(batch))+`)`, args...)
		if err != nil {
			return err
		}
		if err := m.scanVecs(rows, len(batch)); err != nil {
			return err
		}
	}
	return nil
}

func (m *memIndex) scanVecs(rows *sql.Rows, hint int) error {
	defer rows.Close()
	grown := false
	for rows.Next() {
		var id string
		var blob sql.RawBytes
		if err := rows.Scan(&id, &blob); err != nil {
			return err
		}
		doc, ok := m.docByID[id]
		if !ok || m.has[doc] {
			continue
		}
		dim := len(blob) / 4
		if dim == 0 || len(blob)%4 != 0 {
			continue
		}
		if m.dim == 0 {
			m.dim = dim
		}
		if dim != m.dim {
			continue
		}
		if !grown {
			m.vecs = slices.Grow(m.vecs, hint*m.dim)
			m.scale = slices.Grow(m.scale, hint)
			m.vecDoc = slices.Grow(m.vecDoc, hint)
			grown = true
		}
		m.vecs, m.scale = appendInt8Bytes(m.vecs, m.scale, blob)
		m.docVec[doc] = int32(len(m.vecDoc))
		m.vecDoc = append(m.vecDoc, doc)
		m.has[doc] = true
	}
	return rows.Err()
}

// missing counts the entries with no vector yet.
func (m *memIndex) missing() int {
	n := 0
	for _, ok := range m.has {
		if !ok {
			n++
		}
	}
	return n
}

// docTerms are an entry's distinct terms with their weighted counts, and its length.
type docTerms struct {
	terms []string
	tf    []int32
	n     int32
}

type weightedTok struct {
	t string
	w int32
}

// packWeightedTerms sorts buf by term in place, sums field weights per distinct
// term, and records the unweighted token count in n.
func packWeightedTerms(buf []weightedTok) docTerms {
	d := docTerms{n: int32(len(buf))}
	if len(buf) == 0 {
		return d
	}
	slices.SortFunc(buf, func(a, b weightedTok) int { return strings.Compare(a.t, b.t) })
	uniq := 1
	for i := 1; i < len(buf); i++ {
		if buf[i].t != buf[i-1].t {
			uniq++
		}
	}
	d.terms = make([]string, 0, uniq)
	d.tf = make([]int32, 0, uniq)
	for i := 0; i < len(buf); {
		sum := buf[i].w
		j := i + 1
		for j < len(buf) && buf[j].t == buf[i].t {
			sum += buf[j].w
			j++
		}
		d.terms = append(d.terms, buf[i].t)
		d.tf = append(d.tf, sum)
		i = j
	}
	return d
}

// parallel runs fn(lo, hi) over [0, n) split into chunks of at least grain.
func parallel(n, grain int, fn func(lo, hi int)) {
	parts := min(runtime.GOMAXPROCS(0), max(1, n/grain))
	if parts == 1 {
		fn(0, n)
		return
	}
	var wg sync.WaitGroup
	for p := range parts {
		lo, hi := p*n/parts, (p+1)*n/parts
		wg.Add(1)
		go func() {
			defer wg.Done()
			fn(lo, hi)
		}()
	}
	wg.Wait()
}

// current reports whether no entry has been deleted since the index was built
// (entries are immutable once inserted).
func (m *memIndex) current(s *Store) (bool, error) {
	var gen int64
	if err := s.db.QueryRow(`SELECT v FROM meta WHERE k = 'deleted_gen'`).Scan(&gen); err != nil {
		return false, err
	}
	return gen == m.deletedGen, nil
}

// appendTokens extracts lowercased, Porter-stemmed runs of letters and digits
// from text into dst with the given field weight, also indexing camelCase and
// digit-boundary sub-tokens for ASCII identifiers.
func appendTokens(dst []weightedTok, text string, weight int32, cache tokenCache, clues *factClues) []weightedTok {
	var low [64]byte
	for i := 0; i < len(text); {
		c := text[i]
		if c < utf8.RuneSelf {
			if !isASCIIWord(c) {
				i++
				continue
			}
			start := i
			asciiOnly := true
			for i < len(text) {
				b := text[i]
				if b < utf8.RuneSelf {
					if !isASCIIWord(b) {
						break
					}
					i++
				} else {
					r, sz := utf8.DecodeRuneInString(text[i:])
					if !unicode.IsLetter(r) && !unicode.IsDigit(r) {
						break
					}
					asciiOnly = false
					i += sz
				}
			}
			word := text[start:i]
			full := stemCached(word, asciiOnly, &low, cache)
			dst = append(dst, weightedTok{full.term, weight})
			if clues != nil {
				*clues |= full.clues | contextualClue(full.term, text[:start], word, text[i:])
			}
			if asciiOnly {
				dst = appendSubTokens(dst, word, full.term, weight, &low, cache)
			}
			continue
		}
		r, sz := utf8.DecodeRuneInString(text[i:])
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) {
			i += sz
			continue
		}
		start := i
		i += sz
		for i < len(text) {
			if text[i] < utf8.RuneSelf {
				if !isASCIIWord(text[i]) {
					break
				}
				i++
			} else {
				r, sz := utf8.DecodeRuneInString(text[i:])
				if !unicode.IsLetter(r) && !unicode.IsDigit(r) {
					break
				}
				i += sz
			}
		}
		dst = append(dst, weightedTok{stemCached(text[start:i], false, &low, cache).term, weight})
	}
	return dst
}

// appendSubTokens splits ASCII identifiers at camelCase, acronym (HTTPServer ->
// HTTP + Server), and letter/digit boundaries so multi-word queries match
// code identifiers without splitting queries.
func appendSubTokens(dst []weightedTok, word, full string, weight int32, low *[64]byte, cache tokenCache) []weightedTok {
	forEachSubSplit(word, func(seg string) {
		if len(seg) < 2 {
			return
		}
		t := stemCached(seg, true, low, cache).term
		if t == full || stopwords[t] {
			return
		}
		dst = append(dst, weightedTok{t, weight})
	})
	return dst
}

// forEachSubSplit calls fn with each camelCase, acronym, or digit-boundary
// segment of an ASCII word when at least one internal boundary exists.
func forEachSubSplit(word string, fn func(seg string)) {
	if len(word) < 3 {
		return
	}
	isUpper := func(b byte) bool { return b >= 'A' && b <= 'Z' }
	isLower := func(b byte) bool { return b >= 'a' && b <= 'z' }
	isDigit := func(b byte) bool { return b >= '0' && b <= '9' }
	start := 0
	emitted := false
	for i := 1; i < len(word); i++ {
		prev, cur := word[i-1], word[i]
		split := (isLower(prev) && isUpper(cur)) ||
			(isDigit(prev) != isDigit(cur)) ||
			(isUpper(prev) && isUpper(cur) && i+1 < len(word) && isLower(word[i+1]))
		if split {
			emitted = true
			fn(word[start:i])
			start = i
		}
	}
	if emitted {
		fn(word[start:])
	}
}

func isASCIIWord(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

// Each worker only has to stem and classify a distinct word once.
type tokenCache map[string]indexedToken

type indexedToken struct {
	term  string
	clues factClues
}

func stemCached(w string, asciiOnly bool, low *[64]byte, cache tokenCache) indexedToken {
	var raw string
	if asciiOnly && len(w) <= len(low) {
		n := len(w)
		for i := range n {
			b := w[i]
			if b >= 'A' && b <= 'Z' {
				b += 'a' - 'A'
			}
			low[i] = b
		}
		if t, ok := cache[string(low[:n])]; ok {
			return t
		}
		raw = string(low[:n])
	} else {
		raw = strings.ToLower(w)
		if t, ok := cache[raw]; ok {
			return t
		}
	}
	t := indexedToken{stem(raw), wordClue(raw)}
	cache[raw] = t
	return t
}

// queryTerms are the distinct terms of q, without stopwords.
func queryTerms(q string) []string {
	var terms []string
	seen := map[string]bool{}
	start := -1
	add := func(w string) {
		lw := strings.ToLower(w)
		if stopwords[lw] {
			return
		}
		t := stem(lw)
		if !seen[t] {
			seen[t] = true
			terms = append(terms, t)
		}
	}
	for i, r := range q {
		word := unicode.IsLetter(r) || unicode.IsDigit(r)
		if word && start < 0 {
			start = i
		}
		if !word && start >= 0 {
			add(q[start:i])
			start = -1
		}
	}
	if start >= 0 {
		add(q[start:])
	}
	return terms
}

// Accept locations copied from compilers, editors and source links.
// Literal search bypasses normalization and still searches the raw text.
var lineSuffix = regexp.MustCompile(`(:[0-9]+(:[0-9]+)?|#L[0-9]+(-L?[0-9]+)?)$`)

func fileReference(q string) string {
	q = strings.TrimPrefix(strings.TrimSpace(q), "./")
	if strings.ContainsAny(q, ":#") {
		q = lineSuffix.ReplaceAllString(q, "")
	}
	return q
}

func fileKey(q string) string { return strings.ToLower(fileReference(q)) }

func (m *memIndex) addFileDoc(key string, doc int32) {
	docs := m.fileDocs[key]
	if key != "" && (len(docs) == 0 || docs[len(docs)-1] != doc) {
		m.fileDocs[key] = append(docs, doc)
	}
}

// For a pasted identifier with no whole-word match, try the words in it.
// Keep exact identifiers intact when present (HTTPServer is more specific
// than the union of every HTTP entry and every server entry).
func identifierTerms(q string) []string {
	for i := range len(q) {
		if !isASCIIWord(q[i]) {
			return nil
		}
	}
	var parts []string
	forEachSubSplit(q, func(seg string) {
		if len(seg) < 2 {
			return
		}
		w := strings.ToLower(seg)
		if t := stem(w); !stopwords[w] && !slices.Contains(parts, t) {
			parts = append(parts, t)
		}
	})
	if len(parts) < 2 {
		return nil
	}
	return parts
}

func (sc *rankScratch) reset(nDocs int) {
	if cap(sc.scores) < nDocs {
		sc.scores = make([]float32, nDocs)
		sc.matched = make([]uint16, nDocs)
		sc.specific = make([]bool, nDocs)
		sc.sims = make([]float32, nDocs)
		sc.allow = make([]bool, nDocs)
		sc.prefSeen = make([]uint16, nDocs)
	} else {
		sc.scores = sc.scores[:nDocs]
		sc.matched = sc.matched[:nDocs]
		sc.specific = sc.specific[:nDocs]
		clear(sc.specific)
		sc.sims = sc.sims[:nDocs]
		sc.allow = sc.allow[:nDocs]
		sc.prefSeen = sc.prefSeen[:nDocs]
		clear(sc.scores)
		clear(sc.matched)
	}
}

func hasPosting(ps []posting, allow []bool) bool {
	if allow == nil {
		return len(ps) > 0
	}
	return slices.ContainsFunc(ps, func(p posting) bool { return allow[p.doc] })
}

// scoreWords fills per-document BM25 scores and counts distinct terms.
// Prefix completions contribute to score individually, but can satisfy
// their query term only once per document.
func (m *memIndex) scoreWords(q string, allow []bool, sc *rankScratch) (terms, uncommon []string, rare bool) {
	terms = queryTerms(q)
	if len(terms) == 1 && !hasPosting(m.postings[terms[0]], allow) {
		if split := identifierTerms(q); len(split) > 0 {
			terms = split
		}
	}
	n := float64(len(m.ids))
	rareDF := max(1, rareShare*n)
	score := func(ps []posting, weight float32, stamp uint16) {
		df := float64(len(ps))
		idf := float32(math.Log((n-df+0.5)/(df+0.5) + 1))
		w := weight * idf * (bm25k1 + 1)
		for _, p := range ps {
			if allow != nil && !allow[p.doc] {
				continue
			}
			tf := float32(p.tf)
			sc.scores[p.doc] += w * tf / (tf + m.norm[p.doc])
			if stamp == 0 {
				if df <= rareDF {
					sc.specific[p.doc] = true
				}
			} else {
				if sc.prefSeen[p.doc] == stamp {
					continue
				}
				sc.prefSeen[p.doc] = stamp
			}
			sc.matched[p.doc]++
		}
	}
	prefCleared := false
	for ti, t := range terms {
		ps := m.postings[t]
		if hasPosting(ps, allow) {
			if float64(len(ps)) <= rareDF {
				rare = true
			} else if len(ps) <= len(m.ids)/8 {
				uncommon = append(uncommon, t)
			}
			score(ps, 1, 0)
			continue
		}
		if len(t) < 4 {
			continue
		}
		if !prefCleared {
			clear(sc.prefSeen)
			prefCleared = true
		}
		start, _ := slices.BinarySearch(m.vocabulary, t)
		totalDF := 0
		for _, k := range m.vocabulary[start:] {
			if !strings.HasPrefix(k, t) {
				break
			}
			pps := m.postings[k]
			totalDF += len(pps)
			score(pps, 0.7, uint16(ti+1))
		}
		if totalDF > 0 && float64(totalDF) <= rareDF {
			rare = true
		}
	}
	return terms, uncommon, rare
}

// nearest fills cosine similarities for the current scope. With a sparse
// filter no other scores are touched, so the heap must use that scope too.
func (m *memIndex) nearest(qvec, sims []float32, allow []bool, allowDocs []int32, limit int) []int32 {
	if len(qvec) != m.dim || len(m.vecDoc) == 0 {
		return nil
	}
	if allow == nil || len(allowDocs) >= len(m.vecDoc)/4 {
		clear(sims)
		m.similaritiesInto(sims, qvec, allow)
		return topK(sims, limit)
	}
	var buf [512]int8
	q8, scale := quantizeQuery(buf[:0], qvec)
	for _, doc := range allowDocs {
		sims[doc] = 0
		if row := m.docVec[doc]; row >= 0 {
			i := int(row) * m.dim
			sims[doc] = scale * m.scale[row] * float32(dot8(q8, m.vecs[i:i+m.dim]))
		}
	}
	return topKDocs(sims, allowDocs, limit)
}

// rank combines BM25, cosine similarity and explicit follow-up links.
// It returns every candidate, best first, without loading any entry.
// qvec may be nil: then only keywords are used. only, when not nil, holds
// the entries a filter allows.
//
// order "newest" or "oldest" is for "the latest on X" and "when did X first
// happen": keyword candidates are then taken in date order, with all terms
// required if any entry has them all.
func (m *memIndex) rank(q string, qvec []float32, only map[string]bool, order string) []candidate {
	return m.rankLimit(q, qvec, only, order, kwCandidates)
}

// A larger result request may need more than the usual fusion shortlists.
// Never allocate based on an untrusted --limit before bounding it to the
// size of the journal.
func (m *memIndex) rankLimit(q string, qvec []float32, only map[string]bool, order string, limit int) []candidate {
	nDocs := len(m.ids)
	if nDocs == 0 || (only != nil && len(only) == 0) {
		return nil
	}

	sc := rankPool.Get().(*rankScratch)
	defer rankPool.Put(sc)
	sc.reset(nDocs)

	var allow []bool
	var allowDocs []int32
	if only != nil {
		allow = sc.allow
		clear(allow)
		allowDocs = sc.allowDocs[:0]
		for id := range only {
			if doc, ok := m.docByID[id]; ok {
				if !allow[doc] {
					allow[doc] = true
					allowDocs = append(allowDocs, doc)
				}
			}
		}
		if len(allowDocs) < nDocs/4 || len(allowDocs) < len(m.vecDoc)/4 {
			slices.Sort(allowDocs)
		}
		sc.allowDocs = allowDocs
		if len(allowDocs) == 0 {
			return nil
		}
	}

	if only != nil {
		limit = min(limit, len(allowDocs))
	}
	words := min(nDocs, max(kwCandidates, limit))
	vectors := min(nDocs, max(vecCandidates, limit))
	capacity := min(nDocs, words+vectors)
	cands := make([]candidate, 0, capacity)
	candDocs := make([]int32, 0, capacity)
	// Linear lookup wins for short lists. Avoid quadratic merging when
	// exporting hundreds of matches from different sources.
	var positions map[int32]int
	if words > kwCandidates {
		positions = make(map[int32]int, capacity)
	}
	get := func(doc int32) int {
		if positions != nil {
			if i, found := positions[doc]; found {
				return i
			}
			positions[doc] = len(cands)
		} else if i := slices.Index(candDocs, doc); i >= 0 {
			return i
		}
		candDocs = append(candDocs, doc)
		cands = append(cands, candidate{id: m.ids[doc], doc: doc})
		return len(cands) - 1
	}

	terms, uncommon, rare := m.scoreWords(q, allow, sc)
	var bestBM float32
	if len(terms) > 0 {
		scores, matched := sc.scores, sc.matched
		var top []int32
		if order == "" {
			if allow != nil && len(allowDocs) < nDocs/4 {
				top = topKDocs(scores, allowDocs, words)
			} else {
				top = topK(scores, words)
			}
		} else {
			top = m.byDate(matched, len(terms), order == "oldest", allowDocs, words)
		}
		for _, doc := range top {
			ci := get(doc)
			cands[ci].via = append(cands[ci].via, "keyword")
			bestBM = max(bestBM, scores[doc])
		}
	}

	// A filename is explicit evidence, even if common tokens like "go"
	// displaced its attachment from the BM25 shortlist. Prefer recent
	// attachments when many entries mention the same file.
	if docs := m.fileDocs[fileKey(q)]; len(docs) > 0 {
		selected := make([]int32, 0, len(docs))
		for _, doc := range docs {
			if allow == nil || allow[doc] {
				selected = append(selected, doc)
			}
		}
		for _, doc := range m.datedDocs(selected, order == "oldest", words) {
			ci := get(doc)
			// File matches are lexical. Keep the established keyword/vector
			// output and report the matched path separately in MatchFile.
			if len(cands[ci].via) == 0 {
				cands[ci].via = []string{"keyword"}
			}
			cands[ci].exactFile = true
		}
	}

	nearest := m.nearest(qvec, sc.sims, allow, allowDocs, vectors)
	for rank, doc := range nearest {
		ci := get(doc)
		cands[ci].via = append(cands[ci].via, "vector")
		cands[ci].vectorRank = rank + 1
	}

	phrase := strings.ToLower(strings.TrimSpace(q))
	for i := range cands {
		c := &cands[i]
		doc := c.doc
		c.matched = int(sc.matched[doc])
		c.complete = len(terms) > 0 && c.matched == len(terms)
		c.allTerms = rare && c.complete
		c.pending = !m.has[doc]
		c.specific = sc.specific[doc]
		if bestBM > 0 {
			c.score = float64(sc.scores[doc] / bestBM)
		}
		if len(nearest) > 0 {
			// Normalize BM25 against the best in-scope document. A word
			// match can settle a close call without eclipsing a much
			// stronger semantic result. Pending notes have no cosine yet.
			c.score *= keywordWeight
			if c.pending {
				c.score += float64(keywordFloor)
			} else {
				// A keyword hit need not be a top vector neighbor. Its
				// measured cosine still counts for --min-score and JSON.
				c.sim = sc.sims[doc]
				c.score += float64(c.sim)
			}
		}
		if c.matched > 0 {
			c.scoreTitle(m.titleLower[doc], phrase, m.titleTerms[doc], terms, uncommon)
		}
		if c.allTerms {
			c.score += .05
		}
		if c.exactFile {
			c.score += 2
		}
		if m.superseded[doc] {
			c.score *= .65
		}
	}
	assessMatches(cands, len(nearest) > 0, len(terms))
	m.checkQuestion(q, cands, allow)
	sortCandidates(cands)
	if order == "" {
		m.rankFollowups(cands)
	}
	return cands
}

// Cap the boost at three terms so a long title cannot overwhelm a more
// relevant semantic match.
func (c *candidate) scoreTitle(title, phrase string, titleTerms, terms, uncommon []string) {
	for _, t := range titleTerms {
		if slices.Contains(terms, t) {
			c.titleMatches++
			c.specific = c.specific || slices.Contains(uncommon, t)
		}
	}
	c.score += .01 * float64(min(3, c.titleMatches))
	if title == phrase {
		c.score += .02
		c.titleExact = true
	} else if c.titleMatches > 1 && strings.Contains(title, phrase) {
		c.score += .01
		c.titlePhrase = true
	}
}

func sortCandidates(cs []candidate) {
	sort.Slice(cs, func(i, j int) bool {
		if cs[i].score != cs[j].score {
			return cs[i].score > cs[j].score
		}
		return cs[i].id > cs[j].id
	})
}

// One step of personalized PageRank, from a matching source to other
// shortlisted notes that cite it. A source splits its vote, and even a
// popular follow-up can only break a near tie. Links cannot admit a hit.
func (m *memIndex) rankFollowups(cs []candidate) {
	if len(cs) < 2 || len(m.followups) == 0 {
		return
	}
	const shortlist = 20
	cs = cs[:min(len(cs), shortlist)]
	var votes [shortlist]float64
	var sum float64
	for _, c := range cs {
		weight := math.Exp((c.score - cs[0].score) / .04)
		sum += weight
		var targets [shortlist]int
		n := 0
		for _, doc := range m.followups[c.doc] {
			for i := range cs {
				if cs[i].doc == doc {
					targets[n] = i
					n++
					break
				}
			}
		}
		for _, i := range targets[:n] {
			votes[i] += weight / float64(n)
		}
	}
	changed := false
	for i := range cs {
		if votes[i] > 0 {
			cs[i].score += min(.02, .1*votes[i]/sum)
			cs[i].linked = true
			changed = true
		}
	}
	if changed {
		sortCandidates(cs)
	}
}

// byDate is the keyword candidates in date order: the entries with every
// query term if any has them all, else those with any, newest first or
// oldest first.
func (m *memIndex) byDate(matched []uint16, terms int, oldest bool, allowDocs []int32, limit int) []int32 {
	var all, some []int32
	if allowDocs != nil {
		for _, doc := range allowDocs {
			n := matched[doc]
			if int(n) == terms {
				all = append(all, doc)
			}
			if n > 0 {
				some = append(some, doc)
			}
		}
	} else {
		for doc, n := range matched {
			if int(n) == terms {
				all = append(all, int32(doc))
			}
			if n > 0 {
				some = append(some, int32(doc))
			}
		}
	}
	if len(all) > 0 {
		some = all
	}
	return m.datedDocs(some, oldest, limit)
}

func (m *memIndex) datedDocs(some []int32, oldest bool, limit int) []int32 {
	sort.Slice(some, func(i, j int) bool {
		a, b := some[i], some[j]
		if m.ts[a] != m.ts[b] {
			if oldest {
				return m.ts[a] < m.ts[b]
			}
			return m.ts[a] > m.ts[b]
		}
		if oldest {
			return m.ids[a] < m.ids[b]
		}
		return m.ids[a] > m.ids[b]
	})
	return some[:min(len(some), limit)]
}

// similarities is each entry's cosine with q.
func (m *memIndex) similarities(q []float32) []float32 {
	sims := make([]float32, len(m.ids))
	m.similaritiesInto(sims, q, nil)
	return sims
}

// similaritiesInto fills sims with each entry's cosine with q, skipping entries
// excluded by allow when non-nil.
func (m *memIndex) similaritiesInto(sims, q []float32, allow []bool) {
	if m.dim == 0 || len(m.vecDoc) == 0 {
		return
	}
	var q8buf [512]int8
	q8, qScale := quantizeQuery(q8buf[:0], q)
	dim := m.dim
	parallel(len(m.vecDoc), 256, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			doc := m.vecDoc[i]
			if allow != nil && !allow[doc] {
				continue
			}
			sims[doc] = qScale * m.scale[i] * float32(dot8(q8, m.vecs[i*dim:(i+1)*dim]))
		}
	})
}

func quantizeQuery(dst []int8, v []float32) ([]int8, float32) {
	var top float32
	for _, x := range v {
		top = max(top, x, -x)
	}
	if top == 0 {
		top = 1
	}
	k := 127 / top
	for _, x := range v {
		dst = append(dst, int8(math.Round(float64(x*k))))
	}
	return dst, top / 127
}

// appendInt8Bytes quantizes little-endian float32 bytes directly to int8
// without allocating an intermediate []float32.
func appendInt8Bytes(dst []int8, scales []float32, blob []byte) ([]int8, []float32) {
	n := len(blob) / 4
	var top float32
	for i := range n {
		x := math.Float32frombits(binary.LittleEndian.Uint32(blob[4*i:]))
		top = max(top, x, -x)
	}
	if top == 0 {
		top = 1
	}
	k := 127 / top
	for i := range n {
		x := math.Float32frombits(binary.LittleEndian.Uint32(blob[4*i:]))
		dst = append(dst, int8(math.Round(float64(x*k))))
	}
	return dst, append(scales, top/127)
}

// dot8 is a dot product of equal-length vectors with eight accumulators,
// which lets the CPU overlap the multiplications.
func dot8(a, b []int8) int32 {
	b = b[:len(a)]
	var s0, s1, s2, s3, s4, s5, s6, s7 int32
	i := 0
	for ; i+8 <= len(a); i += 8 {
		s0 += int32(a[i]) * int32(b[i])
		s1 += int32(a[i+1]) * int32(b[i+1])
		s2 += int32(a[i+2]) * int32(b[i+2])
		s3 += int32(a[i+3]) * int32(b[i+3])
		s4 += int32(a[i+4]) * int32(b[i+4])
		s5 += int32(a[i+5]) * int32(b[i+5])
		s6 += int32(a[i+6]) * int32(b[i+6])
		s7 += int32(a[i+7]) * int32(b[i+7])
	}
	for ; i < len(a); i++ {
		s0 += int32(a[i]) * int32(b[i])
	}
	return s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7
}

type scored struct {
	i int32
	v float32
}

// topK returns the indexes of the k largest positive values, largest first.
func topK(vals []float32, k int) []int32 {
	return topKDocs(vals, nil, k)
}

// A nil document list selects all scores. A sparse filter supplies only
// the document offsets whose scores were filled by this search.
func topKDocs(vals []float32, docs []int32, k int) []int32 {
	n := len(vals)
	if docs != nil {
		n = len(docs)
	}
	k = min(k, n)
	if k <= 0 {
		return nil
	}
	var stack [32]scored
	h := stack[:0]
	if k > len(stack) {
		h = make([]scored, 0, k)
	}
	for i := range n {
		doc := int32(i)
		if docs != nil {
			doc = docs[i]
		}
		v := vals[doc]
		if v <= 0 {
			continue
		}
		if len(h) < k {
			h = heapPush(h, scored{doc, v})
		} else if v > h[0].v {
			h[0] = scored{doc, v}
			siftDown(h, 0)
		}
	}
	out := make([]int32, len(h))
	for i := len(h) - 1; i >= 0; i-- {
		out[i] = h[0].i
		last := h[len(h)-1]
		h = h[:len(h)-1]
		if len(h) > 0 {
			h[0] = last
			siftDown(h, 0)
		}
	}
	return out
}

func heapPush(h []scored, x scored) []scored {
	h = append(h, x)
	i := len(h) - 1
	for i > 0 {
		p := (i - 1) / 2
		if h[p].v <= h[i].v {
			break
		}
		h[p], h[i] = h[i], h[p]
		i = p
	}
	return h
}

func siftDown(h []scored, i int) {
	n := len(h)
	for {
		l := 2*i + 1
		if l >= n {
			break
		}
		c := l
		if r := l + 1; r < n && h[r].v < h[l].v {
			c = r
		}
		if h[i].v <= h[c].v {
			break
		}
		h[i], h[c] = h[c], h[i]
		i = c
	}
}
