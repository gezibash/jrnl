package main

import (
	"database/sql"
	"encoding/binary"
	"math"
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
	titleLower []string // lowercased title per doc, for phrase matching
	ts         []string // when each entry happened, for --newest and --oldest
	postings   map[string][]posting
	docLen     []int32
	norm       []float32 // BM25's length factor per entry: k1*(1-b+b*len/avg)
	totalLen   int64
	maxRowid   int64  // entries' last rowid, to add new entries alone
	deletedGen int64  // meta.deleted_gen when built, to spot deletes in O(1)
	linksGen   int64  // meta.links_gen when superseded was synced
	superseded []bool // doc has an incoming supersedes link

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
		embedder:   embedder,
		deletedGen: gen,
		linksGen:   -1,
	}
	return m, m.addSince(s)
}

// addSince adds the entry rows written after the last one indexed.
func (m *memIndex) addSince(s *Store) error {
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
		return m.syncSuperseded(s)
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

	docs := make([]docTerms, nNew)
	parallel(nNew, 256, func(lo, hi int) {
		cache := make(map[string]string, 512)
		buf := make([]weightedTok, 0, 256)
		for i := lo; i < hi; i++ {
			buf = buf[:0]
			tw := int32(3)
			if strings.HasPrefix(bodies[i], titles[i]) {
				tw = 2 // avoid 4x counting words already in line 1 of body
			}
			buf = appendTokens(buf, titles[i], tw, cache)
			buf = appendTokens(buf, bodies[i], 1, cache)
			for _, tag := range docTags[i] {
				buf = appendTokens(buf, tag, 3, cache)
			}
			for _, path := range docFiles[i] {
				buf = appendTokens(buf, path, 2, cache)
			}
			docs[i] = packWeightedTerms(buf)
		}
	})

	m.docLen = slices.Grow(m.docLen, nNew)
	for i, d := range docs {
		doc := baseDoc + int32(i)
		for j, t := range d.terms {
			m.postings[t] = append(m.postings[t], posting{doc, d.tf[j]})
		}
		m.docLen = append(m.docLen, d.n)
		m.totalLen += int64(d.n)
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
	if err := m.syncSuperseded(s); err != nil {
		return err
	}
	return m.loadVecs(s)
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

// syncSuperseded updates superseded flags whenever links_gen advances.
func (m *memIndex) syncSuperseded(s *Store) error {
	var gen int64
	if err := s.db.QueryRow(`SELECT v FROM meta WHERE k = 'links_gen'`).Scan(&gen); err != nil {
		return err
	}
	if gen == m.linksGen && len(m.superseded) == len(m.ids) {
		return nil
	}
	if cap(m.superseded) < len(m.ids) {
		m.superseded = make([]bool, len(m.ids))
	} else {
		m.superseded = m.superseded[:len(m.ids)]
		clear(m.superseded)
	}
	rows, err := s.db.Query(`SELECT DISTINCT dst FROM links WHERE type = 'supersedes'`)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var dst string
		if err := rows.Scan(&dst); err != nil {
			return err
		}
		if doc, ok := m.docByID[dst]; ok {
			m.superseded[doc] = true
		}
	}
	if err := rows.Err(); err != nil {
		return err
	}
	m.linksGen = gen
	return nil
}

// loadVecs reads stored vectors for entries that have none yet. On a cold
// build it scans all vectors in one query; on incremental updates it fetches
// only the missing entry IDs by primary key.
func (m *memIndex) loadVecs(s *Store) error {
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
func appendTokens(dst []weightedTok, text string, weight int32, cache map[string]string) []weightedTok {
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
			dst = append(dst, weightedTok{full, weight})
			if asciiOnly {
				dst = appendSubTokens(dst, word, full, weight, &low, cache)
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
		dst = append(dst, weightedTok{stemCached(text[start:i], false, &low, cache), weight})
	}
	return dst
}

// appendSubTokens splits ASCII identifiers at camelCase, acronym (HTTPServer ->
// HTTP + Server), and letter/digit boundaries so multi-word queries match
// code identifiers without splitting queries.
func appendSubTokens(dst []weightedTok, word, full string, weight int32, low *[64]byte, cache map[string]string) []weightedTok {
	forEachSubSplit(word, func(seg string) {
		if len(seg) < 2 {
			return
		}
		t := stemCached(seg, true, low, cache)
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

func stemCached(w string, asciiOnly bool, low *[64]byte, cache map[string]string) string {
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
		raw := string(low[:n])
		t := stem(raw)
		cache[raw] = t
		return t
	}
	raw := strings.ToLower(w)
	if t, ok := cache[raw]; ok {
		return t
	}
	t := stem(raw)
	cache[raw] = t
	return t
}

// eachTerm calls fn with each indexed term of text: lowercased runs of
// letters and digits, Porter-stemmed.
func eachTerm(text string, fn func(string)) {
	start := -1
	for i, r := range text {
		word := unicode.IsLetter(r) || unicode.IsDigit(r)
		if word && start < 0 {
			start = i
		}
		if !word && start >= 0 {
			fn(stem(strings.ToLower(text[start:i])))
			start = -1
		}
	}
	if start >= 0 {
		fn(stem(strings.ToLower(text[start:])))
	}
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

// rank fuses BM25F keyword ranks with vector ranks (reciprocal rank fusion)
// and returns every candidate, best first, without loading any entry.
// qvec may be nil: then only keywords are used. only, when not nil, holds
// the entries a filter allows.
//
// order "newest" or "oldest" is for "the latest on X" and "when did X first
// happen": keyword candidates are then taken in date order, with all terms
// required if any entry has them all.
func (m *memIndex) rank(q string, qvec []float32, only map[string]bool, order string) []candidate {
	nDocs := len(m.ids)
	if nDocs == 0 || (only != nil && len(only) == 0) {
		return nil
	}

	sc := rankPool.Get().(*rankScratch)
	defer rankPool.Put(sc)
	if cap(sc.scores) < nDocs {
		sc.scores = make([]float32, nDocs)
		sc.matched = make([]uint16, nDocs)
		sc.sims = make([]float32, nDocs)
		sc.allow = make([]bool, nDocs)
		sc.prefSeen = make([]uint16, nDocs)
	} else {
		sc.scores = sc.scores[:nDocs]
		sc.matched = sc.matched[:nDocs]
		sc.sims = sc.sims[:nDocs]
		sc.allow = sc.allow[:nDocs]
		sc.prefSeen = sc.prefSeen[:nDocs]
		clear(sc.scores)
		clear(sc.matched)
	}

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
		sc.allowDocs = allowDocs
		if len(allowDocs) == 0 {
			return nil
		}
	}

	cands := make([]candidate, 0, kwCandidates+vecCandidates)
	candDocs := make([]int32, 0, kwCandidates+vecCandidates)
	get := func(doc int32) int {
		for i, d := range candDocs {
			if d == doc {
				return i
			}
		}
		candDocs = append(candDocs, doc)
		cands = append(cands, candidate{id: m.ids[doc]})
		return len(cands) - 1
	}

	terms := queryTerms(q)
	if len(terms) > 0 {
		n := float64(nDocs)
		scores, matched := sc.scores, sc.matched
		prefCleared := false
		rare := false
		for ti, t := range terms {
			ps := m.postings[t]
			if len(ps) > 0 {
				if float64(len(ps)) <= max(1, rareShare*n) {
					rare = true
				}
				idf := float32(math.Log((n-float64(len(ps))+0.5)/(float64(len(ps))+0.5) + 1))
				w := idf * (bm25k1 + 1)
				for _, p := range ps {
					if allow != nil && !allow[p.doc] {
						continue
					}
					tf := float32(p.tf)
					scores[p.doc] += w * tf / (tf + m.norm[p.doc])
					matched[p.doc]++
				}
				continue
			}
			if len(t) < 4 {
				continue
			}
			// Prefix fallback for partial/abbreviated terms when exact lookup misses.
			if !prefCleared {
				clear(sc.prefSeen)
				prefCleared = true
			}
			stamp := uint16(ti + 1)
			hits := 0
			totalDF := 0
			for k, pps := range m.postings {
				if !strings.HasPrefix(k, t) {
					continue
				}
				totalDF += len(pps)
				idf := float32(math.Log((n-float64(len(pps))+0.5)/(float64(len(pps))+0.5) + 1))
				w := 0.7 * idf * (bm25k1 + 1)
				for _, p := range pps {
					if allow != nil && !allow[p.doc] {
						continue
					}
					tf := float32(p.tf)
					scores[p.doc] += w * tf / (tf + m.norm[p.doc])
					if sc.prefSeen[p.doc] != stamp {
						sc.prefSeen[p.doc] = stamp
						matched[p.doc]++
					}
				}
				hits++
				if hits >= 16 {
					break
				}
			}
			if totalDF > 0 && float64(totalDF) <= max(1, rareShare*n) {
				rare = true
			}
		}
		var top []int32
		if order == "" {
			if allow != nil && len(allowDocs) < nDocs/4 {
				top = topKDocs(scores, allowDocs, kwCandidates)
			} else {
				top = topK(scores, kwCandidates)
			}
		} else {
			top = m.byDate(matched, len(terms), order == "oldest", allowDocs)
		}
		for rank, doc := range top {
			ci := get(doc)
			cands[ci].score += 1.0 / float64(rrfK+rank+1)
			cands[ci].via = append(cands[ci].via, "keyword")
			if rare && order == "" && int(matched[doc]) == len(terms) {
				cands[ci].allTerms = true
			}
		}
	}

	if qvec != nil && len(qvec) == m.dim && len(m.vecDoc) > 0 {
		if allow != nil && len(allowDocs) < len(m.vecDoc)/4 {
			// Sparse filter: compute dot8 only for allowed entries instead of
			// scanning every vector in the index.
			var q8buf [512]int8
			q8, qScale := quantizeQuery(q8buf[:0], qvec)
			dim := m.dim
			var hbuf [vecCandidates]scored
			h := hbuf[:0]
			for _, doc := range allowDocs {
				row := m.docVec[doc]
				if row < 0 {
					continue
				}
				sim := qScale * m.scale[row] * float32(dot8(q8, m.vecs[int(row)*dim:(int(row)+1)*dim]))
				if sim <= 0 {
					continue
				}
				if len(h) < vecCandidates {
					h = heapPush(h, scored{doc, sim})
				} else if sim > h[0].v {
					h[0] = scored{doc, sim}
					siftDown(h, 0)
				}
			}
			var orderBuf [vecCandidates]scored
			top := sortPopped(h, orderBuf[:len(h)])
			for rank, s := range top {
				ci := get(s.i)
				cands[ci].score += 1.0 / float64(rrfK+rank+1)
				cands[ci].via = append(cands[ci].via, "vector")
				cands[ci].sim = s.v
			}
		} else {
			clear(sc.sims)
			m.similaritiesInto(sc.sims, qvec, allow)
			for rank, doc := range topK(sc.sims, vecCandidates) {
				ci := get(doc)
				cands[ci].score += 1.0 / float64(rrfK+rank+1)
				cands[ci].via = append(cands[ci].via, "vector")
				cands[ci].sim = sc.sims[doc]
			}
		}
	}

	if order == "" && len(cands) > 0 {
		if len(terms) >= 2 && len(terms) <= 6 {
			if qLow := strings.TrimSpace(strings.ToLower(q)); qLow != "" {
				for i, doc := range candDocs {
					if strings.Contains(m.titleLower[doc], qLow) {
						cands[i].score += 0.008
					}
				}
			}
		}
		if len(terms) >= 2 {
			matched := sc.matched
			for i, doc := range candDocs {
				if int(matched[doc]) == len(terms) {
					cands[i].score += 0.003
				}
			}
		}
		for i, doc := range candDocs {
			if int(doc) < len(m.superseded) && m.superseded[doc] {
				cands[i].score *= 0.65
			}
		}
	}

	sort.Slice(cands, func(i, j int) bool {
		if cands[i].score != cands[j].score {
			return cands[i].score > cands[j].score
		}
		return cands[i].id > cands[j].id // newer first on ties
	})
	return cands
}

// byDate is the keyword candidates in date order: the entries with every
// query term if any has them all, else those with any, newest first or
// oldest first.
func (m *memIndex) byDate(matched []uint16, terms int, oldest bool, allowDocs []int32) []int32 {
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
	sort.Slice(some, func(i, j int) bool {
		a, b := some[i], some[j]
		if m.ts[a] != m.ts[b] {
			return (m.ts[a] < m.ts[b]) == oldest
		}
		return (m.ids[a] < m.ids[b]) == oldest
	})
	return some[:min(len(some), kwCandidates)]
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
	if k <= 0 {
		return nil
	}
	var stack [32]scored
	h := stack[:0]
	if k > len(stack) {
		h = make([]scored, 0, k)
	}
	for i, v := range vals {
		if v <= 0 {
			continue
		}
		if len(h) < k {
			h = heapPush(h, scored{int32(i), v})
		} else if v > h[0].v {
			h[0] = scored{int32(i), v}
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

func topKDocs(vals []float32, docs []int32, k int) []int32 {
	if k <= 0 || len(docs) == 0 {
		return nil
	}
	var stack [32]scored
	h := stack[:0]
	if k > len(stack) {
		h = make([]scored, 0, k)
	}
	for _, doc := range docs {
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

func sortPopped(h, dst []scored) []scored {
	for i := len(h) - 1; i >= 0; i-- {
		dst[i] = h[0]
		last := h[len(h)-1]
		h = h[:len(h)-1]
		if len(h) > 0 {
			h[0] = last
			siftDown(h, 0)
		}
	}
	return dst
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

// textMatchesTerms reports whether text contains any stemmed term in want,
// including camelCase/acronym/digit sub-tokens of ASCII identifiers.
func textMatchesTerms(text string, want map[string]bool) bool {
	matched := false
	checkWord := func(w string) {
		if matched {
			return
		}
		lw := strings.ToLower(w)
		if want[stem(lw)] {
			matched = true
			return
		}
		asciiOnly := true
		for i := 0; i < len(w); i++ {
			if w[i] >= utf8.RuneSelf {
				asciiOnly = false
				break
			}
		}
		if asciiOnly {
			forEachSubSplit(w, func(seg string) {
				if len(seg) >= 2 && want[stem(strings.ToLower(seg))] {
					matched = true
				}
			})
		}
	}
	start := -1
	for i, r := range text {
		word := unicode.IsLetter(r) || unicode.IsDigit(r)
		if word && start < 0 {
			start = i
		}
		if !word && start >= 0 {
			checkWord(text[start:i])
			if matched {
				return true
			}
			start = -1
		}
	}
	if start >= 0 {
		checkWord(text[start:])
	}
	return matched
}

// snippet marks the first query term in body, with a few words around it:
// "…the [token] refresh raced…".
func snippet(body string, terms []string) string {
	if len(terms) == 0 {
		return ""
	}
	words := strings.Fields(body)
	want := make(map[string]bool, len(terms))
	for _, t := range terms {
		want[t] = true
	}
	for i, w := range words {
		if !textMatchesTerms(w, want) {
			continue
		}
		from, to := max(0, i-6), min(len(words), i+10)
		out := make([]string, 0, to-from)
		for j := from; j < to; j++ {
			x := words[j]
			if textMatchesTerms(x, want) && !strings.HasPrefix(x, "[") {
				x = "[" + x + "]"
			}
			out = append(out, x)
		}
		s := strings.Join(out, " ")
		if from > 0 {
			s = "…" + s
		}
		if to < len(words) {
			s += "…"
		}
		return s
	}
	return ""
}
