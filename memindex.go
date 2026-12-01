package main

import (
	"container/heap"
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
// entry's words for BM25, and the int8-quantized vectors stored for its text.
type memIndex struct {
	ids        []string
	docByID    map[string]int32
	ts         []string // when each entry happened, for --newest and --oldest
	postings   map[string][]posting
	docLen     []int32
	norm       []float32 // BM25's length factor per entry: k1*(1-b+b*len/avg)
	totalLen   int64
	maxRowid   int64 // entries' last rowid, to add new entries alone
	deletedGen int64 // meta.deleted_gen when built, to spot deletes in O(1)

	// Vectors made by embedder, at most one per entry: row i belongs to
	// entry vecDoc[i] and is vecs[i*dim:(i+1)*dim] times scale[i]. int8
	// keeps a quarter of float32's memory; cosine moves < 0.01.
	embedder string
	dim      int
	vecs     []int8
	scale    []float32
	vecDoc   []int32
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

// buildMemIndex indexes every entry's searchable text (title, body, tags)
// and loads the vectors embedder stored for them.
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
		return nil
	}

	baseDoc := int32(len(m.ids))
	if cold {
		m.docByID = make(map[string]int32, nNew)
	}
	m.ids = append(m.ids, ids...)
	m.ts = append(m.ts, tss...)
	m.has = append(m.has, make([]bool, nNew)...)
	for i, id := range ids {
		m.docByID[id] = baseDoc + int32(i)
	}

	// Fetch tags in a flat scan (cold build) or batched IN lookup (incremental)
	// instead of running a correlated subquery per entry.
	docTags := make([][]string, nNew)
	if cold {
		trows, err := s.db.Query(`SELECT entry_id, tag FROM tags`)
		if err != nil {
			return err
		}
		for trows.Next() {
			var id, tag string
			if err := trows.Scan(&id, &tag); err != nil {
				trows.Close()
				return err
			}
			if doc, ok := m.docByID[id]; ok {
				docTags[doc] = append(docTags[doc], tag)
			}
		}
		trows.Close()
		if err := trows.Err(); err != nil {
			return err
		}
	} else {
		for start := 0; start < nNew; start += 500 {
			batch := ids[start:min(start+500, nNew)]
			trows, err := s.db.Query(`SELECT entry_id, tag FROM tags WHERE entry_id IN (`+inMarks(len(batch))+`)`, anyStrings(batch)...)
			if err != nil {
				return err
			}
			for trows.Next() {
				var id, tag string
				if err := trows.Scan(&id, &tag); err != nil {
					trows.Close()
					return err
				}
				if doc, ok := m.docByID[id]; ok && doc >= baseDoc {
					docTags[doc-baseDoc] = append(docTags[doc-baseDoc], tag)
				}
			}
			trows.Close()
			if err := trows.Err(); err != nil {
				return err
			}
		}
	}

	docs := make([]docTerms, nNew)
	parallel(nNew, 256, func(lo, hi int) {
		cache := make(map[string]string, 512)
		buf := make([]string, 0, 256)
		for i := lo; i < hi; i++ {
			buf = buf[:0]
			buf = appendTokens(buf, titles[i], cache)
			buf = appendTokens(buf, bodies[i], cache)
			for _, tag := range docTags[i] {
				buf = appendTokens(buf, tag, cache)
			}
			docs[i] = packTerms(buf)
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
	return m.loadVecs(s)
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

// docTerms are an entry's distinct terms with their counts, and its length.
type docTerms struct {
	terms []string
	tf    []int32
	n     int32
}

// packTerms sorts buf in place and returns its distinct terms with counts.
func packTerms(buf []string) docTerms {
	d := docTerms{n: int32(len(buf))}
	if len(buf) == 0 {
		return d
	}
	slices.Sort(buf)
	uniq := 1
	for i := 1; i < len(buf); i++ {
		if buf[i] != buf[i-1] {
			uniq++
		}
	}
	d.terms = make([]string, 0, uniq)
	d.tf = make([]int32, 0, uniq)
	for i := 0; i < len(buf); {
		j := i + 1
		for j < len(buf) && buf[j] == buf[i] {
			j++
		}
		d.terms = append(d.terms, buf[i])
		d.tf = append(d.tf, int32(j-i))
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
// from text into dst, using cache to avoid repeated lowercasing/stemming.
func appendTokens(dst []string, text string, cache map[string]string) []string {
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
			dst = append(dst, stemCached(text[start:i], asciiOnly, &low, cache))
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
		dst = append(dst, stemCached(text[start:i], false, &low, cache))
	}
	return dst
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

// rank fuses BM25 keyword ranks with vector ranks (reciprocal rank fusion)
// and returns every candidate, best first, without loading any entry.
// qvec may be nil: then only keywords are used. only, when not nil, holds
// the entries a filter allows.
//
// order "newest" or "oldest" is for "the latest on X" and "when did X first
// happen": keyword candidates are then taken in date order, with all terms
// required if any entry has them all.
func (m *memIndex) rank(q string, qvec []float32, only map[string]bool, order string) []candidate {
	byDoc := map[int32]*candidate{}
	get := func(doc int32) *candidate {
		c := byDoc[doc]
		if c == nil {
			c = &candidate{id: m.ids[doc]}
			byDoc[doc] = c
		}
		return c
	}
	allowed := func(doc int) bool { return only == nil || only[m.ids[doc]] }

	terms := queryTerms(q)
	if len(terms) > 0 && len(m.ids) > 0 {
		n := float64(len(m.ids))
		scores := make([]float32, len(m.ids))
		matched := make([]uint16, len(m.ids))
		for _, t := range terms {
			ps := m.postings[t]
			if len(ps) == 0 {
				continue
			}
			idf := float32(math.Log((n-float64(len(ps))+0.5)/(float64(len(ps))+0.5) + 1))
			w := idf * (bm25k1 + 1)
			for _, p := range ps {
				if !allowed(int(p.doc)) {
					continue
				}
				tf := float32(p.tf)
				scores[p.doc] += w * tf / (tf + m.norm[p.doc])
				matched[p.doc]++
			}
		}
		var top []int32
		if order == "" {
			top = topK(scores, kwCandidates)
		} else {
			top = m.byDate(matched, len(terms), order == "oldest")
		}
		for rank, doc := range top {
			c := get(doc)
			c.score += 1.0 / float64(rrfK+rank+1)
			c.via = append(c.via, "keyword")
		}
		// Every term present, one of them rare: strong evidence alone (an
		// identifier). Common words together ("need", "restart") are not.
		rare := false
		for _, t := range terms {
			if df := len(m.postings[t]); df > 0 && float64(df) <= max(1, rareShare*n) {
				rare = true
			}
		}
		for _, doc := range top {
			if rare && order == "" && int(matched[doc]) == len(terms) {
				get(doc).allTerms = true
			}
		}
	}

	if qvec != nil && len(m.ids) > 0 && len(qvec) == m.dim {
		sims := m.similarities(qvec)
		for doc := range sims {
			if !allowed(doc) {
				sims[doc] = 0
			}
		}
		for rank, doc := range topK(sims, vecCandidates) {
			c := get(doc)
			c.score += 1.0 / float64(rrfK+rank+1)
			c.via = append(c.via, "vector")
			c.sim = sims[doc]
		}
	}

	cands := make([]candidate, 0, len(byDoc))
	for _, c := range byDoc {
		cands = append(cands, *c)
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
func (m *memIndex) byDate(matched []uint16, terms int, oldest bool) []int32 {
	var all, some []int32
	for doc, n := range matched {
		if int(n) == terms {
			all = append(all, int32(doc))
		}
		if n > 0 {
			some = append(some, int32(doc))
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

// similarities is each entry's cosine with q. The dot products are split
// across the cores: 20,000 x 384 is 8 million multiplications.
func (m *memIndex) similarities(q []float32) []float32 {
	sims := make([]float32, len(m.ids))
	if m.dim == 0 || len(m.vecDoc) == 0 {
		return sims
	}
	q8, qs := appendInt8(nil, nil, q)
	qScale := qs[0]
	dim := m.dim
	parallel(len(m.vecDoc), 256, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			doc := m.vecDoc[i]
			sims[doc] = qScale * m.scale[i] * float32(dot8(q8, m.vecs[i*dim:(i+1)*dim]))
		}
	})
	return sims
}

// appendInt8 appends v as int8 with its own scale: the largest component
// maps to ±127.
func appendInt8(dst []int8, scales []float32, v []float32) ([]int8, []float32) {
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
	return dst, append(scales, top/127)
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

// topK returns the indexes of the k largest positive values, largest first.
func topK(vals []float32, k int) []int32 {
	h := make(minHeap, 0, k)
	for i, v := range vals {
		if v <= 0 {
			continue
		}
		if len(h) < k {
			heap.Push(&h, scored{int32(i), v})
		} else if v > h[0].v {
			h[0] = scored{int32(i), v}
			heap.Fix(&h, 0)
		}
	}
	out := make([]int32, len(h))
	for i := len(h) - 1; i >= 0; i-- {
		out[i] = heap.Pop(&h).(scored).i
	}
	return out
}

type scored struct {
	i int32
	v float32
}

type minHeap []scored

func (h minHeap) Len() int           { return len(h) }
func (h minHeap) Less(i, j int) bool { return h[i].v < h[j].v }
func (h minHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *minHeap) Push(x any)        { *h = append(*h, x.(scored)) }
func (h *minHeap) Pop() any {
	old := *h
	x := old[len(old)-1]
	*h = old[:len(old)-1]
	return x
}

// snippet marks the first query term in body, with a few words around it:
// "…the [token] refresh raced…".
func snippet(body string, terms []string) string {
	words := strings.Fields(body)
	want := map[string]bool{}
	for _, t := range terms {
		want[t] = true
	}
	for i, w := range words {
		var hit bool
		eachTerm(w, func(t string) { hit = hit || want[t] })
		if !hit {
			continue
		}
		from, to := max(0, i-6), min(len(words), i+10)
		out := make([]string, 0, to-from)
		for j := from; j < to; j++ {
			x := words[j]
			eachTerm(x, func(t string) {
				if want[t] && !strings.HasPrefix(x, "[") {
					x = "[" + x + "]"
				}
			})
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
