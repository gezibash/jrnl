package main

// Benchmarks of jrnl serve's hot path on a synthetic 20,000-entry journal.
// go test -run '^$' -bench . -benchmem -count 6 | tee new.txt; benchstat old.txt new.txt

import (
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

const benchEntries = 20_000

var (
	benchOnce sync.Once
	benchSrv  *server
	benchErr  error
)

var benchWords = strings.Fields(`login token refresh session cookie redirect cache invalidation queue worker retry
backoff timeout deadline database migration index query planner vacuum replica primary failover lock deadlock
transaction isolation snapshot schema column table view trigger payment invoice refund webhook signature stripe
card expired billing plan trial upgrade downgrade tutorial onboarding player coder studio build room bay floor
stair parking car lot thumbnail render shader texture mesh animation tween button panel menu rail thumbstick
phone tablet desktop layout grid flex font color theme dark light contrast shadow border radius icon label
release binary tarball checksum tag version changelog rollback deploy canary staging production alert pager
incident outage latency throughput memory leak profile benchmark allocation garbage collector goroutine
channel mutex race condition flaky test fixture mock stub integration end to end coverage lint format
the a of to and in for on with after before when while because so but not only one two three few many`)

func benchText(r *rand.Rand, n int) string {
	w := make([]string, n)
	for i := range w {
		w[i] = benchWords[r.IntN(len(benchWords))]
	}
	return strings.Join(w, " ")
}

// benchServer builds the journal once per run, under a temporary home.
func benchServer(b *testing.B) *server {
	b.Helper()
	needLocalModel(b)
	benchOnce.Do(func() {
		// Kept between runs: embedding 20,000 entries takes minutes.
		home := filepath.Join(os.TempDir(), "jrnl-bench-"+localID[len(localModel)+7:])
		os.Setenv("JRNL_HOME", home)
		_, statErr := os.Stat(filepath.Join(home, "bench", "journal.db"))
		s, err := Open("bench")
		if err != nil {
			benchErr = err
			return
		}
		defer s.Close()
		if statErr == nil {
			benchSrv = newServer()
			return
		}
		r := rand.New(rand.NewPCG(1, 2))
		ts := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
		for i := range benchEntries {
			title := benchText(r, 8)
			e := Entry{ID: newID(), TS: ts.Add(time.Duration(i) * time.Minute).Format(time.RFC3339), Project: "bench",
				Kind: "note", Title: title, Body: title + "\n\n" + benchText(r, 40+r.IntN(80))}
			if err := s.Insert(e); err != nil {
				benchErr = err
				return
			}
		}
		if _, _, _, err := embedPending(s, "", true, false, true); err != nil {
			benchErr = err
			return
		}
		benchSrv = newServer()
	})
	if benchErr != nil {
		b.Fatal(benchErr)
	}
	return benchSrv
}

var benchQueries = []string{
	"why did the login token refresh fail after the session expired",
	"billing broke because of an expired credit card",
	"flaky test in the integration suite",
	"thumbstick covers the menu on small phones",
	"how did we roll back the release",
}

// The whole request but the socket: data_version check, query embedding,
// keyword and vector ranking, the gate, loading the shown entries.
func BenchmarkServeSearch(b *testing.B) {
	sv := benchServer(b)
	if _, err := sv.search("bench", "warm up", 5); err != nil {
		b.Fatal(err)
	}
	b.ResetTimer()
	for i := 0; b.Loop(); i++ {
		if _, err := sv.search("bench", benchQueries[i%len(benchQueries)], 5); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkEncodeQuery(b *testing.B) {
	benchServer(b)
	for i := 0; b.Loop(); i++ {
		local.embed([]string{formatQuery(benchQueries[i%len(benchQueries)])}, false)
	}
}

func BenchmarkRank(b *testing.B) {
	sv := benchServer(b)
	p, err := sv.project("bench")
	if err != nil {
		b.Fatal(err)
	}
	vecs := make([][]float32, len(benchQueries))
	for i, q := range benchQueries {
		v, err := local.embed([]string{formatQuery(q)}, false)
		if err != nil {
			b.Fatal(err)
		}
		vecs[i] = v[0]
	}
	for i := 0; b.Loop(); i++ {
		p.idx.rank(benchQueries[i%len(benchQueries)], vecs[i%len(vecs)], nil, "")
	}
}

// After any write by another process the index is rebuilt; this is that cost.
func BenchmarkIndexBuild(b *testing.B) {
	sv := benchServer(b)
	p, err := sv.project("bench")
	if err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		if _, err := buildMemIndex(p.s, sv.embedder); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkLoadHits(b *testing.B) {
	sv := benchServer(b)
	p, err := sv.project("bench")
	if err != nil {
		b.Fatal(err)
	}
	cands := make([]candidate, 5)
	for i := range cands {
		cands[i].id = fmt.Sprint(p.idx.ids[i*1000])
	}
	for b.Loop() {
		if _, err := p.s.hits(cands, ""); err != nil {
			b.Fatal(err)
		}
	}
}

// Compare the same cached query and vectors. The vec0 index is built
// outside the timed loop, in a temporary table on this connection only.
func BenchmarkVectorRanking(b *testing.B) {
	sv := benchServer(b)
	p, err := sv.project("bench")
	if err != nil {
		b.Fatal(err)
	}
	q, err := sv.embedQuery(benchQueries[0])
	if err != nil {
		b.Fatal(err)
	}
	v := encodeVec(q)
	db, m := p.s.db, p.idx
	if len(m.vecDoc) != benchEntries {
		b.Fatalf("expected %d vectors, got %d", benchEntries, len(m.vecDoc))
	}
	if _, err := db.Exec(fmt.Sprintf("CREATE VIRTUAL TABLE temp.neighbors USING vec0(v float[%d] distance_metric=cosine)", m.dim)); err != nil {
		b.Fatal(err)
	}
	defer db.Exec("DROP TABLE temp.neighbors")
	if _, err := db.Exec("INSERT INTO temp.neighbors(rowid,v) SELECT rowid,vec FROM vectors WHERE embedder=?", m.embedder); err != nil {
		b.Fatal(err)
	}
	sims := make([]float32, len(m.ids))
	b.Run("int8", func(b *testing.B) {
		for b.Loop() {
			m.nearest(q, sims, nil, nil, vecCandidates)
		}
	})
	for _, tc := range []struct {
		name, sql string
		args      []any
	}{
		{"sqlite-scan", "SELECT rowid, vec_distance_cosine(vec,?) AS d FROM vectors WHERE embedder=? ORDER BY d LIMIT ?", []any{v, m.embedder, vecCandidates}},
		{"sqlite-vec0", "SELECT rowid,distance FROM temp.neighbors WHERE v MATCH ? AND k=? ORDER BY distance", []any{v, vecCandidates}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			stmt, err := db.Prepare(tc.sql)
			if err != nil {
				b.Fatal(err)
			}
			defer stmt.Close()
			for b.Loop() {
				rows, err := stmt.Query(tc.args...)
				if err != nil {
					b.Fatal(err)
				}
				var id int64
				var distance float64
				n := 0
				for rows.Next() {
					if err := rows.Scan(&id, &distance); err != nil {
						b.Fatal(err)
					}
					n++
				}
				if err := rows.Err(); err != nil || n != vecCandidates {
					b.Fatal(n, err)
				}
			}
		})
	}
	b.Run("sqlite-shortlist", func(b *testing.B) {
		var hits []Hit
		for _, doc := range m.nearest(q, sims, nil, nil, vecCandidates) {
			hits = append(hits, Hit{Entry: Entry{ID: m.ids[doc]}})
		}
		for b.Loop() {
			if err := p.s.questionScores(hits, m.embedder, q); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func BenchmarkServeQuestion(b *testing.B) {
	sv := benchServer(b)
	req := query{Project: "bench", Q: "login token refresh", Question: benchQueries[0], Fast: true, MinScore: -1, Limit: 5}
	if _, err := sv.query(req); err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		if _, err := sv.query(req); err != nil {
			b.Fatal(err)
		}
	}
}
