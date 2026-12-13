package main

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"time"
)

// TestSearchQuality measures ranking quality across all query domains
// using the real built-in bge-small-en-v1.5 embedding model.
func TestSearchQuality(t *testing.T) {
	needLocalModel(t)
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("eval")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	type seed struct {
		key, kind, title, body string
		tags, files            []string
		supersedes             string
	}
	seeds := []seed{
		// Core engineering entries + realistic distractors
		{"auth-race", "bug", "Users logged out after token refresh",
			"Root cause: the refresh handler raced with the session writer when two browser tabs refreshed simultaneously. Added a per-session mutex around rotation.",
			[]string{"auth", "session"}, []string{"src/auth/refresh_handler.go"}, ""},
		{"auth-noise", "log", "Weekly standup notes",
			"Discussed deployment cadence, hired a new designer, briefly mentioned auth and token metrics look stable this quarter, reviewed roadmap.",
			[]string{"ops"}, nil, ""},
		{"retry-policy", "decision", "Centralize backoff in RetryPolicy",
			"All outbound HTTP clients now use RetryPolicy with exponential jitter and a 4-attempt cap instead of ad-hoc sleep loops.",
			[]string{"http", "reliability"}, []string{"pkg/netx/RetryPolicy.go"}, ""},
		{"retry-noise", "log", "Incident postmortem on queue backlog",
			"Workers fell behind after a Redis failover; we manually retried dead-letter jobs and updated the on-call policy document.",
			[]string{"ops"}, nil, ""},
		{"sqlite-wal", "bug", "SQLITE_BUSY on parallel first runs",
			"Switching a brand-new database to WAL mode failed immediately without waiting for busy_timeout. Fixed by retrying Begin() on SQLITE_BUSY and using _txlock=immediate.",
			[]string{"sqlite", "concurrency"}, []string{"store.go"}, ""},
		{"dec-old", "decision", "Use Cloudflare Workers AI for reranking and media vectors",
			"Selected Cloudflare Workers AI with Gemma 4 for reranking search results and captioning screenshots.",
			[]string{"architecture", "ai"}, nil, ""},
		{"dec-new", "decision", "Keep jrnl completely air-gapped with built-in embeddings",
			"Removed Cloudflare Workers AI, external LLMs, reranking, and media attachments so jrnl runs offline using only the built-in bge-small-en-v1.5 model.",
			[]string{"architecture", "ai"}, nil, "dec-old"},
		{"stripe-refund", "bug", "Duplicate Stripe refunds on webhook timeout",
			"When the payment gateway timed out after 10s, our webhook worker re-issued the refund without an IdempotencyKey header.",
			[]string{"billing", "stripe"}, []string{"internal/billing/webhook_processor.go"}, ""},
		{"gomlx-ram", "bug", "High RSS memory after backfill",
			"GoMLX CPU backend retained 1.15 GB of scratch buffers sized to the longest sequence. Resetting the session and calling debug.FreeOSMemory drops RSS back to 500 MB.",
			[]string{"memory", "perf"}, []string{"local.go", "serve.go"}, ""},
		{"ios-zoom", "bug", "Safari zooms viewport when focusing search input",
			"Inputs with font-size below 16px trigger automatic zoom on iOS Safari. Bumped input font-size to 16px on touch viewports.",
			[]string{"mobile", "css"}, []string{"web/styles/SearchInput.css"}, ""},
		{"mise-shim", "log", "CLI startup latency from mise shims",
			"Measured 100-300 ms overhead per invocation when jrnl ran through a mise shim. Turning off activate_shims and using mise activate puts the binary directly on PATH.",
			[]string{"cli", "perf"}, []string{"main.go"}, ""},
		{"git-worktree", "decision", "Read .git files directly instead of spawning git",
			"Each git subprocess cost 70-180 ms under macOS endpoint security. Parsing HEAD, packed-refs, config and commondir directly cut worktree startup from 263 ms to 26 ms.",
			[]string{"git", "perf"}, []string{"main.go"}, ""},
		{"k8s-oom", "bug", "Worker pods OOMKilled during CSV export",
			"Exporting 500k rows buffered the entire CSV in memory before streaming to S3. Switched to io.Pipe streaming so heap stays under 40 MB.",
			[]string{"infra", "memory"}, []string{"cmd/exporter/csv_stream.go"}, ""},
		{"dark-contrast", "bug", "Secondary labels unreadable in dark mode",
			"Muted gray text failed WCAG AA contrast on elevated card surfaces. Moved surface tokens to OKLCH with L >= 0.72 for secondary ink.",
			[]string{"ui", "a11y"}, []string{"web/theme/tokens.css"}, ""},
		{"cors-preflight", "bug", "OPTIONS preflight blocked by auth middleware",
			"API gateway returned 401 on browser CORS preflight requests because JWT verification ran before the OPTIONS handler.",
			[]string{"http", "security"}, []string{"api/middleware/AuthGuard.go"}, ""},
		{"dns-ttl", "log", "DNS cutover to new load balancer",
			"Lowered apex A-record TTL to 60s 24 hours ahead of the blue-green migration; cutover completed with zero dropped connections.",
			[]string{"infra", "dns"}, nil, ""},
		{"pg-vacuum", "bug", "Postgres autovacuum lagging on events table",
			"Table bloat reached 4x because default autovacuum_vacuum_scale_factor of 0.2 waited for 20M dead tuples. Lowered per-table scale factor to 0.01.",
			[]string{"postgres", "db"}, []string{"migrations/0042_events_autovacuum.sql"}, ""},
		{"cache-stampede", "decision", "Use singleflight for JWKS key refreshes",
			"When signing keys rotated, 40 concurrent API goroutines fetched the JWKS endpoint at once. Wrapping the fetch in x/sync/singleflight collapsed bursts to one call.",
			[]string{"auth", "caching"}, []string{"internal/jwks/KeyFetcher.go"}, ""},
		{"rate-limit", "decision", "Token bucket rate limiter per API key",
			"Added Redis-backed sliding window limiter at 120 req/min per tenant key to stop runaway scraper scripts from starving interactive traffic.",
			[]string{"api", "redis"}, []string{"internal/ratelimit/TokenBucket.go"}, ""},
		{"grpc-keepalive", "bug", "Idle gRPC streams dropped by AWS NLB",
			"NLB silently terminates TCP flows after 350s of inactivity. Enabled gRPC client keepalive pings every 60s.",
			[]string{"grpc", "aws"}, nil, ""},
		{"css-100vh", "bug", "Bottom sheet clipped behind mobile URL bar",
			"Using height: 100vh hid the submit button under iOS Safari's dynamic toolbar. Switched full-height containers to 100dvh.",
			[]string{"mobile", "css"}, nil, ""},
		{"flaky-fifo", "bug", "Named pipe test hung intermittently in CI",
			"Writer closed the FIFO before the reader drained EOF, causing the next read to block forever. Synchronized writer reopen using O_NONBLOCK ENXIO polling.",
			[]string{"testing", "unix"}, []string{"jrnl_test.go"}, ""},
		{"ulid-sort", "decision", "Use ULIDs instead of UUIDv4 for entry IDs",
			"48-bit millisecond timestamp prefix lets entry IDs sort chronologically and keeps B-tree primary-key inserts sequential.",
			[]string{"sqlite", "schema"}, []string{"store.go"}, ""},
		{"porter-stem", "decision", "Pure-Go Porter stemmer in memIndex",
			"Replaced naive suffix stripping with Porter's 1980 algorithm so moved/move and increases/increase share one posting list.",
			[]string{"search"}, []string{"stem.go"}, ""},
		{"backup-vacuum", "log", "Added online SQLite backups via VACUUM INTO",
			"VACUUM INTO writes a consistent snapshot without blocking concurrent readers or copying WAL sidecar files.",
			[]string{"sqlite", "backup"}, []string{"store.go"}, ""},
		{"build-simd", "decision", "Build releases with GOEXPERIMENT=simd",
			"Go's SIMD experiment accelerates GoMLX matrix multiplication ~2x on queries and ~6x on document indexing on Apple Silicon.",
			[]string{"build", "perf"}, []string{"release.sh"}, ""},
		{"deadlock-tx", "bug", "Deferred SQLite transactions hit SQLITE_BUSY immediately",
			"Two sessions starting read transactions and upgrading to writes deadlocked without honoring busy_timeout. Enabled _txlock=immediate in the DSN.",
			[]string{"sqlite", "concurrency"}, []string{"store.go"}, ""},
		{"tls-pool", "log", "Reusing TLS connections across searches",
			"Go's default IdleConnTimeout of 90s caused 350-520 ms TLS handshakes on sporadic searches; raised keep-alive idle timeout to 10 minutes.",
			[]string{"http", "perf"}, nil, ""},
		{"env-leak", "bug", "Prevent secret leakage in git diffs",
			"Added pre-commit hook and secret scanner so API keys cannot accidentally be committed to dotfiles or public repositories.",
			[]string{"security"}, nil, ""},
		{"canary-roll", "log", "Canary rollout procedure for production deploys",
			"Route 5% traffic to canary for 15 minutes, check p99 latency and 5xx rate, then promote to 100%.",
			[]string{"deploy", "ops"}, nil, ""},
	}

	ids := map[string]string{}
	base := time.Date(2026, 11, 1, 9, 0, 0, 0, time.UTC)
	for i, sd := range seeds {
		id := fmt.Sprintf("01TEST%020d", i+1)
		ids[sd.key] = id
		var sup []string
		if sd.supersedes != "" {
			sup = []string{ids[sd.supersedes]}
		}
		e := Entry{
			ID: id, TS: base.Add(time.Duration(i) * time.Hour).Format(time.RFC3339),
			Project: "eval", Author: "claude", Kind: sd.kind,
			Title: sd.title, Body: sd.body, Tags: sd.tags, Files: sd.files, Supersedes: sup,
		}
		if err := s.Insert(e); err != nil {
			t.Fatal(err)
		}
	}
	if _, _, _, err := embedPending(s, "", true, false, false); err != nil {
		t.Fatal(err)
	}
	idx, err := buildMemIndex(s, localID)
	if err != nil {
		t.Fatal(err)
	}

	type testCase struct {
		cat  string
		q    string
		want string // "" means unrelated negative
	}
	cases := []testCase{
		// 1. Long reworded semantic questions
		{"reworded", "why do users get signed out when multiple tabs renew credentials", "auth-race"},
		{"reworded", "why did parallel processes fail creating a fresh database", "sqlite-wal"},
		{"reworded", "how did we stop customers from being refunded twice on timeout", "stripe-refund"},
		{"reworded", "why was the daemon consuming over a gigabyte of RAM after indexing", "gomlx-ram"},
		{"reworded", "why does tapping a text box zoom in on iPhone", "ios-zoom"},
		{"reworded", "how did we make csv exports stop crashing pods out of memory", "k8s-oom"},
		{"reworded", "why were browser cross-origin preflight calls getting rejected with 401", "cors-preflight"},
		{"reworded", "how did we prevent thundering herd when signing keys rotate", "cache-stampede"},
		{"reworded", "why were long idle rpc connections silently dying on amazon load balancer", "grpc-keepalive"},

		// 2. Short 2-4 word queries
		{"short", "token refresh", "auth-race"},
		{"short", "stripe duplicate refund", "stripe-refund"},
		{"short", "safari input zoom", "ios-zoom"},
		{"short", "csv oom", "k8s-oom"},
		{"short", "dark mode contrast", "dark-contrast"},
		{"short", "postgres bloat", "pg-vacuum"},
		{"short", "mobile url bar", "css-100vh"},
		{"short", "ulid vs uuid", "ulid-sort"},

		// 3. Code identifiers (camelCase / snake_case)
		{"code-id", "retry policy", "retry-policy"},
		{"code-id", "RetryPolicy", "retry-policy"},
		{"code-id", "auth guard", "cors-preflight"},
		{"code-id", "key fetcher", "cache-stampede"},
		{"code-id", "token bucket", "rate-limit"},
		{"code-id", "idempotency key", "stripe-refund"},

		// 4. File path queries
		{"file", "refresh_handler.go", "auth-race"},
		{"file", "webhook_processor.go", "stripe-refund"},
		{"file", "SearchInput.css", "ios-zoom"},
		{"file", "csv_stream.go", "k8s-oom"},
		{"file", "0042_events_autovacuum.sql", "pg-vacuum"},

		// 5. Superseded decision (current decision must rank above replaced decision)
		{"superseded", "Cloudflare Workers AI reranking decision", "dec-new"},
		{"superseded", "jrnl AI architecture decision", "dec-new"},

		// 6. Unrelated negative queries (must NOT pass fast search)
		{"negative", "how to bake sourdough bread with starter", ""},
		{"negative", "best hiking trails in the swiss alps", ""},
		{"negative", "quarterly tax filing deadline for freelancers", ""},
		{"negative", "guitar chord progression in d minor", ""},
		{"negative", "bluetooth headphones", ""},
		{"negative", "coffee grinder", ""},
		{"negative", "flight booking", ""},
		{"negative", "weather forecast", ""},
	}

	type stats struct{ total, first, top3, gatedOK int }
	byCat := map[string]*stats{}
	order := []string{"reworded", "short", "code-id", "file", "superseded", "negative"}
	for _, cat := range order {
		byCat[cat] = &stats{}
	}
	for _, tc := range cases {
		st := byCat[tc.cat]
		st.total++
		v, err := local.embed([]string{formatQuery(tc.q)}, false)
		if err != nil {
			t.Fatal(err)
		}
		req := query{Q: tc.q, Limit: 5, MinScore: -1}
		cands, _ := idx.searchCandidates(req, v[0], nil)
		req.Fast = true
		kept, _ := idx.searchCandidates(req, v[0], nil)
		if tc.want == "" {
			if len(kept) == 0 {
				st.gatedOK++
			} else {
				t.Logf("[LEAK %s] %q -> %s (sim=%.3f via=%v allTerms=%v)", tc.cat, tc.q, kept[0].id, kept[0].sim, kept[0].via, kept[0].allTerms)
			}
			continue
		}
		wantID := ids[tc.want]
		pos := slices.IndexFunc(cands, func(c candidate) bool { return c.id == wantID })
		if pos == 0 {
			st.first++
		} else {
			gotTop := "<none>"
			if len(cands) > 0 {
				gotTop = cands[0].id
			}
			t.Logf("[RANK %s] %q: want %s (%s) at #1, got #%d (top=%s)", tc.cat, tc.q, tc.want, wantID, pos+1, gotTop)
		}
		if pos >= 0 && pos < 3 {
			st.top3++
		}
		if slices.ContainsFunc(kept, func(c candidate) bool { return c.id == wantID }) {
			st.gatedOK++
		} else {
			t.Logf("[MISS-GATE %s] %q: want %s dropped by gate", tc.cat, tc.q, tc.want)
		}
	}
	fmt.Println("\n=== SEARCH QUALITY EVAL ===")
	var totPos, totFirst, totTop3, totGatedPos, totNeg, totNegClean int
	for _, cat := range order {
		st := byCat[cat]
		if cat == "negative" {
			totNeg += st.total
			totNegClean += st.gatedOK
			fmt.Printf("  %-12s clean=%d/%d (leaks=%d)\n", cat, st.gatedOK, st.total, st.total-st.gatedOK)
		} else {
			totPos += st.total
			totFirst += st.first
			totTop3 += st.top3
			totGatedPos += st.gatedOK
			fmt.Printf("  %-12s #1=%d/%d  top3=%d/%d  gated=%d/%d\n", cat, st.first, st.total, st.top3, st.total, st.gatedOK, st.total)
		}
	}
	fmt.Printf("  TOTAL        #1=%d/%d  top3=%d/%d  gated=%d/%d  neg-clean=%d/%d\n",
		totFirst, totPos, totTop3, totPos, totGatedPos, totPos, totNegClean, totNeg)
	if totFirst != totPos || totGatedPos != totPos || totNegClean != totNeg {
		t.Errorf("search quality below bar: #1=%d/%d gated=%d/%d neg-clean=%d/%d",
			totFirst, totPos, totGatedPos, totPos, totNegClean, totNeg)
	}
	t.Run("topic-overlap", func(t *testing.T) {
		testTopicOverlap(t, s, idx, ids)
	})
}

// Questions about an adjacent feature are harder to reject than questions
// about baking. Measure the two kinds of error separately so that suppressing
// useful answers cannot buy a better false-positive score.
func testTopicOverlap(t *testing.T, s *Store, idx *memIndex, ids map[string]string) {
	cases := []struct{ want, question string }{
		{"auth-race", "Can two tabs using the same login cause a signout?"},
		{"retry-policy", "How many times should the HTTP wrapper retry?"},
		{"sqlite-wal", "WAL failure on a fresh database"},
		{"dec-new", "Do I have to send my notes to a provider for semantic lookup?"},
		{"stripe-refund", "How do we stop customers getting their money back twice?"},
		{"gomlx-ram", "memory footprint after mass indexing"},
		{"ios-zoom", "why did typing on my phone enlarge the page"},
		{"mise-shim", "Which setting made each shell invocation faster?"},
		{"git-worktree", "where do we find checkout metadata for linked repos"},
		{"k8s-oom", "How did we bound memory when uploading exports?"},
		{"dark-contrast", "gray cards text at night"},
		{"cors-preflight", "why is OPTIONS unauthorized"},
		{"dns-ttl", "how long should addresses be cached before moving servers"},
		{"pg-vacuum", "event cleanup threshold"},
		{"cache-stampede", "How do we avoid fetching a key many times concurrently?"},
		{"rate-limit", "What quotas did we pick for abusive tenants"},
		{"grpc-keepalive", "RPCs disconnect after several minutes of inactivity"},
		{"css-100vh", "How did we make the bottom button visible in Safari?"},
		{"flaky-fifo", "why did a CI job stall waiting to read from a pipe"},
		{"ulid-sort", "how is the creation time encoded in record identifiers"},
		{"porter-stem", "which normalization groups inflected words together"},
		{"backup-vacuum", "Can I snapshot a SQLite database while it is being read?"},
		{"build-simd", "GoMLX speedup on Mac"},
		{"deadlock-tx", "database transactions upgrade race under concurrent writers"},
		{"tls-pool", "why was the first request after a break slower"},
		{"env-leak", "catch accidental credentials before git commit"},
		{"canary-roll", "what fraction of users go on the experimental build first"},
		{"", "we need localization for the login screen"},
		{"", "Should I use GraphQL or REST for product recommendations?"},
		{"", "How do we replicate SQLite on multiple machines?"},
		{"", "OpenSearch vector shard count"},
		{"", "How can I export coupon usage from Stripe?"},
		{"", "memory needed to build a Linux kernel"},
		{"", "support Android camera permissions in our app"},
		{"", "what version managers do the CI runners support"},
		{"", "How do we sign git tags for releases?"},
		{"", "CSV comma escaping rules"},
		{"", "What are the brand colors for our landing page?"},
		{"", "where is the audit log for API access?"},
		{"", "set up an MX record for our domain"},
		{"", "How can we index the customer email address?"},
		{"", "Which encryption algorithm do we use to sign JWTs?"},
		{"", "Do we have a cache for user profile photos?"},
		{"", "How do we trace gRPC requests in Jaeger?"},
		{"", "Support the keyboard shortcut for submitting a payment"},
		{"", "how many workers to use for CI"},
		{"", "what is the name of the database schema for receipts"},
		{"", "spell correction library for search"},
		{"", "can I encrypt backups with a password"},
		{"", "are floating point operations deterministic across targets"},
		{"", "what SQLite version is supported?"},
		{"", "Where do we set a trusted CA for the corporate proxy?"},
		{"", "Which file contains the PagerDuty rotation?"},
		{"", "how do we review a design before release?"},
	}
	embed := func(q string) ([]float32, error) {
		v, err := local.embed([]string{formatQuery(q)}, false)
		if err != nil {
			return nil, err
		}
		return v[0], nil
	}
	var positive, answered, negative, leaks, returned int
	for _, tc := range cases {
		r := query{Q: tc.question, Fast: true, Limit: 5, MinScore: -1}
		hits, warnings, err := rankHits(s, idx, r, embed)
		if err != nil || len(warnings) != 0 {
			t.Fatalf("%q: %v %v", r.Q, err, warnings)
		}
		returned += len(hits)
		if tc.want == "" {
			negative++
			if len(hits) > 0 {
				leaks++
				t.Logf("unanswered %q matched %q", r.Q, hits[0].Entry.Title)
			}
			continue
		}
		id, ok := ids[tc.want]
		if !ok {
			t.Fatalf("missing seed %q", tc.want)
		}
		positive++
		if slices.ContainsFunc(hits, func(h Hit) bool { return h.Entry.ID == id }) {
			answered++
		} else {
			t.Logf("missed %q for %q", tc.want, r.Q)
		}
	}
	t.Logf("fast answers=%d/%d unrelated hits=%d/%d notes=%d", answered, positive, leaks, negative, returned)
	if answered < 20 || leaks > 6 {
		t.Errorf("fast search regressed: %d answers (want at least 20), %d unrelated hits (want at most 6)", answered, leaks)
	}
}

func TestSnippetCamelCase(t *testing.T) {
	got := snippet("All outbound clients use RetryPolicy with exponential backoff.", queryTerms("retry policy"))
	if !strings.Contains(got, "[RetryPolicy]") {
		t.Errorf("snippet(%q) did not highlight [RetryPolicy]: %q", "retry policy", got)
	}
}

func TestPrefixFallbackSearch(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	s.Insert(Entry{ID: "01AAAAAAAAAAAAAAAAAAAAAAAA", TS: "2026-11-19T12:00:00Z", Project: "test", Kind: "bug",
		Title: "Postgres autovacuum lagging", Body: "Lowered autovacuum scale factor"})
	s.Insert(Entry{ID: "01BBBBBBBBBBBBBBBBBBBBBBBB", TS: "2026-11-19T12:01:00Z", Project: "test", Kind: "decision",
		Title: "JWKS singleflight", Body: "Wrapped JWKS fetches in singleflight"})
	idx, err := buildMemIndex(s, localID)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		q, want string
	}{
		{"autovac", "01AAAAAAAAAAAAAAAAAAAAAAAA"},
		{"singlefl", "01BBBBBBBBBBBBBBBBBBBBBBBB"},
	} {
		cands := idx.rank(tc.q, nil, nil, "")
		if len(cands) != 1 || cands[0].id != tc.want {
			t.Errorf("prefix query %q: got %+v, want %s", tc.q, cands, tc.want)
		}
	}
}

func TestHitsSetsMatchFile(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	id := "01AAAAAAAAAAAAAAAAAAAAAAAA"
	s.Insert(Entry{ID: id, TS: "2026-11-19T12:00:00Z", Project: "test", Kind: "bug",
		Title: "Duplicate refunds", Body: "Missing idempotency header",
		Files: []string{"cmd/main.go", "internal/billing/webhook_processor.go"}})
	hits, err := s.hits([]candidate{{id: id, score: 0.02, via: []string{"keyword"}}}, "webhook_processor.go")
	if err != nil || len(hits) != 1 || hits[0].MatchFile != "internal/billing/webhook_processor.go" {
		t.Fatalf("hits MatchFile = %+v %v", hits, err)
	}
}

func TestQueryCacheLRU(t *testing.T) {
	c := newQueryCache(2)
	c.put("a", []float32{1})
	c.put("b", []float32{2})
	if v, ok := c.get("a"); !ok || v[0] != 1 {
		t.Fatalf("get(a) = %v %v", v, ok)
	}
	// Inserting "c" must evict "b" (least recently used), keeping "a".
	c.put("c", []float32{3})
	if _, ok := c.get("b"); ok {
		t.Error("expected b to be evicted")
	}
	if _, ok := c.get("a"); !ok {
		t.Error("expected recently accessed a to stay")
	}
	if _, ok := c.get("c"); !ok {
		t.Error("expected c to stay")
	}
}

func TestTopKOrderAndEmpty(t *testing.T) {
	vals := []float32{0, -1, 0.2, 0.9, 0.5, 0.95, 0.1}
	got := topK(vals, 3)
	want := []int32{5, 3, 4}
	if !slices.Equal(got, want) {
		t.Errorf("topK = %v, want %v", got, want)
	}
	if got := topK([]float32{-1, 0}, 5); len(got) != 0 {
		t.Errorf("topK on non-positive values = %v, want empty", got)
	}
}

func TestSyncSupersededOnLinkAndUnlink(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	oldE := Entry{ID: "01AAAAAAAAAAAAAAAAAAAAAAAA", TS: "2026-11-19T12:00:00Z", Project: "test", Kind: "decision",
		Title: "Cache architecture decision", Body: "Use Redis for caching sessions"}
	newE := Entry{ID: "01BBBBBBBBBBBBBBBBBBBBBBBB", TS: "2026-11-19T12:01:00Z", Project: "test", Kind: "decision",
		Title: "Cache architecture decision", Body: "Use Redis for caching sessions"}
	for _, e := range []Entry{oldE, newE} {
		if err := s.Insert(e); err != nil {
			t.Fatal(err)
		}
	}
	sv := newServer()
	defer sv.stop()

	sv.mu.Lock()
	p, err := sv.project("test")
	sv.mu.Unlock()
	if err != nil {
		t.Fatal(err)
	}

	// Link newE -> oldE (supersedes) and ensure the next project() sync updates superseded without full rebuild.
	if err := s.Link(newE.ID, oldE.ID, "supersedes"); err != nil {
		t.Fatal(err)
	}
	sv.mu.Lock()
	p, err = sv.project("test")
	sv.mu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	cands := p.idx.rank("Cache architecture decision", nil, nil, "")
	if len(cands) != 2 || cands[0].id != newE.ID || !(cands[0].score > cands[1].score) {
		t.Fatalf("superseded decision should rank below superseding decision: %+v", cands)
	}

	// Removing the link restores equal treatment.
	if ok, err := s.Unlink(newE.ID, oldE.ID); err != nil || !ok {
		t.Fatalf("Unlink = %v %v", ok, err)
	}
	sv.mu.Lock()
	p, err = sv.project("test")
	sv.mu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	if p.idx.superseded[p.idx.docByID[oldE.ID]] {
		t.Error("expected superseded flag cleared after Unlink")
	}
}

func TestRankEmptyFilterReturnsNil(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	s.Insert(Entry{ID: "01AAAAAAAAAAAAAAAAAAAAAAAA", TS: "2026-11-19T12:00:00Z", Project: "test", Kind: "note",
		Title: "Alpha", Body: "Alpha beta"})
	s.SetVec("01AAAAAAAAAAAAAAAAAAAAAAAA", []float32{1, 0, 0, 0}, localID)
	idx, err := buildMemIndex(s, localID)
	if err != nil {
		t.Fatal(err)
	}
	cands := idx.rank("Alpha", []float32{1, 0, 0, 0}, map[string]bool{}, "")
	if len(cands) != 0 {
		t.Errorf("empty non-nil filter should return 0 candidates, got %+v", cands)
	}
}

// BenchmarkSearchRank measures vector + BM25 rank on a 20k-entry journal,
// both unfiltered and narrowed by a filter to 50 entries.
func BenchmarkSearchRank(b *testing.B) {
	b.Setenv("JRNL_HOME", b.TempDir())
	s, err := Open("perf")
	if err != nil {
		b.Fatal(err)
	}
	defer s.Close()
	r := rand.New(rand.NewPCG(11, 22))
	ts := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	tx, _ := s.db.Begin()
	insE, _ := tx.Prepare(`INSERT INTO entries (id, ts, project, session, author, kind, branch, commit_sha, title, body, status) VALUES (?,?,?,?,?,?,?,?,?,?,?)`)
	insV, _ := tx.Prepare(`INSERT INTO vectors VALUES (?,?,?)`)
	vec := make([]float32, 384)
	only50 := map[string]bool{}
	for i := range 20_000 {
		id := fmt.Sprintf("01B%023d", i)
		title := benchText(r, 8)
		body := title + "\n\n" + benchText(r, 50)
		insE.Exec(id, ts.Add(time.Duration(i)*time.Minute).Format(time.RFC3339), "perf", "s", "claude", "note", "main", "abc", title, body, "")
		for j := range vec {
			vec[j] = float32(r.NormFloat64())
		}
		normalize(vec)
		insV.Exec(id, localID, encodeVec(vec))
		if i < 50 {
			only50[id] = true
		}
	}
	insE.Close()
	insV.Close()
	tx.Commit()
	idx, err := buildMemIndex(s, localID)
	if err != nil {
		b.Fatal(err)
	}
	qvec := make([]float32, 384)
	for j := range qvec {
		qvec[j] = float32(r.NormFloat64())
	}
	normalize(qvec)

	b.Run("Unfiltered20k", func(b *testing.B) {
		for i := 0; b.Loop(); i++ {
			idx.rank(benchQueries[i%len(benchQueries)], qvec, nil, "")
		}
	})
	b.Run("Filtered50of20k", func(b *testing.B) {
		for i := 0; b.Loop(); i++ {
			idx.rank(benchQueries[i%len(benchQueries)], qvec, only50, "")
		}
	})
}

// Both entries mention the query. A repeated title should not overwhelm a
// much closer semantic match. Unit vectors let this run without the model.
func TestHybridSearchStrongSemanticMatch(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for _, doc := range []struct {
		id, title, body string
		vec             []float32
	}{
		{"noise", "Session rotation", "Session rotation is on the agenda", []float32{0.6, 0.8}},
		{"fix", "Logouts fixed", "Serialize rotation per session to prevent concurrent refreshes", []float32{1, 0}},
	} {
		if err := s.Insert(Entry{ID: doc.id, Title: doc.title, Body: doc.body}); err != nil {
			t.Fatal(err)
		}
		if err := s.SetVec(doc.id, doc.vec, "test"); err != nil {
			t.Fatal(err)
		}
	}
	idx, err := buildMemIndex(s, "test")
	if err != nil {
		t.Fatal(err)
	}
	hits, _, err := rankHits(s, idx, query{Q: "session rotation", Limit: 2}, func(string) ([]float32, error) { return []float32{1, 0}, nil })
	if err != nil || len(hits) == 0 || hits[0].Entry.ID != "fix" {
		t.Fatalf("wanted the relevant fix first, got %v, %v", hits, err)
	}
}

func TestFilteredPrefixAcrossManyCompletions(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	s, err := Open("test")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for i := range 40 {
		id := fmt.Sprintf("webhook%c%cx", 'a'+i/26, 'a'+i%26)
		if err := s.Insert(Entry{ID: id, Title: id}); err != nil {
			t.Fatal(err)
		}
	}
	idx, err := buildMemIndex(s, localID)
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range idx.ids {
		hits := idx.rank("webhoo", nil, map[string]bool{id: true}, "")
		if len(hits) != 1 || hits[0].id != id {
			t.Fatalf("prefix missed %s within its filter", id)
		}
	}
}

// Synthetic unit vectors make weak and strong semantic matches reproducible
// even in CI without a downloaded model.
func TestFastSearchEvidence(t *testing.T) {
	t.Setenv("JRNL_HOME", t.TempDir())
	for _, tc := range []struct {
		name              string
		count             int
		title, background string
		sim, otherSim     float64
		want              bool
	}{
		{"generic word only", 40, "Deployment notes", "Deployment updates", .61, .40, false},
		{"specific word", 40, "Rollback notes", "Deployment updates", .61, .40, true},
		{"similar background", 40, "Rollback notes", "Deployment updates", .61, .60, false},
		{"no standout result", 40, "Rollback notes", "Deployment updates", .61, .57, false},
		{"strong semantic match", 40, "Reverting a release", "Deployment updates", .80, .40, true},
		{"small journal", 3, "Rollback notes", "Deployment updates", .61, .60, true},
		{"rare complete query", 40, "Deployment rollback", "Deployment updates", .40, .39, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, err := Open(slug(tc.name))
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			for i := range tc.count {
				title, sim := tc.background, tc.otherSim
				if i == 0 {
					title, sim = tc.title, tc.sim
				}
				id := fmt.Sprint(i)
				if err := s.Insert(Entry{ID: id, Title: title}); err != nil {
					t.Fatal(err)
				}
				if err := s.SetVec(id, []float32{float32(sim), float32(math.Sqrt(1 - sim*sim))}, "test"); err != nil {
					t.Fatal(err)
				}
			}
			idx, err := buildMemIndex(s, "test")
			if err != nil {
				t.Fatal(err)
			}
			req := query{Q: "deployment rollback", Fast: true, Limit: 5, MinScore: -1}
			embed := func(string) ([]float32, error) { return []float32{1, 0}, nil }
			hits, _, err := rankHits(s, idx, req, embed)
			if err != nil {
				t.Fatal(err)
			}
			if tc.want && (len(hits) == 0 || hits[0].Entry.ID != "0") || !tc.want && len(hits) > 0 {
				t.Errorf("expected match=%t, got %d hits", tc.want, len(hits))
			}
			req.MinScore = .55
			hits, _, err = rankHits(s, idx, req, embed)
			if err != nil || len(hits) == 0 || hits[0].Entry.ID != "0" {
				t.Errorf("explicit threshold missed the target: %v", err)
			}
		})
	}
}
