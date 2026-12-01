package main

import (
	"bytes"
	"container/list"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// jrnl serve answers searches over a Unix socket from memory: the built-in
// embedding model and every entry's vector stay loaded, so a search costs
// one embedding of the question (about 8 ms), a vector scan and a keyword
// lookup, not a process start and a model load. Coding-agent hooks call it
// on every prompt.

const (
	serveIdle = 30 * time.Minute // exit after this long without a request
	// A journal unsearched this long is closed and its index freed (about
	// 1.2 KB an entry); the next search reloads it in about 8 ms per 1,000.
	projectIdle = 10 * time.Minute
)

func socketPath() string { return filepath.Join(journalHome(), ".run", "jrnl.sock") }

func cmdServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	background := fs.Bool("background", false, "")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	sock := socketPath()
	dir := filepath.Dir(sock)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	if err := os.Chmod(dir, 0o700); err != nil {
		return err
	}
	lockPath := filepath.Join(dir, "jrnl.lock")

	if *background {
		// An older server (an upgrade) is asked to quit, and its lock
		// awaited, so the new binary serves.
		if running, _, ok := runningServer(sock); ok {
			if running == version {
				fmt.Println("jrnl serve: already running at", sock)
				return nil
			}
			if !older(running, version) {
				fmt.Printf("jrnl serve: %s, which is newer, is already running at %s\n", running, sock)
				return nil
			}
			if err := quitServer(sock, lockPath); err != nil {
				return err
			}
		}
		exe, err := os.Executable()
		if err != nil {
			return err
		}
		cmd := exec.Command(exe, "serve")
		cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
		if err := cmd.Start(); err != nil {
			return err
		}
		fmt.Println("jrnl serve: started, pid", cmd.Process.Pid)
		return cmd.Process.Release()
	}

	// One server per journal home: the lock's holder alone loads the model
	// and owns the socket, held until the process exits. Without it, two
	// servers started together both ran, one of them unreachable.
	lock, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return err
	}
	defer lock.Close()
	if err := syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		if errors.Is(err, syscall.EWOULDBLOCK) {
			fmt.Println("jrnl serve: already running at", sock)
			return nil
		}
		return err
	}

	// Load (and download on first use) the built-in model before the socket
	// opens; searches meanwhile find no server and run directly.
	if _, err := local.load(true); err != nil {
		return fmt.Errorf("serve: %w", err)
	}
	os.Remove(sock) // left by a server that was killed
	l, err := net.Listen("unix", sock)
	if err != nil {
		return err
	}
	defer os.Remove(sock)
	if err := os.Chmod(sock, 0o600); err != nil {
		return err
	}
	sv := newServer()
	srv := &http.Server{Handler: sv}
	go func() {
		<-sv.quit
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		srv.Shutdown(ctx)
	}()
	if err := srv.Serve(l); err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

func socketClient(sock string) *http.Client {
	return &http.Client{Timeout: 2 * time.Second, Transport: &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return (&net.Dialer{}).DialContext(ctx, "unix", sock)
		}}}
}

// runningServer is the version and the embedder of the server answering
// at sock, if any.
func runningServer(sock string) (version, embedder string, ok bool) {
	r, err := socketClient(sock).Get("http://jrnl/health")
	if err != nil {
		return "", "", false
	}
	defer r.Body.Close()
	b, _ := io.ReadAll(r.Body)
	f := append(strings.Fields(string(b)), "", "") // "jrnl <version> <embedder>"
	return f[1], f[2], true
}

// quitServer stops the server at sock and waits until it has released
// the lock, so the next one can take it.
func quitServer(sock, lockPath string) error {
	if r, err := socketClient(sock).Post("http://jrnl/quit", "", nil); err == nil {
		r.Body.Close()
	}
	lock, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return err
	}
	defer lock.Close()
	for range 50 {
		if syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) == nil {
			return syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
		}
		time.Sleep(100 * time.Millisecond)
	}
	return errors.New("serve: the running server did not quit within 5 s")
}

type server struct {
	embedder      string
	backfillDelay time.Duration
	mu            sync.Mutex // one search at a time: each Store has one connection
	projects      map[string]*served
	qcache        *queryCache
	last          time.Time
	quit          chan struct{}
	quitOnce      sync.Once
	mux           *http.ServeMux
}

const queryCacheSize = 256

type queryCacheEntry struct {
	key string
	vec []float32
}

// queryCache is a bounded LRU cache of query embeddings held by jrnl serve.
type queryCache struct {
	cap   int
	items map[string]*list.Element
	order *list.List
}

func newQueryCache(capacity int) *queryCache {
	return &queryCache{cap: capacity, items: make(map[string]*list.Element, capacity), order: list.New()}
}

func (c *queryCache) get(q string) ([]float32, bool) {
	if c == nil {
		return nil, false
	}
	if el, ok := c.items[q]; ok {
		c.order.MoveToFront(el)
		return el.Value.(queryCacheEntry).vec, true
	}
	return nil, false
}

func (c *queryCache) put(q string, vec []float32) {
	if c == nil || c.cap <= 0 {
		return
	}
	if el, ok := c.items[q]; ok {
		c.order.MoveToFront(el)
		el.Value = queryCacheEntry{q, vec}
		return
	}
	if c.order.Len() >= c.cap {
		last := c.order.Back()
		c.order.Remove(last)
		delete(c.items, last.Value.(queryCacheEntry).key)
	}
	c.items[q] = c.order.PushFront(queryCacheEntry{q, vec})
}

// served is one project's journal and its in-memory index, updated when
// another process has written to the journal.
type served struct {
	s           *Store
	idx         *memIndex
	version     int64
	used        time.Time
	backfilling bool
	retryAt     time.Time // after a failed backfill
}

func newServer() *server {
	sv := &server{embedder: localID, backfillDelay: 2 * time.Second, projects: map[string]*served{}, qcache: newQueryCache(queryCacheSize), last: time.Now(), quit: make(chan struct{})}
	sv.mux = http.NewServeMux()
	sv.mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, "jrnl %s %s\n", version, sv.embedder)
	})
	sv.mux.HandleFunc("POST /quit", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintln(w, "bye")
		sv.stop()
	})
	sv.mux.HandleFunc("GET /search", sv.handleSearch)
	sv.mux.HandleFunc("POST /embed", sv.handleEmbed)
	sv.mux.HandleFunc("POST /query", sv.handleQuery)
	go func() {
		t := time.NewTicker(time.Minute)
		defer t.Stop()
		for {
			select {
			case <-sv.quit:
				return
			case <-t.C:
				sv.mu.Lock()
				idle := time.Since(sv.last) > serveIdle
				sv.unload(time.Now().Add(-projectIdle))
				sv.mu.Unlock()
				if idle {
					sv.stop()
					return
				}
			}
		}
	}()
	return sv
}

func (sv *server) ServeHTTP(w http.ResponseWriter, r *http.Request) { sv.mux.ServeHTTP(w, r) }

func (sv *server) stop() { sv.quitOnce.Do(func() { close(sv.quit) }) }

func (sv *server) handleSearch(w http.ResponseWriter, r *http.Request) {
	t0 := time.Now()
	q, project := r.URL.Query().Get("q"), r.URL.Query().Get("project")
	limit, _ := strconv.Atoi(r.URL.Query().Get("limit"))
	if limit <= 0 {
		limit = 5
	}
	if q == "" || project == "" || project != slug(project) {
		http.Error(w, "give q and project", http.StatusBadRequest)
		return
	}
	sv.mu.Lock()
	defer sv.mu.Unlock()
	sv.last = time.Now()
	// exclude: entries to leave out, so the answer's room goes to others.
	var exclude []string
	if x := r.URL.Query().Get("exclude"); x != "" {
		exclude = strings.Split(x, ",")
	}
	// kind: only entries of that kind, from the best 20.
	kind := r.URL.Query().Get("kind")
	n := limit
	if kind != "" {
		n = max(limit, 20)
	}
	hits, err := sv.search(project, q, n, exclude...)
	if kind != "" && err == nil {
		hits = slices.DeleteFunc(hits, func(h Hit) bool { return h.Entry.Kind != kind })
		hits = hits[:min(limit, len(hits))]
	}
	if errors.Is(err, os.ErrNotExist) {
		http.Error(w, "no journal for "+project, http.StatusNotFound)
		return
	}
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	var out strings.Builder
	printHits(&out, hits)
	w.Header().Set("X-Jrnl-Micros", strconv.FormatInt(time.Since(t0).Microseconds(), 10))
	io.WriteString(w, out.String())
}

// embedQuery embeds q using the in-process model, caching up to 256 recent
// queries in memory. The caller holds sv.mu.
func (sv *server) embedQuery(q string) ([]float32, error) {
	if vec, ok := sv.qcache.get(q); ok {
		return vec, nil
	}
	v, err := local.embed([]string{formatQuery(q)}, false)
	if err != nil {
		return nil, err
	}
	sv.qcache.put(q, v[0])
	return v[0], nil
}

// search runs one fast search of project. The caller holds sv.mu.
func (sv *server) search(project, q string, limit int, exclude ...string) ([]Hit, error) {
	p, err := sv.project(project)
	if err != nil {
		return nil, err
	}
	var qvec []float32
	if v, err := sv.embedQuery(q); err == nil {
		qvec = v
	}
	cands := slices.DeleteFunc(p.idx.rank(q, qvec, nil, ""), func(c candidate) bool { return slices.Contains(exclude, c.id) })
	return p.s.hits(gateCut(cands, qvec != nil, localGate, limit), q)
}

// unload closes the journals last searched before cutoff, skipping any whose
// backfill is still writing to the store. The caller holds sv.mu.
func (sv *server) unload(cutoff time.Time) {
	for name, p := range sv.projects {
		if !p.backfilling && p.used.Before(cutoff) {
			p.s.Close()
			delete(sv.projects, name)
		}
	}
}

// project opens a journal that exists (serving never creates one) and
// brings its index up to date. PRAGMA data_version changes when another
// connection has committed, so a check costs microseconds.
func (sv *server) project(name string) (*served, error) {
	p := sv.projects[name]
	if p == nil {
		if _, err := os.Stat(filepath.Join(journalHome(), name, "journal.db")); err != nil {
			return nil, err
		}
		s, err := Open(name)
		if err != nil {
			return nil, err
		}
		for _, pragma := range []string{`PRAGMA mmap_size = 1073741824`, `PRAGMA cache_size = -131072`} {
			if _, err := s.db.Exec(pragma); err != nil {
				s.Close()
				return nil, err
			}
		}
		p = &served{s: s, version: -1}
		sv.projects[name] = p
	}
	p.used = time.Now()
	var v int64
	if err := p.s.db.QueryRow(`PRAGMA data_version`).Scan(&v); err != nil {
		return nil, err
	}
	if v != p.version {
		ok, err := false, error(nil)
		if p.idx != nil {
			if ok, err = p.idx.current(p.s); err != nil {
				return nil, err
			}
			if ok {
				if err := p.idx.addSince(p.s); err != nil {
					return nil, err
				}
				if err := p.idx.loadVecs(p.s); err != nil {
					return nil, err
				}
				if err := p.idx.syncSuperseded(p.s); err != nil {
					return nil, err
				}
			}
		}
		if !ok {
			idx, err := buildMemIndex(p.s, sv.embedder)
			if err != nil {
				return nil, err
			}
			p.idx = idx
		}
		p.version = v
	}
	if p.idx.missing() > 0 && !p.backfilling && time.Now().After(p.retryAt) {
		p.backfilling = true
		go sv.backfill(p)
	}
	return p, nil
}

// backfill embeds and stores the vectors a journal is waiting for, outside
// the search lock: entries saved by an older jrnl, or before the model was
// downloaded. Searches meanwhile use what is there. It waits a moment first,
// so jrnl add stores its own entry's vector.
func (sv *server) backfill(p *served) {
	if sv.backfillDelay > 0 {
		t := time.NewTimer(sv.backfillDelay)
		select {
		case <-sv.quit:
			t.Stop()
			sv.mu.Lock()
			p.backfilling = false
			sv.mu.Unlock()
			return
		case <-t.C:
		}
	}
	stored := 0
	ps, err := p.s.Pending("", sv.embedder)
	defer func() {
		sv.mu.Lock()
		p.backfilling = false
		if stored > 0 {
			// data_version moves only for other connections' commits, so
			// the index would not see what this one stored.
			p.version = -1
		}
		if len(ps) == 0 && err == nil {
			p.retryAt = time.Now().Add(10 * time.Minute)
		}
		sv.mu.Unlock()
	}()
	for start := 0; err == nil && start < len(ps); start += 16 {
		batch := ps[start:min(start+16, len(ps))]
		texts := make([]string, len(batch))
		for i, x := range batch {
			texts[i] = formatDoc(x.title, x.body)
		}
		vecs, embErr := local.embed(texts, false)
		if embErr != nil {
			err = embErr
			break
		}
		for i, x := range batch {
			if err = p.s.SetVec(x.id, vecs[i], sv.embedder); err != nil {
				break
			}
			stored++
		}
	}
	if err != nil {
		sv.mu.Lock()
		p.retryAt = time.Now().Add(time.Minute)
		sv.mu.Unlock()
	}
	if stored > 0 {
		// A backfill leaves the model's buffer pool at its largest (1.15 GB
		// resident after re-embedding 197 chunks, against about 500 MB);
		// a server that idles for half an hour should give it back.
		local.reset()
		debug.FreeOSMemory()
	}
}

var startOnce sync.Once

// startServer starts jrnl serve in the background, once per process, and
// does not wait for it: it downloads the embedding model if needed and
// embeds the entries that waited for it.
func startServer() {
	startOnce.Do(func() {
		// One of this version, or a newer one, already serves.
		if v, _, ok := runningServer(socketPath()); ok && !older(v, version) {
			return
		}
		exe, err := os.Executable()
		if err != nil {
			return
		}
		cmd := exec.Command(exe, "serve", "--background")
		cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
		if cmd.Start() == nil {
			go cmd.Wait()
		}
	})
}

// embedRequest is what commands send to POST /embed: texts already
// formatted for the model, and the embedder their vectors are stored under.
type embedRequest struct {
	Embedder string   `json:"embedder"`
	Inputs   []string `json:"inputs"`
}

// handleEmbed embeds texts for a command with the model this server holds.
// It refuses a request for another embedder (a server of another version),
// and the command embeds by itself.
func (sv *server) handleEmbed(w http.ResponseWriter, r *http.Request) {
	var req embedRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || len(req.Inputs) == 0 {
		http.Error(w, "give embedder and inputs", http.StatusBadRequest)
		return
	}
	if req.Embedder != sv.embedder {
		http.Error(w, "this server embeds with "+sv.embedder, http.StatusConflict)
		return
	}
	sv.mu.Lock()
	sv.last = time.Now()
	sv.mu.Unlock()
	vecs, err := local.embed(req.Inputs, false)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	json.NewEncoder(w).Encode(vecs)
}

// serverEmbed asks a running jrnl serve to embed inputs with the built-in
// model; ok is false when none answers for it.
func serverEmbed(inputs []string) ([][]float32, bool) {
	body, _ := json.Marshal(embedRequest{Embedder: localID, Inputs: inputs})
	c := socketClient(socketPath())
	c.Timeout = 2 * time.Minute // a reindex sends large batches
	r, err := c.Post("http://jrnl/embed", "application/json", bytes.NewReader(body))
	if err != nil {
		return nil, false
	}
	defer r.Body.Close()
	var vecs [][]float32
	if r.StatusCode != http.StatusOK || json.NewDecoder(r.Body).Decode(&vecs) != nil || len(vecs) != len(inputs) {
		return nil, false
	}
	return vecs, true
}

// handleQuery runs a command's whole text search from memory under the lock.
// It refuses a client of another version or embedder (409), which then
// searches by itself.
func (sv *server) handleQuery(w http.ResponseWriter, r *http.Request) {
	var req query
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Q == "" || req.Project != slug(req.Project) || req.Project == "" {
		http.Error(w, "give project and q", http.StatusBadRequest)
		return
	}
	if req.Version != version {
		http.Error(w, "this server is "+version, http.StatusConflict)
		return
	}
	if req.Embedder != sv.embedder {
		http.Error(w, "this server embeds with "+sv.embedder, http.StatusConflict)
		return
	}
	sv.mu.Lock()
	sv.last = time.Now()
	p, err := sv.project(req.Project)
	var hits []Hit
	var warns []string
	if err == nil {
		hits, warns, err = rankHits(p.s, p.idx, req, sv.embedQuery)
	}
	sv.mu.Unlock()
	if errors.Is(err, os.ErrNotExist) {
		http.Error(w, "no journal for "+req.Project, http.StatusNotFound)
		return
	}
	if errors.Is(err, errNoSession) {
		// The command would fail the same way by itself: it reports
		// this, and does not search again.
		http.Error(w, err.Error(), http.StatusUnprocessableEntity)
		return
	}
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	hits = finishHits(req, hits)
	json.NewEncoder(w).Encode(queryResult{Hits: hits, Warn: warns})
}

// serverQuery asks a running jrnl serve to run a search; ok is false when
// none answers for this version and embedder. err is the search's own failure,
// which the command reports.
func serverQuery(req query) (res queryResult, ok bool, err error) {
	req.Version, req.Embedder = version, localID
	body, _ := json.Marshal(req)
	c := socketClient(socketPath())
	c.Timeout = 5 * time.Second
	r, err := c.Post("http://jrnl/query", "application/json", bytes.NewReader(body))
	if err != nil {
		return res, false, nil
	}
	defer r.Body.Close()
	if r.StatusCode == http.StatusUnprocessableEntity {
		msg, _ := io.ReadAll(r.Body)
		return res, false, errors.New(strings.TrimSpace(string(msg)))
	}
	if r.StatusCode != http.StatusOK || json.NewDecoder(r.Body).Decode(&res) != nil {
		// An older server (often the one before an upgrade, which hooks
		// keep alive) is replaced for the next command.
		if r.StatusCode == http.StatusConflict {
			startServer()
		}
		return res, false, nil
	}
	return res, true, nil
}

// older says server version a is older than b. A build without a release
// number (dev) is older than any release, so an installed release keeps its
// server against a development build. A binary replaces only an older
// server, so two installed versions never take turns replacing each other.
func older(a, b string) bool {
	parse := func(v string) []int {
		var n []int
		for _, p := range strings.Split(strings.TrimPrefix(v, "v"), ".") {
			i, err := strconv.Atoi(p)
			if err != nil {
				return nil
			}
			n = append(n, i)
		}
		return n
	}
	na, nb := parse(a), parse(b)
	switch {
	case nb == nil:
		return false
	case na == nil:
		return true
	}
	return slices.Compare(na, nb) < 0
}
