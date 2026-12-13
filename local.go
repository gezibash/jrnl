package main

import (
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode/utf8"

	"github.com/knights-analytics/hugot"
	"github.com/knights-analytics/hugot/backends"
	"github.com/knights-analytics/hugot/pipelines"
)

// Text is embedded in this process by BAAI/bge-small-en-v1.5, run in pure Go
// (hugot's GoMLX backend). The offline build includes the weights.
// The standard build can fetch them once into the user cache.
//
// On a real journal's 27 reworded questions and 18 unrelated ones
// (2026-11-22, vectors alone, mean pooling): right entry first for 23, in
// the top 5 for all 27, against 24 and 27 for EmbeddingGemma through Ollama
// and 18 and 25 for potion-base-32M; unrelated questions scored lowest of
// the three. With [CLS] pooling, as it runs now, 24 (see embed below).
// About 8 ms a query and 19 ms an entry on Apple M-series with
// GOEXPERIMENT=simd, as releases are built; about twice and six times that
// without.
const (
	localRepo  = "BAAI/bge-small-en-v1.5"
	localRev   = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a" // pinned: main can move
	localModel = "bge-small-en-v1.5"
	// The model card's instruction for search queries; documents go plain.
	localQueryPrefix = "Represent this sentence for searching relevant passages: "
	// The model reads 512 tokens and its tokenizer does not cut the input,
	// so longer text would run past its position table: embed cuts it at
	// this many, after the markers it adds. Keyword search still covers
	// the rest of a long entry. Characters are a poor proxy: of 154 real
	// entries one passed 512 tokens at 1,500 characters, and dense code
	// reaches 667.
	localMaxTokens = 510
	localSize      = "128 MB"
	maxDocChars    = 24000
)

// localID names the vectors this embedder makes. Anything that changes them
// (model, revision, the text recipe) needs a new ID, so search never mixes
// them and `jrnl reindex` redoes the old ones.
var localID = localModel + "@local:" + localRev[:7] + ":cls"

//go:embed MODEL-LICENSE
var modelLicense string

// Both the offline build and the downloader verify these pins.
//
//go:embed model.sha256
var modelHashes string

var localFiles = func() [][3]string {
	var files [][3]string
	for _, line := range strings.Split(strings.TrimSpace(modelHashes), "\n") {
		hash, name, _ := strings.Cut(line, "  ")
		remote := name
		if name == "model.onnx" {
			remote = "onnx/" + name
		}
		files = append(files, [3]string{name, remote, hash})
	}
	return files
}()

// Only the offline executable supplies a model. It never consults a
// download URL or an external model directory at runtime.
var bundledModel fs.FS

func formatDoc(title, text string) string {
	t := title + "\n\n" + text
	if len(t) > maxDocChars {
		t = strings.ToValidUTF8(t[:maxDocChars], "")
	}
	return t
}

func formatQuery(q string) string {
	t := localQueryPrefix + q
	if len(t) > maxDocChars {
		t = strings.ToValidUTF8(t[:maxDocChars], "")
	}
	return t
}

func localDir() string {
	if bundledModel != nil {
		return filepath.Join(journalHome(), ".run", localModel+"-"+localRev[:7])
	}
	if d := os.Getenv("JRNL_MODEL_DIR"); d != "" {
		return d
	}
	c, err := os.UserCacheDir()
	if err != nil {
		c = os.TempDir()
	}
	return filepath.Join(c, "jrnl", "models", localModel+"-"+localRev[:7])
}

// modelsURL is where models are downloaded from; tests point it elsewhere.
func modelsURL() string {
	if u := os.Getenv("JRNL_MODELS_URL"); u != "" {
		return u
	}
	return "https://huggingface.co"
}

// errNoModel: the model is not downloaded, and this command does not
// download it (add and search must not wait minutes for 128 MB). jrnl serve
// downloads it and embeds what waited.
var errNoModel = errors.New("the embedding model is not downloaded yet (`jrnl reindex` downloads it, " + localSize + ", once)")

// localDownloaded reports whether every model file is in place.
func localDownloaded() bool {
	if bundledModel != nil {
		return true
	}
	for _, f := range localFiles {
		if _, err := os.Stat(filepath.Join(localDir(), f[0])); err != nil {
			return false
		}
	}
	return true
}

type localEmbedder struct {
	mu  sync.Mutex // guards s, p and err
	run sync.Mutex // one model call at a time: a search and a backfill share it
	s   *hugot.Session
	p   *pipelines.FeatureExtractionPipeline
	err error
}

var local localEmbedder

// load opens the model once per process, downloading it first if allowed.
// A failed load is not remembered when the files were missing, so a later
// call can download them.
func (l *localEmbedder) load(download bool) (*pipelines.FeatureExtractionPipeline, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.p != nil || l.err != nil {
		return l.p, l.err
	}
	if bundledModel != nil || !localDownloaded() {
		if bundledModel == nil && !download {
			return nil, errNoModel
		}
		if err := fetchModel(localDir()); err != nil {
			return nil, err
		}
	}
	s, err := hugot.NewGoSession(context.Background())
	if err == nil {
		l.s = s
		l.p, err = hugot.NewPipeline(s, hugot.FeatureExtractionConfig{ModelPath: localDir(), Name: localModel,
			OnnxFilename: "model.onnx"})
	}
	if err != nil {
		l.err = fmt.Errorf("load %s from %s: %w", localModel, localDir(), err)
	}
	return l.p, l.err
}

// embed returns a unit vector for each text, already formatted.
func (l *localEmbedder) embed(texts []string, download bool) ([][]float32, error) {
	// Groups of 4 keep a search behind a backfill waiting tens of
	// milliseconds, not hundreds. Each group takes the model under the run
	// lock, so a reset between groups cannot pull it away mid-call.
	out := make([][]float32, 0, len(texts))
	for i := 0; i < len(texts); i += 4 {
		l.run.Lock()
		p, err := l.load(download)
		if err != nil {
			l.run.Unlock()
			return nil, err
		}
		// The model is trained for its first token's state ([CLS]), not the
		// mean: on that set, right entry first for 24 of 27 against 23.
		r, err := p.RunRaw(context.Background(), fitTokens(p, texts[i:min(i+4, len(texts))]))
		l.run.Unlock()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", localModel, err)
		}
		for _, h := range r.HiddenStates {
			out = append(out, normalize(h[0]))
		}
	}
	return out, nil
}

// embedTexts embeds formatted texts through a running jrnl serve when
// available, or in-process otherwise. It starts jrnl serve only when the
// model is already on disk, so add and search never trigger network calls.
func embedTexts(texts []string, serving, download bool) ([][]float32, error) {
	if !serving {
		if vecs, ok := serverEmbed(texts); ok {
			return vecs, nil
		}
		if localDownloaded() {
			defer startServer()
		}
	}
	return local.embed(texts, download)
}

// embedPending embeds entries still missing a vector from localID.
// entryID "" means every entry (reindex). quiet holds back warnings when the
// model has not been downloaded yet.
func embedPending(s *Store, entryID string, serving, download, quiet bool) (embedded, waiting int, lastErr, err error) {
	ps, err := s.Pending(entryID, localID)
	if err != nil {
		return 0, 0, nil, err
	}
	return embedEntries(s, ps, serving, download, quiet)
}

func embedEntries(s *Store, ps []pendingEntry, serving, download, quiet bool) (embedded, waiting int, lastErr, err error) {
	for start := 0; start < len(ps); start += 16 {
		batch := ps[start:min(start+16, len(ps))]
		texts := make([]string, len(batch))
		for i, p := range batch {
			texts[i] = formatDoc(p.title, p.body)
		}
		vecs, embErr := embedTexts(texts, serving, download)
		if embErr != nil {
			waiting += len(ps) - start
			lastErr = embErr
			if !(quiet && errors.Is(embErr, errNoModel)) {
				fmt.Fprintf(os.Stderr, "jrnl: saved without embedding (run `jrnl reindex` later): %v\n", embErr)
			}
			return embedded, waiting, lastErr, nil
		}
		for i, p := range batch {
			if err := s.SetVec(p.id, vecs[i], localID); err != nil {
				return embedded, waiting, lastErr, err
			}
			embedded++
		}
	}
	return embedded, waiting, lastErr, nil
}

// reset closes the model, so the next call loads it again (about 80 ms).
// GoMLX's CPU backend keeps a pool of buffers sized by the longest input it
// has run, which nothing else empties: about 300 MB after re-embedding a
// journal, held for as long as the server lives.
func (l *localEmbedder) reset() {
	l.run.Lock()
	defer l.run.Unlock()
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.s != nil {
		l.s.Destroy()
	}
	l.s, l.p, l.err = nil, nil, nil
}

// fetchModel provisions files from the binary or the pinned download.
// A lock keeps two first launches from copying the same weights.
// Each file is written under a temporary name and renamed when complete.
func fetchModel(dir string) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	lock, err := os.OpenFile(dir+".lock", os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return err
	}
	defer lock.Close()
	if err := syscall.Flock(int(lock.Fd()), syscall.LOCK_EX); err != nil {
		return err
	}
	defer syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
	if bundledModel == nil {
		if localDownloaded() {
			return nil
		}
		fmt.Fprintf(os.Stderr, "jrnl: downloading the embedding model %s (%s, once)\n", localRepo, localSize)
	}
	for _, f := range localFiles {
		dst := filepath.Join(dir, f[0])
		if bundledModel != nil {
			// The cache can be repaired even without connectivity.
			if file, err := os.Open(dst); err == nil {
				h := sha256.New()
				_, err = io.Copy(h, file)
				file.Close()
				if err == nil && hex.EncodeToString(h.Sum(nil)) == f[2] {
					continue
				}
			}
		} else if _, err := os.Stat(dst); err == nil {
			continue
		}
		src, err := openModelFile(f[0], f[1])
		if err != nil {
			return err
		}
		tmp, err := os.CreateTemp(dir, f[0]+".part-*")
		if err != nil {
			src.Close()
			return err
		}
		h := sha256.New()
		_, err = io.Copy(io.MultiWriter(tmp, h), src)
		src.Close()
		if cerr := tmp.Close(); err == nil {
			err = cerr
		}
		if got := hex.EncodeToString(h.Sum(nil)); err == nil && got != f[2] {
			err = fmt.Errorf("got a file with SHA-256 %s, want %s", got, f[2])
		}
		if err == nil {
			err = os.Rename(tmp.Name(), dst)
		}
		if err != nil {
			os.Remove(tmp.Name())
			return fmt.Errorf("install %s: %w", f[0], err)
		}
	}
	return nil
}

func openModelFile(name, remote string) (io.ReadCloser, error) {
	if bundledModel != nil {
		return bundledModel.Open(name)
	}
	url := fmt.Sprintf("%s/%s/resolve/%s/%s", modelsURL(), localRepo, localRev, remote)
	hc := &http.Client{Timeout: 15 * time.Minute}
	r, err := hc.Get(url)
	if err != nil {
		return nil, fmt.Errorf("download %s: %w", remote, err)
	}
	if r.StatusCode != http.StatusOK {
		r.Body.Close()
		return nil, fmt.Errorf("download %s: HTTP %d", url, r.StatusCode)
	}
	return r.Body, nil
}

// fitTokens cuts each text to the model's window. The tokenizer gives no
// token positions, so a text over the window is cut where its token count
// says, counted again, and shortened until it fits (about two rounds; only
// long texts pay).
func fitTokens(p *pipelines.FeatureExtractionPipeline, texts []string) []string {
	// WordPiece produces at most one token per byte, so short inputs cannot
	// exceed localMaxTokens and skip the extra tokenization pass.
	anyLong := false
	for _, t := range texts {
		if len(t) > localMaxTokens {
			anyLong = true
			break
		}
	}
	if !anyLong {
		return texts
	}
	count := func(xs []string) []int {
		batch := backends.NewBatch(len(xs))
		defer batch.Destroy()
		backends.TokenizeInputs(batch, p.Model.Tokenizer, xs)
		n := make([]int, len(xs))
		for i, in := range batch.Input {
			n[i] = len(in.TokenIDs)
		}
		return n
	}
	limit := localMaxTokens + 2 // with the [CLS] and [SEP] markers
	var out []string
	for i, n := range count(texts) {
		t := texts[i]
		for n > limit {
			cut := len(t) * (limit - 8) / n
			for cut > 0 && !utf8.RuneStart(t[cut]) {
				cut--
			}
			t = t[:cut]
			n = count([]string{t})[0]
		}
		if t != texts[i] {
			if out == nil {
				out = slices.Clone(texts)
			}
			out[i] = t
		}
	}
	if out == nil {
		return texts
	}
	return out
}

func normalize(v []float32) []float32 {
	var sum float64
	for _, f := range v {
		sum += float64(f) * float64(f)
	}
	if sum == 0 {
		return v
	}
	n := float32(1 / math.Sqrt(sum))
	for i := range v {
		v[i] *= n
	}
	return v
}

func dot(a, b []float32) float32 {
	var s float32
	for i := range a {
		if i >= len(b) {
			break
		}
		s += a[i] * b[i]
	}
	return s
}
