package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestCompareVersion(t *testing.T) {
	cases := []struct {
		a, b string
		want int
	}{
		{"dev", "5.0.0", -1},
		{"5.0.0", "dev", 1},
		{"dev", "custom", 0},
		{"v5.0.0", "5.0.0", 0},
		{"5.0.0", "5.0.1", -1},
		{"5.0.1", "5.0.0", 1},
		{"5.1.0-beta.1", "5.1.0-beta.2", -1},
		{"5.1.0-beta.2", "5.1.0-beta.10", -1},
		{"5.1.0-beta.10", "5.1.0-rc.1", -1},
		{"5.1.0-rc.1", "5.1.0", -1},
		{"5.1.0+build1", "5.1.0+build2", 0},
	}
	for _, tc := range cases {
		if got := compareVersion(tc.a, tc.b); got != tc.want {
			t.Errorf("compareVersion(%q, %q) = %d, want %d", tc.a, tc.b, got, tc.want)
		}
	}
}

func TestFetchLatestReleaseChannels(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/repos/gezibash/jrnl/releases" {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode([]ghRelease{
			{TagName: "v9.0.0", Draft: true, HTMLURL: "https://example.test/draft"},
			{TagName: "v5.1.0-beta.2", Prerelease: true, HTMLURL: "https://example.test/beta2"},
			{TagName: "v5.1.0-beta.10", Prerelease: true, HTMLURL: "https://example.test/beta10"},
			{TagName: "v5.0.0", HTMLURL: "https://example.test/500"},
			{TagName: "v5.0.1", HTMLURL: "https://example.test/501"},
		})
	}))
	defer srv.Close()
	t.Setenv("JRNL_UPDATE_URL", srv.URL)

	mainRel, err := fetchLatestRelease(channelMain, 5*time.Second)
	if err != nil {
		t.Fatalf("main release: %v", err)
	}
	if mainRel.Version != "5.0.1" {
		t.Errorf("main version = %q, want 5.0.1", mainRel.Version)
	}

	betaRel, err := fetchLatestRelease(channelBeta, 5*time.Second)
	if err != nil {
		t.Fatalf("beta release: %v", err)
	}
	if betaRel.Version != "5.1.0-beta.10" {
		t.Errorf("beta version = %q, want 5.1.0-beta.10", betaRel.Version)
	}
}

func makeTestTarGz(t *testing.T, payload []byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	hdr := &tar.Header{
		Name: "jrnl",
		Mode: 0o755,
		Size: int64(len(payload)),
	}
	if err := tw.WriteHeader(hdr); err != nil {
		t.Fatal(err)
	}
	if _, err := tw.Write(payload); err != nil {
		t.Fatal(err)
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestInstallBinaryRelease(t *testing.T) {
	newBin := []byte("#!/bin/sh\necho jrnl 5.0.1\n")
	tgz := makeTestTarGz(t, newBin)
	sumBytes := sha256.Sum256(tgz)
	validSum := hex.EncodeToString(sumBytes[:])
	assetName := fmt.Sprintf("jrnl_5.0.1_%s_%s.tar.gz", runtime.GOOS, runtime.GOARCH)

	currentSum := validSum
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/asset":
			_, _ = w.Write(tgz)
		case "/sums":
			fmt.Fprintf(w, "%s  %s\n", currentSum, assetName)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	dstDir := t.TempDir()
	dstPath := filepath.Join(dstDir, "jrnl")
	if err := os.WriteFile(dstPath, []byte("old-binary"), 0o755); err != nil {
		t.Fatal(err)
	}

	rel := ghRelease{
		TagName: "v5.0.1",
		Version: "5.0.1",
		Assets: []ghAsset{
			{Name: assetName, BrowserDownloadURL: srv.URL + "/asset"},
			{Name: "checksums.txt", BrowserDownloadURL: srv.URL + "/sums"},
		},
	}

	// Bad checksum must abort and leave the original binary intact.
	currentSum = strings.Repeat("0", 64)
	if err := installBinaryRelease(dstPath, rel); err == nil {
		t.Fatal("expected error on checksum mismatch, got nil")
	}
	gotOld, _ := os.ReadFile(dstPath)
	if string(gotOld) != "old-binary" {
		t.Fatalf("bad checksum modified binary: got %q", gotOld)
	}

	// Valid checksum replaces the binary atomically with executable permissions.
	currentSum = validSum
	if err := installBinaryRelease(dstPath, rel); err != nil {
		t.Fatalf("installBinaryRelease: %v", err)
	}
	gotNew, err := os.ReadFile(dstPath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(gotNew, newBin) {
		t.Fatalf("installed binary = %q, want %q", gotNew, newBin)
	}
	info, err := os.Stat(dstPath)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode()&0o111 == 0 {
		t.Errorf("installed binary mode %v is not executable", info.Mode())
	}

	// Failing smoke test (even with valid checksum) aborts before swap.
	badBin := []byte("#!/bin/sh\nexit 1\n")
	badTgz := makeTestTarGz(t, badBin)
	badSum := sha256.Sum256(badTgz)
	tgz = badTgz
	currentSum = hex.EncodeToString(badSum[:])
	if err := os.WriteFile(dstPath, []byte("old-binary"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := installBinaryRelease(dstPath, rel); err == nil {
		t.Fatal("expected error when new binary fails smoke check")
	}
	gotAfterBad, _ := os.ReadFile(dstPath)
	if string(gotAfterBad) != "old-binary" {
		t.Fatalf("failed smoke test touched binary: got %q", gotAfterBad)
	}
}

func TestInstallBinaryPostSwapRollback(t *testing.T) {
	newBin := []byte("#!/bin/sh\necho jrnl 5.0.1\n")
	tgz := makeTestTarGz(t, newBin)
	sumBytes := sha256.Sum256(tgz)
	sum := hex.EncodeToString(sumBytes[:])
	assetName := fmt.Sprintf("jrnl_5.0.1_%s_%s.tar.gz", runtime.GOOS, runtime.GOARCH)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/asset":
			_, _ = w.Write(tgz)
		case "/sums":
			fmt.Fprintf(w, "%s  %s\n", sum, assetName)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	dstDir := t.TempDir()
	dstPath := filepath.Join(dstDir, "jrnl")
	if err := os.WriteFile(dstPath, []byte("old-binary"), 0o755); err != nil {
		t.Fatal(err)
	}

	origVerify := verifyBinaryFn
	t.Cleanup(func() { verifyBinaryFn = origVerify })
	calls := 0
	verifyBinaryFn = func(binPath, wantVersion string) error {
		calls++
		if calls == 1 {
			return nil // pre-swap passes
		}
		return errors.New("post-swap failure")
	}

	rel := ghRelease{
		TagName: "v5.0.1",
		Version: "5.0.1",
		Assets: []ghAsset{
			{Name: assetName, BrowserDownloadURL: srv.URL + "/asset"},
			{Name: "checksums.txt", BrowserDownloadURL: srv.URL + "/sums"},
		},
	}
	err := installBinaryRelease(dstPath, rel)
	if err == nil || !strings.Contains(err.Error(), "rolled back") {
		t.Fatalf("want rollback error, got %v", err)
	}
	got, _ := os.ReadFile(dstPath)
	if string(got) != "old-binary" {
		t.Fatalf("post-swap failure did not roll back binary: got %q", got)
	}
	if _, err := os.Stat(filepath.Join(dstDir, ".jrnl.prev")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf(".jrnl.prev leftover after rollback: %v", err)
	}
}

func TestDetectInstallMethod(t *testing.T) {
	cases := []struct {
		path string
		want installMethod
	}{
		{"/opt/homebrew/Cellar/jrnl/5.0.0/bin/jrnl", installHomebrew},
		{"/Users/zim/.local/share/mise/installs/github-gezibash-jrnl/5.0.0/jrnl", installMise},
		{"/Users/zim/.local/bin/jrnl", installBinary},
	}
	for _, tc := range cases {
		if got := detectInstallMethod(tc.path); got != tc.want {
			t.Errorf("detectInstallMethod(%q) = %q, want %q", tc.path, got, tc.want)
		}
	}
}

func TestUpdateNotice(t *testing.T) {
	st := updateState{
		Channel:       channelMain,
		CheckedAt:     time.Now().UTC(),
		LatestVersion: "5.0.1",
	}
	if msg := formatUpdateNotice("5.0.0", channelMain, st); !strings.Contains(msg, "v5.0.0 -> v5.0.1 (main)") {
		t.Errorf("unexpected notice: %q", msg)
	}
	if msg := formatUpdateNotice("5.0.1", channelMain, st); msg != "" {
		t.Errorf("expected empty notice when up to date, got %q", msg)
	}
	if msg := formatUpdateNotice("5.0.0", channelBeta, st); msg != "" {
		t.Errorf("expected empty notice on channel mismatch, got %q", msg)
	}
}

func TestResolveUpdatedBinary(t *testing.T) {
	if got := resolveUpdatedBinary(installBinary, "/usr/local/bin/jrnl", "/Users/zim/.local/bin/jrnl"); got != "/Users/zim/.local/bin/jrnl" {
		t.Errorf("installBinary = %q, want realExe", got)
	}
	if got := resolveUpdatedBinary(installHomebrew, "/opt/homebrew/bin/jrnl", "/opt/homebrew/Cellar/jrnl/5.0.0/bin/jrnl"); got != "/opt/homebrew/bin/jrnl" {
		t.Errorf("installHomebrew = %q, want stable symlink", got)
	}
}

func TestRestartServerAfterUpdate(t *testing.T) {
	origStart := startServeCmdFn
	t.Cleanup(func() { startServeCmdFn = origStart })

	var startedBin string
	startServeCmdFn = func(bin string) error {
		startedBin = bin
		return nil
	}

	// Case 1: no server running -> do not start one.
	idleSock := filepath.Join(t.TempDir(), "jrnl.sock")
	restarted, err := restartServerAfterUpdate(idleSock, "/path/to/new/jrnl")
	if err != nil {
		t.Fatalf("idle restartServerAfterUpdate: %v", err)
	}
	if restarted || startedBin != "" {
		t.Fatalf("expected no restart when server is not running (restarted=%v, bin=%q)", restarted, startedBin)
	}

	// Case 2: server running -> posts /quit and starts new binary.
	runDir := t.TempDir()
	sock := filepath.Join(runDir, "jrnl.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()

	quitCh := make(chan struct{})
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintln(w, "jrnl 5.0.0 bge-small-en-v1.5")
	})
	mux.HandleFunc("/quit", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		close(quitCh)
	})
	srv := &http.Server{Handler: mux}
	go srv.Serve(ln)
	defer srv.Close()

	restarted, err = restartServerAfterUpdate(sock, "/path/to/new/jrnl")
	if err != nil {
		t.Fatalf("running restartServerAfterUpdate: %v", err)
	}
	select {
	case <-quitCh:
	default:
		t.Fatal("expected /quit to be called on old server")
	}
	if !restarted {
		t.Fatal("expected restarted=true when server was running")
	}
	if startedBin != "/path/to/new/jrnl" {
		t.Fatalf("started binary = %q, want /path/to/new/jrnl", startedBin)
	}
}
