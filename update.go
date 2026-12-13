package main

import (
	"archive/tar"
	"bufio"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	channelMain        = "main"
	channelBeta        = "beta"
	updateCheckEvery   = 24 * time.Hour
	updateBgTimeout    = 4 * time.Second
	updateFgTimeout    = 15 * time.Second
	githubReleasesPath = "/repos/gezibash/jrnl/releases?per_page=30"
)

type semver struct {
	major, minor, patch int
	pre                 []string
}

func parseSemver(v string) (semver, bool) {
	s := strings.TrimPrefix(strings.TrimSpace(v), "v")
	if i := strings.IndexByte(s, '+'); i >= 0 {
		s = s[:i]
	}
	var pre []string
	if i := strings.IndexByte(s, '-'); i >= 0 {
		if i+1 >= len(s) {
			return semver{}, false
		}
		pre = strings.Split(s[i+1:], ".")
		for _, p := range pre {
			if p == "" {
				return semver{}, false
			}
		}
		s = s[:i]
	}
	parts := strings.Split(s, ".")
	if len(parts) != 3 {
		return semver{}, false
	}
	nums := make([]int, 3)
	for i, p := range parts {
		n, err := strconv.Atoi(p)
		if err != nil || n < 0 {
			return semver{}, false
		}
		nums[i] = n
	}
	return semver{major: nums[0], minor: nums[1], patch: nums[2], pre: pre}, true
}

func isPrerelease(v string) bool {
	sv, ok := parseSemver(v)
	return ok && len(sv.pre) > 0
}

// compareVersion compares two SemVer 2.0 strings. Invalid/dev versions sort
// strictly below any parsed release so development builds never replace an
// installed release server.
func compareVersion(a, b string) int {
	sa, oka := parseSemver(a)
	sb, okb := parseSemver(b)
	switch {
	case !oka && !okb:
		return 0
	case !oka:
		return -1
	case !okb:
		return 1
	}
	for _, pair := range [3][2]int{
		{sa.major, sb.major},
		{sa.minor, sb.minor},
		{sa.patch, sb.patch},
	} {
		if pair[0] < pair[1] {
			return -1
		}
		if pair[0] > pair[1] {
			return 1
		}
	}
	if len(sa.pre) == 0 && len(sb.pre) == 0 {
		return 0
	}
	if len(sa.pre) == 0 {
		return 1
	}
	if len(sb.pre) == 0 {
		return -1
	}
	for i := 0; i < len(sa.pre) && i < len(sb.pre); i++ {
		if c := comparePreID(sa.pre[i], sb.pre[i]); c != 0 {
			return c
		}
	}
	if len(sa.pre) < len(sb.pre) {
		return -1
	}
	if len(sa.pre) > len(sb.pre) {
		return 1
	}
	return 0
}

func comparePreID(a, b string) int {
	if a == b {
		return 0
	}
	na, erra := strconv.Atoi(a)
	nb, errb := strconv.Atoi(b)
	switch {
	case erra == nil && errb == nil:
		if na < nb {
			return -1
		}
		return 1
	case erra == nil:
		return -1 // numeric identifiers have lower precedence than alphanumeric
	case errb == nil:
		return 1
	case a < b:
		return -1
	default:
		return 1
	}
}

type updateState struct {
	Channel       string    `json:"channel,omitempty"`
	CheckedAt     time.Time `json:"checked_at,omitempty"`
	LatestVersion string    `json:"latest_version,omitempty"`
	LatestURL     string    `json:"latest_url,omitempty"`
}

func updateStatePath() string { return filepath.Join(journalHome(), ".run", "update.json") }
func updateLockPath() string  { return filepath.Join(journalHome(), ".run", "update.lock") }

func loadUpdateState() updateState {
	b, err := os.ReadFile(updateStatePath())
	if err != nil {
		return updateState{}
	}
	var st updateState
	_ = json.Unmarshal(b, &st)
	return st
}

func saveUpdateState(st updateState) error {
	p := updateStatePath()
	dir := filepath.Dir(p)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	b, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	tmp, err := os.CreateTemp(dir, "update-*.json")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			os.Remove(tmpPath)
		}
	}()
	if _, err := tmp.Write(b); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, p); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func resolveChannel(flagVal string, st updateState) (string, error) {
	ch := strings.TrimSpace(strings.ToLower(flagVal))
	if ch == "" {
		ch = strings.TrimSpace(strings.ToLower(os.Getenv("JRNL_CHANNEL")))
	}
	if ch == "" {
		ch = strings.TrimSpace(strings.ToLower(st.Channel))
	}
	if ch == "" {
		if isPrerelease(version) {
			ch = channelBeta
		} else {
			ch = channelMain
		}
	}
	if ch != channelMain && ch != channelBeta {
		return "", fmt.Errorf("unknown release channel %q (want main or beta)", ch)
	}
	return ch, nil
}

func updateBaseURL() string {
	if u := strings.TrimRight(os.Getenv("JRNL_UPDATE_URL"), "/"); u != "" {
		return u
	}
	return "https://api.github.com"
}

type ghAsset struct {
	Name               string `json:"name"`
	BrowserDownloadURL string `json:"browser_download_url"`
}

type ghRelease struct {
	TagName    string    `json:"tag_name"`
	Version    string    `json:"-"`
	HTMLURL    string    `json:"html_url"`
	Draft      bool      `json:"draft"`
	Prerelease bool      `json:"prerelease"`
	Assets     []ghAsset `json:"assets"`
}

func fetchLatestRelease(channel string, timeout time.Duration) (ghRelease, error) {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, updateBaseURL()+githubReleasesPath, nil)
	if err != nil {
		return ghRelease{}, err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("User-Agent", "jrnl/"+version)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return ghRelease{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return ghRelease{}, fmt.Errorf("github releases returned HTTP %d", resp.StatusCode)
	}
	var releases []ghRelease
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&releases); err != nil {
		return ghRelease{}, fmt.Errorf("decode releases: %w", err)
	}
	var best ghRelease
	found := false
	for _, r := range releases {
		if r.Draft {
			continue
		}
		pre := r.Prerelease || isPrerelease(r.TagName)
		if channel == channelMain && pre {
			continue
		}
		if _, ok := parseSemver(r.TagName); !ok {
			continue
		}
		r.Version = strings.TrimPrefix(r.TagName, "v")
		if !found || compareVersion(best.Version, r.Version) < 0 {
			best = r
			found = true
		}
	}
	if !found {
		return ghRelease{}, fmt.Errorf("no %s releases found", channel)
	}
	return best, nil
}

type installMethod string

const (
	installHomebrew installMethod = "homebrew"
	installMise     installMethod = "mise"
	installBinary   installMethod = "binary"
)

func detectInstallMethod(exePath string) installMethod {
	real, err := filepath.EvalSymlinks(exePath)
	if err != nil {
		real = exePath
	}
	slash := filepath.ToSlash(real)
	switch {
	case strings.Contains(slash, "/Cellar/jrnl/"):
		return installHomebrew
	case strings.Contains(slash, "/mise/installs/"):
		return installMise
	default:
		return installBinary
	}
}

func isTTY(f *os.File) bool {
	info, err := f.Stat()
	return err == nil && (info.Mode()&os.ModeCharDevice) != 0
}

// maybeNotifyUpdate prints a non-blocking update notice to stderr on TTY runs
// when a cached newer release exists for the active channel, and refreshes the
// cache in a detached background process once per 24 hours.
func maybeNotifyUpdate(cmdName string) {
	if bundledModel != nil {
		return
	}
	switch cmdName {
	case "update", "serve", "version", "--version", "help", "-h", "--help":
		return
	}
	if os.Getenv("JRNL_NO_UPDATE_CHECK") != "" || os.Getenv("CI") != "" || version == "dev" || !isTTY(os.Stderr) {
		return
	}
	st := loadUpdateState()
	ch, err := resolveChannel("", st)
	if err != nil {
		ch = channelMain
	}
	if msg := formatUpdateNotice(version, ch, st); msg != "" {
		fmt.Fprint(os.Stderr, msg)
	}
	if st.CheckedAt.IsZero() || time.Since(st.CheckedAt) >= updateCheckEvery || st.Channel != ch {
		spawnBackgroundUpdateCheck()
	}
}

func formatUpdateNotice(curVersion, channel string, st updateState) string {
	if st.LatestVersion == "" || st.Channel != channel {
		return ""
	}
	if compareVersion(curVersion, st.LatestVersion) >= 0 {
		return ""
	}
	return fmt.Sprintf("\njrnl: update available v%s -> v%s (%s). Run `jrnl update` to install.\n",
		strings.TrimPrefix(curVersion, "v"), strings.TrimPrefix(st.LatestVersion, "v"), channel)
}

func spawnBackgroundUpdateCheck() {
	exe, err := os.Executable()
	if err != nil {
		return
	}
	cmd := exec.Command(exe, "update", "--check-bg")
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := cmd.Start(); err == nil {
		_ = cmd.Process.Release()
	}
}

func cmdUpdate(args []string) error {
	if bundledModel != nil {
		return fmt.Errorf("offline build: replace the binary to update jrnl")
	}
	fs := flag.NewFlagSet("update", flag.ContinueOnError)
	fs.Usage = func() { fmt.Fprint(os.Stderr, usage()) }
	channelFlag := fs.String("channel", "", "")
	check := fs.Bool("check", false, "")
	yes := fs.Bool("yes", false, "")
	noBackup := fs.Bool("no-backup", false, "")
	checkBg := fs.Bool("check-bg", false, "")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	if *checkBg {
		runBackgroundUpdateCheck()
		return nil
	}

	st := loadUpdateState()
	ch, err := resolveChannel(*channelFlag, st)
	if err != nil {
		return err
	}
	if *channelFlag != "" && st.Channel != ch {
		st.Channel = ch
		st.LatestVersion = ""
		st.LatestURL = ""
		_ = saveUpdateState(st)
	}

	rel, err := fetchLatestRelease(ch, updateFgTimeout)
	if err != nil {
		return err
	}
	st.Channel = ch
	st.CheckedAt = time.Now().UTC()
	st.LatestVersion = rel.Version
	st.LatestURL = rel.HTMLURL
	_ = saveUpdateState(st)

	cur := strings.TrimPrefix(version, "v")
	isNewer := compareVersion(version, rel.Version) < 0
	channelSwitch := *channelFlag != "" && cur != rel.Version
	if !isNewer && !channelSwitch {
		fmt.Printf("jrnl %s is up to date (%s channel)\n", version, ch)
		return nil
	}
	if *check {
		fmt.Printf("update available: v%s -> v%s (%s)\n%s\n", cur, rel.Version, ch, rel.HTMLURL)
		return nil
	}

	exe, err := os.Executable()
	if err != nil {
		return err
	}
	realExe, err := filepath.EvalSymlinks(exe)
	if err != nil {
		realExe = exe
	}
	method := detectInstallMethod(realExe)
	if method == installHomebrew && ch == channelBeta {
		return fmt.Errorf("homebrew only tracks the main channel; for beta v%s run: mise use -g github:gezibash/jrnl@%s", rel.Version, rel.Version)
	}

	if !*yes {
		fmt.Printf("Update jrnl v%s -> v%s (%s, via %s)? [Y/n] ", cur, rel.Version, ch, method)
		line, _ := bufio.NewReader(os.Stdin).ReadString('\n')
		ans := strings.TrimSpace(strings.ToLower(line))
		if ans != "" && ans != "y" && ans != "yes" {
			fmt.Println("cancelled")
			return nil
		}
	}

	if !*noBackup {
		paths, err := BackupAll()
		if err != nil {
			return fmt.Errorf("backup failed, update aborted: %w", err)
		}
		fmt.Printf("backed up %d journal(s)\n", len(paths))
	}

	switch method {
	case installHomebrew:
		if err := runStreamed("brew", "update"); err != nil {
			return err
		}
		if err := runStreamed("brew", "upgrade", "gezibash/tap/jrnl"); err != nil {
			return err
		}
	case installMise:
		if err := runStreamed("mise", "use", "-g", "github:gezibash/jrnl@"+rel.Version); err != nil {
			if cur != "" && cur != "dev" {
				fmt.Fprintf(os.Stderr, "jrnl: update failed, rolling back mise to %s\n", cur)
				_ = runStreamed("mise", "use", "-g", "github:gezibash/jrnl@"+cur)
			}
			return err
		}
	case installBinary:
		if err := installBinaryRelease(realExe, rel); err != nil {
			return err
		}
	}

	sock := socketPath()
	newBin := resolveUpdatedBinary(method, exe, realExe)
	restarted, rerr := restartServerAfterUpdate(sock, newBin)
	if rerr != nil {
		fmt.Fprintf(os.Stderr, "jrnl: warning: could not restart jrnl serve: %v\n", rerr)
	} else if restarted {
		fmt.Println("restarted jrnl serve")
	}
	fmt.Printf("updated jrnl to v%s (%s)\n", rel.Version, ch)
	return nil
}

func resolveUpdatedBinary(method installMethod, origExe, realExe string) string {
	switch method {
	case installMise:
		if out, err := exec.Command("mise", "which", "jrnl").Output(); err == nil {
			if p := strings.TrimSpace(string(out)); p != "" {
				return p
			}
		}
		if p, err := exec.LookPath("jrnl"); err == nil {
			return p
		}
		return origExe
	case installHomebrew:
		if !strings.Contains(filepath.ToSlash(origExe), "/Cellar/jrnl/") {
			return origExe
		}
		if p, err := exec.LookPath("jrnl"); err == nil {
			return p
		}
		return origExe
	default:
		return realExe
	}
}

var startServeCmdFn = func(bin string) error {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, bin, "serve", "--background").CombinedOutput()
	if err != nil {
		return fmt.Errorf("%s serve --background: %w (%s)", bin, err, strings.TrimSpace(string(out)))
	}
	return nil
}

// restartServerAfterUpdate restarts jrnl serve using newBin only when a server
// was already running before the update. If no server is running it leaves RAM
// untouched and returns (false, nil).
func restartServerAfterUpdate(sock, newBin string) (bool, error) {
	if _, _, ok := runningServer(sock); !ok {
		return false, nil
	}
	lockPath := filepath.Join(filepath.Dir(sock), "jrnl.lock")
	if err := quitServer(sock, lockPath); err != nil {
		return false, err
	}
	if err := startServeCmdFn(newBin); err != nil {
		return false, err
	}
	return true, nil
}

func updateStatus() (on bool, what, how string) {
	if bundledModel != nil {
		return false, "offline build", ""
	}
	if os.Getenv("JRNL_NO_UPDATE_CHECK") != "" {
		return false, "disabled (JRNL_NO_UPDATE_CHECK)", ""
	}
	st := loadUpdateState()
	ch, err := resolveChannel("", st)
	if err != nil {
		ch = channelMain
	}
	what = version + " (" + ch + " channel)"
	if st.LatestVersion != "" && st.Channel == ch && compareVersion(version, st.LatestVersion) < 0 {
		how = "v" + strings.TrimPrefix(st.LatestVersion, "v") + " available (`jrnl update`)"
	}
	return true, what, how
}

func runBackgroundUpdateCheck() {
	lockPath := updateLockPath()
	_ = os.MkdirAll(filepath.Dir(lockPath), 0o700)
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return
	}
	defer f.Close()
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		return
	}
	defer syscall.Flock(int(f.Fd()), syscall.LOCK_UN)

	st := loadUpdateState()
	ch, err := resolveChannel("", st)
	if err != nil {
		return
	}
	if !st.CheckedAt.IsZero() && time.Since(st.CheckedAt) < updateCheckEvery && st.Channel == ch {
		return
	}
	rel, err := fetchLatestRelease(ch, updateBgTimeout)
	if err != nil {
		return
	}
	st.Channel = ch
	st.CheckedAt = time.Now().UTC()
	st.LatestVersion = rel.Version
	st.LatestURL = rel.HTMLURL
	_ = saveUpdateState(st)
}

func runStreamed(name string, args ...string) error {
	c := exec.Command(name, args...)
	c.Stdout = os.Stdout
	c.Stderr = os.Stderr
	c.Stdin = os.Stdin
	return c.Run()
}

func installBinaryRelease(dstPath string, rel ghRelease) error {
	assetName := fmt.Sprintf("jrnl_%s_%s_%s.tar.gz", rel.Version, runtime.GOOS, runtime.GOARCH)
	var assetURL, sumsURL string
	for _, a := range rel.Assets {
		switch a.Name {
		case assetName:
			assetURL = a.BrowserDownloadURL
		case "checksums.txt":
			sumsURL = a.BrowserDownloadURL
		}
	}
	if assetURL == "" {
		return fmt.Errorf("release v%s has no asset %s", rel.Version, assetName)
	}
	if sumsURL == "" {
		return fmt.Errorf("release v%s has no checksums.txt", rel.Version)
	}

	tmpDir, err := os.MkdirTemp("", "jrnl-update-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmpDir)

	tarPath := filepath.Join(tmpDir, assetName)
	sumsPath := filepath.Join(tmpDir, "checksums.txt")
	if err := downloadToFile(assetURL, tarPath, 60*time.Second); err != nil {
		return err
	}
	if err := downloadToFile(sumsURL, sumsPath, 30*time.Second); err != nil {
		return err
	}

	wantSum, err := lookupChecksum(sumsPath, assetName)
	if err != nil {
		return err
	}
	gotSum, err := fileSHA256(tarPath)
	if err != nil {
		return err
	}
	if !strings.EqualFold(gotSum, wantSum) {
		return fmt.Errorf("checksum mismatch for %s: got %s, want %s", assetName, gotSum, wantSum)
	}

	return extractAndReplaceBinary(tarPath, dstPath, rel.Version)
}

func downloadToFile(rawURL, dst string, timeout time.Duration) error {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "jrnl/"+version)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("download %s: HTTP %d", rawURL, resp.StatusCode)
	}
	f, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	_, copyErr := io.Copy(f, io.LimitReader(resp.Body, 256<<20))
	closeErr := f.Close()
	if copyErr != nil {
		return copyErr
	}
	return closeErr
}

func lookupChecksum(sumsPath, assetName string) (string, error) {
	b, err := os.ReadFile(sumsPath)
	if err != nil {
		return "", err
	}
	for _, line := range strings.Split(string(b), "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 && strings.TrimPrefix(fields[1], "*") == assetName {
			return fields[0], nil
		}
	}
	return "", fmt.Errorf("%s not listed in checksums.txt", assetName)
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

var verifyBinaryFn = verifyBinary

func verifyBinary(binPath, wantVersion string) error {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, binPath, "version").CombinedOutput()
	if err != nil {
		return fmt.Errorf("%s version failed: %w (%s)", binPath, err, strings.TrimSpace(string(out)))
	}
	s := strings.TrimSpace(string(out))
	if !strings.HasPrefix(s, "jrnl ") {
		return fmt.Errorf("unexpected version output: %q", s)
	}
	if wantVersion != "" {
		want := strings.TrimPrefix(wantVersion, "v")
		if !strings.Contains(s, want) {
			return fmt.Errorf("version mismatch: got %q, want %s", s, want)
		}
	}
	return nil
}

func copyFile(src, dst string, mode os.FileMode) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp, err := os.CreateTemp(filepath.Dir(dst), ".jrnl-prev-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			os.Remove(tmpPath)
		}
	}()
	if _, err := io.Copy(tmp, io.LimitReader(in, 256<<20)); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Chmod(mode); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, dst); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func extractAndReplaceBinary(tarPath, dstPath, wantVersion string) error {
	f, err := os.Open(tarPath)
	if err != nil {
		return err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	defer gz.Close()

	tr := tar.NewReader(gz)
	dstDir := filepath.Dir(dstPath)
	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return err
		}
		if hdr.Typeflag != tar.TypeReg || filepath.Base(hdr.Name) != "jrnl" {
			continue
		}
		tmp, err := os.CreateTemp(dstDir, ".jrnl-new-*")
		if err != nil {
			return err
		}
		tmpPath := tmp.Name()
		cleanup := true
		defer func() {
			if cleanup {
				os.Remove(tmpPath)
			}
		}()
		if _, err := io.Copy(tmp, io.LimitReader(tr, 256<<20)); err != nil {
			tmp.Close()
			return err
		}
		if err := tmp.Chmod(0o755); err != nil {
			tmp.Close()
			return err
		}
		if err := tmp.Close(); err != nil {
			return err
		}
		if err := verifyBinaryFn(tmpPath, wantVersion); err != nil {
			return fmt.Errorf("new binary failed verification: %w", err)
		}
		prevPath := ""
		if _, err := os.Stat(dstPath); err == nil {
			prevPath = filepath.Join(dstDir, ".jrnl.prev")
			if err := copyFile(dstPath, prevPath, 0o755); err != nil {
				return fmt.Errorf("backup previous binary: %w", err)
			}
		}
		if err := os.Rename(tmpPath, dstPath); err != nil {
			if prevPath != "" {
				os.Remove(prevPath)
			}
			return err
		}
		cleanup = false
		if err := verifyBinaryFn(dstPath, wantVersion); err != nil {
			if prevPath != "" {
				if rerr := os.Rename(prevPath, dstPath); rerr != nil {
					return fmt.Errorf("post-install verification failed (%w) and rollback failed (%v)", err, rerr)
				}
				return fmt.Errorf("post-install verification failed (rolled back): %w", err)
			}
			return fmt.Errorf("post-install verification failed: %w", err)
		}
		if prevPath != "" {
			os.Remove(prevPath)
		}
		return nil
	}
	return errors.New("binary jrnl not found in release archive")
}
