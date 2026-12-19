package main

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"
)

func TestImportMemories(t *testing.T) {
	e := newEnv(t)
	e.dir = filepath.Join(t.TempDir(), "checkout")
	if err := os.Mkdir(e.dir, 0755); err != nil {
		t.Fatal(err)
	}
	e.extra = []string{"HOME=" + e.home, "CODEX_HOME=" + filepath.Join(e.home, ".codex"), "CLAUDE_CONFIG_DIR=" + filepath.Join(e.home, ".claude")}
	write := func(path, body string) {
		path = filepath.Join(e.home, path)
		if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	}
	codex := ".codex/memories_v2/rollout_summaries/"
	header := "thread_id: abc123\nupdated_at: 2026-10-12T12:34:56+02:00\ngit_branch: feature\ncwd: "
	write(codex+"one.md", header+e.dir+"\n\n# Queue repair\n"+strings.Repeat("界", 1700)+" quartzworker")
	write(codex+"two.md", header+e.dir+"-other\n\nforeign")
	write(codex+"unknown.md", "foreign")
	if err := os.MkdirAll(filepath.Join(e.dir, "nested", ".git"), 0755); err != nil {
		t.Fatal(err)
	}
	write(codex+"nested.md", header+e.dir+"/nested\n\nforeign")
	real, err := filepath.EvalSymlinks(e.dir)
	if err != nil {
		t.Fatal(err)
	}
	claude := ".claude/projects/" + regexp.MustCompile("[^A-Za-z0-9]").ReplaceAllString(real, "-") + "/memory/"
	write(claude+"repair.md", "---\nname: Repair\ntype: project\n---\n\nAmberqueue dispatch")
	write(claude+"MEMORY.md", "[Repair](repair.md)")
	write(".claude/projects/other/memory/note.md", "foreign")
	preview := e.must("", "import", "codex", "--json")
	if !strings.Contains(preview, "quartzworker") || strings.Contains(preview, "foreign") || strings.Contains(preview, "Amberqueue") {
		t.Fatal(preview)
	}
	if _, err := os.Stat(filepath.Join(e.home, "checkout", "journal.db")); !os.IsNotExist(err) {
		t.Fatal("preview created journal")
	}
	e.must("", "import", "codex", "--apply")
	e.must("", "import", "claude", "--json")
	if strings.Contains(e.must("", "list", "--json"), "Amberqueue") {
		t.Fatal("preview saved notes")
	}
	for range 2 {
		e.must("", "import", "codex", "--apply")
		e.must("", "import", "claude", "--apply")
	}
	all := e.must("", "list", "--json")
	if strings.Count(all, `"id":`) != 3 || strings.Contains(all, "foreign") {
		t.Fatal(all)
	}
	for _, s := range []string{"2026-10-12T10:34:56Z", "abc123", "one.md", "feature"} {
		if !strings.Contains(all, s) {
			t.Fatalf("missing %s in %s", s, all)
		}
	}
	for provider, query := range map[string]string{"codex": "quartzworker", "claude": "Amberqueue"} {
		if !strings.Contains(e.must("", "search", "--keyword", "--author", provider, query), query) {
			t.Fatal(query)
		}
		if !strings.Contains(e.must("", "import", provider, "--json"), `"new":0`) {
			t.Fatal(provider)
		}
	}
}

func TestMarkdownProviders(t *testing.T) {
	e := newEnv(t)
	e.extra = []string{"HOME=" + e.home}
	e.dir = filepath.Join(t.TempDir(), "demo.app")
	if err := os.Mkdir(e.dir, 0755); err != nil {
		t.Fatal(err)
	}
	root, err := filepath.EvalSymlinks(e.dir)
	if err != nil {
		t.Fatal(err)
	}
	write := func(path, body string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
		stamp := time.Date(2026, 10, 3, 9, 10, 11, 0, time.UTC)
		if err := os.Chtimes(path, stamp, stamp); err != nil {
			t.Fatal(err)
		}
	}
	q := filepath.Join(e.home, ".qwen/projects", regexp.MustCompile("[^A-Za-z0-9]").ReplaceAllString(root, "-"), "memory")
	write(filepath.Join(q, "MEMORY.md"), "# Index\n- [ignore](queue.md)")
	write(filepath.Join(q, "queue.md"), "Cobaltqueue retry")
	write(filepath.Join(q, "pinned/design.md"), "Pinned design")
	write(filepath.Join(e.home, ".qwen/memories/global.md"), "foreign")
	g := filepath.Join(e.home, ".gemini")
	write(filepath.Join(g, "projects.json"), fmt.Sprintf(`{"projects":{%q:"demo-app-2"}}`, root))
	marker := filepath.Join(g, "tmp/demo-app-2/.project_root")
	write(marker, root)
	write(filepath.Join(g, "tmp/demo-app-2/memory/cache.md"), "Indigocache invalidation")
	write(filepath.Join(g, "tmp/demo-app/memory/cache.md"), "foreign")
	write(filepath.Join(g, "tmp/demo-app-2/memory/skills/SKILL.md"), "foreign")
	write(filepath.Join(root, "memory-bank/progress.md"), "Saffronbuild deployed")
	write(filepath.Join(root, "memory-bank/history.jsonl"), "foreign")
	write(filepath.Join(root, "AGENTS.md"), "foreign")
	for _, tc := range []struct {
		provider, term string
		count          int
	}{{"qwen", "Cobaltqueue", 2}, {"gemini", "Indigocache", 1}, {"cline", "Saffronbuild", 1}} {
		p := tc.provider
		preview := e.must("", "import", p, "--json")
		if !strings.Contains(preview, tc.term) || strings.Contains(preview, "foreign") || !strings.Contains(preview, "2026-10-03T09:10:11Z") {
			t.Fatal(preview)
		}
		for i := 0; i < 2; i++ {
			out := e.must("", "import", p, "--apply", "--json")
			if !strings.Contains(out, fmt.Sprintf(`"new":%d`, tc.count*(1-i))) {
				t.Fatal(out)
			}
		}
		if !strings.Contains(e.must("", "search", "--keyword", "--author", p, tc.term), tc.term) {
			t.Fatal(p)
		}
	}
	write(marker, root+"-other")
	if _, _, err := e.run("", "import", "gemini", "--apply"); err == nil {
		t.Fatal("accepted wrong project marker")
	}
}
