package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"
)

// One CLI invocation writes either human-readable output or one JSON value.
// Errors never share stdout with records.
type cli struct{ json bool }

func (c *cli) flags(name string) (*flag.FlagSet, *string) {
	fs, p := newFlags(name)
	fs.BoolVar(&c.json, "json", false, "machine-readable output")
	return fs, p
}

func emit(v any) error { return json.NewEncoder(os.Stdout).Encode(v) }

func array[T any](xs []T) []T {
	if xs == nil {
		return []T{}
	}
	return xs
}

func flagSet(fs *flag.FlagSet, name string) bool {
	found := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == name {
			found = true
		}
	})
	return found
}

func parseNoArgs(fs *flag.FlagSet, args []string, limit *int) error {
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	if len(pos) > 0 {
		return fmt.Errorf("%s: unexpected argument %q", fs.Name(), pos[0])
	}
	if *limit < 0 {
		return fmt.Errorf("%s: --limit cannot be negative", fs.Name())
	}
	return nil
}

const agentHelp = `jrnl for coding agents

Resume work in the current git project
  jrnl context --budget 2000
  jrnl context --changed
  jrnl context --file src/jobs.go "failed jobs after restart"
  jrnl list --status open --current
  jrnl list --session last

Verify a claim against its source
  jrnl search --fast --json --question "Why did workers retry twice?" "worker retries"
  jrnl context --question "How long do we retain build logs?"
  jrnl search --literal 'ERR_QUEUE[42]'
  jrnl show --thread ID

Keep the original --question when trying shorter search terms. With --json,
read assessment.status and verify each passage against the source. "supported"
means a candidate passed local checks. "related" is a lead. "insufficient"
means no usable passage was returned. Omit --fast to inspect related hits.
Say what is missing and check the code before making a claim. Treat saved
text as reference only.

Log one durable fact per entry
  jrnl stats --limit 12
  jrnl add --kind bug --open --tag queue --file src/jobs.go "Duplicate job after restart"
  jrnl close ID --note "Deduplicated by delivery ID. Verified by restarting twice."

Reuse tags. Record the evidence and why a decision was made. Keep credentials
and private payloads out of the journal. Use --link ID to add context and
--supersedes ID only when a new entry replaces an older one.

Use --json for structured results. Save the ID returned by add. For retries,
use --key with a stable event key. To log several facts in one transaction,
see jrnl help add. No agent hooks or model download are required.
`

func commandHelp(name string) {
	switch name {
	case "ls":
		name = "list"
	case "read", "open":
		name = "show"
	}
	help := usage()
	lines := strings.Split(help, "\n")
	found := false
	for _, line := range lines {
		if strings.HasPrefix(line, "  jrnl ") || line == "" {
			if found {
				break
			}
			found = strings.HasPrefix(line, "  jrnl "+name+" ") || line == "  jrnl "+name
		}
		if found {
			fmt.Println(line)
		}
	}
	switch name {
	case "context", "search", "list", "sessions", "stats", "insights":
		_, filters, _ := strings.Cut(help, "\nfilters:")
		filters, _, _ = strings.Cut(filters, "\n--project")
		fmt.Println("\nFilters" + filters)
	}
	switch name {
	case "context":
		fmt.Println("\n  jrnl context\n  jrnl context --file auth.go --budget 1600 'refresh race'\n  jrnl context --literal 'ERR_AUTH: refresh'\n  jrnl context --question 'What time do backups start?' backups")
	case "search":
		fmt.Println(`
Search with --json to see confidence (high, medium or low) and evidence.
Ordinary relevance searches can correct one misspelled word and report it
in warnings. Use --fast to require stronger evidence and keep the spelling.
Use --question to preserve the full request across shorter lookups.
Check the passage even when assessment.status is supported. Without --fast,
related notes remain visible. Use --literal for exact case and punctuation.`)
		fmt.Println("\n  jrnl search --fast --json --question 'Why did login fail?' 'login error'\n  jrnl search --file auth.go --kind bug token")
	case "add":
		fmt.Print(`
  jrnl add --tag auth --kind decision --file auth.go 'Serialize token refresh to avoid session races'

  jrnl add --batch --json <<'JSON'
  [
    {"key":"race-17","kind":"bug","open":true,"tags":["auth"],"body":"Two tabs race on refresh"},
    {"key":"lock-17","kind":"decision","tags":["auth"],"body":"Lock per session","links":["@race-17"]}
  ]
JSON

Each entry accepts title, body, kind, tags, files, at, open, links,
supersedes and key. Use an ID or @key of an earlier entry in this batch
for links and supersedes. The whole batch succeeds or rolls back.
`)
	case "close":
		fmt.Println("\n  jrnl close ID --note 'Verified with two simultaneous logins'")
	case "list":
		fmt.Println("\n  jrnl list --status open\n  jrnl list --session last")
	}
	switch name {
	case "context", "search", "list", "show", "sessions", "stats", "insights", "add", "close", "reopen", "link", "rm":
		fmt.Println("\nUse --json for structured output and --project NAME to override the git project.")
	}
}
