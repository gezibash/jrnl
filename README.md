# jrnl

An air-gapped journal per project, for coding agents and the people working
with them. Agents write down decisions, bug root causes and findings as they
work, then search them later: "what did we do yesterday", "have we seen this
error before", "what's still open".

- Entries live in SQLite, one journal per git remote (`~/.journal/<project>/`).
  Many sessions can write at once.
- Search mixes keywords (Porter BM25) and meaning (built-in
  `BAAI/bge-small-en-v1.5`, run in pure Go inside `jrnl`). No API keys, no
  config file, no cloud LLMs, no network calls after the one-time model
  download.
- Dates are local calendar days: `--on yesterday`, `--since monday`,
  `--on "last week"`.

## Install

```bash
mise use -g github:gezibash/jrnl
# or
brew install gezibash/tap/jrnl
# or, into ~/.local/bin (JRNL_INSTALL_DIR picks another folder)
curl -fsSL https://raw.githubusercontent.com/gezibash/jrnl/main/install.sh | sh
```

Or download a binary from the releases page, or `go install github.com/gezibash/jrnl@main`.

jrnl is made to run on every agent prompt, so keep a mise shim out of its
way: each shim runs mise before the tool, 100-300 ms a call. With mise, use
`mise activate` in your shell and turn shims off, so the real binary is on
PATH (`jrnl doctor` warns when it finds a shim):

```bash
mise settings set activate_shims false
```

For Claude Code, whose commands don't run your shell's prompt hooks, a
SessionStart hook can put the project's tools on PATH once per session:

```json
{ "type": "command",
  "command": "[ -n \"$CLAUDE_ENV_FILE\" ] && p=$(mise bin-paths 2>/dev/null | paste -sd: -) && [ -n \"$p\" ] && echo \"export PATH=\\\"$p:\\$PATH\\\"\" >> \"$CLAUDE_ENV_FILE\" || true" }
```

Homebrew's own `jrnl` formula is a different program, a Python note taker.
Install from the tap as shown above. Both install a `jrnl` command, so keep one.

## Setup

None. Install the binary and start writing: entries, filters, dates,
open/closed tracking, keyword search and search by meaning all work with
nothing else.

The built-in embedding model (`BAAI/bge-small-en-v1.5`) runs inside `jrnl`
in pure Go; `jrnl reindex` (or the first `jrnl serve`) downloads it once
(128 MB, SHA-256 verified) into the user cache (`JRNL_MODEL_DIR` overrides the
directory for fully offline provisioning). After that, `jrnl` makes zero
network calls.

`jrnl doctor` checks the journal, the built-in model, mise shims,
`jrnl serve`, and update status. `jrnl reindex --prune` deletes vectors left
by older model revisions.

Before any schema upgrade, `jrnl` automatically writes a consistent snapshot
of that project's database to `~/.journal/<project>/backups/pre-v<new>-from-v<old>-*.db`
via `VACUUM INTO`. Use `jrnl backup` for one project, `jrnl backup --all`
to back up every database under `~/.journal/*`, and `jrnl restore [--list] [BACKUP]`
to roll back a database safely (saving a `pre-restore-*.db` copy first).

On interactive terminals, `jrnl` checks GitHub releases once every 24 hours in
the background and prints a non-blocking notice when a newer release exists.
Run `jrnl update` to back up all journals under `~/.journal/*` and upgrade, or
`jrnl update --channel beta` to opt into prereleases (`JRNL_NO_UPDATE_CHECK=1`
disables update checks). Standalone binary updates run a `version` smoke test
before and after swapping, roll back automatically if verification fails, and
restart `jrnl serve` automatically if a server was already running.

On a real 159-entry journal (2026-11-22), with 27 reworded questions and 18
unrelated ones, `jrnl serve` with the built-in model shows the answer for 25
of the 27, and 3 of the 18 unrelated questions get a hit. Questions of two to
four words do worse: 15 of 22 answered, 3 of 10 unrelated ones get a hit. By
its vectors alone the model puts the right entry first for 22 of the 27.
`eval_test.go` measures it, from questions kept outside the repository.

## Search from a coding-agent hook

`jrnl serve --background` keeps the embedding model and every journal's
index in memory (about 500 MB with the built-in model), and answers over a
Unix socket at `~/.journal/.run/jrnl.sock`. Other jrnl commands embed through
it, so they stay small; one that finds no server loads the model itself and
starts one.

```bash
curl --unix-socket ~/.journal/.run/jrnl.sock 'http://jrnl/search?project=<name>&q=<words>&limit=5'
```

`exclude=ID,ID` leaves entries out. A search takes about 9 ms on 20,000
entries (almost all of it embedding the question), so a hook can run one on
every prompt. It prints what `jrnl search` prints, shows only clear matches,
and returns nothing for an unrelated question. The server runs one at a time,
replaces an older server when started, frees a journal after 10 idle minutes
and exits after 30. `jrnl search --fast` gives the same gated answer from the
command line.

## Use

```bash
jrnl add --kind bug --tag auth "Users logged out after token refresh

Root cause: the refresh handler raced with the session writer."
jrnl search "users logged out"
jrnl list --on yesterday
jrnl list --status open --on "last week"
jrnl insights               # unlinked decisions, bug magnets, stale open work (--all, --json)
jrnl rm 01M7WEN3        # delete an entry for good and rewrite the database
jrnl help
```

Only `jrnl add` starts a journal; the other commands say so when a project
has none. Every entry requires at least one lowercase `--tag` and is capped at
1,500 characters (split multi-fact notes into standalone entries connected with
`--link`). `jrnl rm` runs `VACUUM` and truncates the write-ahead log so the
removed text is gone from disk; backups made earlier keep their copies.

A newer decision can say which one it replaces, so the decisions on a topic
read as a thread whose newest entry is the current state:

```bash
jrnl add --kind decision --tag setup --supersedes 01M7WEN3 "Keep jrnl fully air-gapped"
jrnl link NEW OLD --supersedes   # afterwards; --rm removes a wrong link
```

`show` marks the older entry as superseded while keeping its text, since it
often holds the reason. With `jrnl serve` running, `jrnl add --kind decision`
lists similar earlier decisions and the command to link one; it never links
by itself.
