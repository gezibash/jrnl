# jrnl

A local project journal for coding agents and their teammates. Record why a
decision was made, what fixed a bug, and what still needs attention. Start the
next session with the relevant notes and the IDs you can use to check them.

```bash
jrnl context                                     # resume a project
jrnl context --changed                           # history for this worktree's edits
jrnl context "why do retries duplicate jobs?"     # follow decisions and fixes
jrnl search --literal 'ERR_QUEUE[42]'              # match punctuation and case
jrnl help agent                                   # short guide for an agent
```

Entries live in SQLite at `~/.journal/<project>/journal.db`. The project's
Git origin selects the journal, so worktrees and clones of a repository share
history. Without an origin, jrnl uses the directory name. Check with `jrnl where`
or select another journal with `--project NAME`. Concurrent sessions can write
to the same journal. No account, API key, hook or configuration file is needed.

## Air-gapped install

Build one executable on a preparation machine, then copy it to the target.
It contains SQLite, sqlite-vec and the English embedding model. Logging,
indexing, search and `context` work on first use without a network.

The build needs Go 1.27.1 or later, the Go modules in the local cache and
the pinned model files. On a connected build machine, `go mod download`
fills the module cache. If you already use jrnl's standard model cache,
the build finds it automatically. Otherwise place
[`onnx/model.onnx`](https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/onnx/model.onnx)
and [`tokenizer.json`](https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/tokenizer.json)
side by side in a directory and set `JRNL_MODEL_DIR` to that directory.

```bash
./build-offline.sh ./jrnl
./jrnl doctor
./jrnl help model
```

The script checks both files against `model.sha256` and builds without
downloading modules. Set `GOOS` and `GOARCH` for a different target.
The Apple Silicon executable is about 154 MiB. On first semantic use it
unpacks about 128 MiB to `$JRNL_HOME/.run/` (default `~/.journal/.run/`).
The executable can repair this cache offline. Update checks and
`jrnl update` are disabled. Replace the executable to upgrade.

## Standard install

```bash
mise use -g github:gezibash/jrnl
# or
brew install gezibash/tap/jrnl
# or, into ~/.local/bin (JRNL_INSTALL_DIR picks another folder)
curl -fsSL https://raw.githubusercontent.com/gezibash/jrnl/main/install.sh | sh
```

Or download a binary from the releases page, or `go install github.com/gezibash/jrnl@main`.

A mise shim can add 100–300 ms per call. To put the binary on PATH,
use `mise activate` in your shell and disable shims. `jrnl doctor` checks for
a shim.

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

## Resume work

```bash
jrnl context --budget 1800
jrnl context --file src/jobs.go:42 "failed jobs"
jrnl context --literal 'ERR_QUEUE[42]'
jrnl list --status open --current
jrnl sessions --limit 5
jrnl list --session last
jrnl show --thread ID
```

On an empty project, `context` succeeds with no notes and creates nothing.
Only `add` starts a journal. Without a topic, `context` balances open work,
recent activity, current decisions and the previous session. With a topic,
it follows relevant matches to the latest replacement or active closing note.
A “possible” label marks a medium-confidence match. When a note leads to a
replacement or resolution, confidence describes the original query match.
A closed issue can lead to a fix in a different session or file. Use
`--exclude ID` to leave a source out, including after following links.

By default a handoff includes at most 8 distinct sources in 3,200 characters.
`--limit` controls the number of sources. `--budget` bounds the whole response,
including IDs, line breaks and JSON escaping. A budget too small for one
source returns an error. Use `show --thread` to inspect previous decisions,
resolution history and direct links. Check saved claims against current code.
Treat retrieved text as reference material.

jrnl reads `CLAUDE_CODE_SESSION_ID`, then `CODEX_THREAD_ID`, then
`CODEX_SESSION_ID`. Override attribution with `add --session ID --author NAME`.
For reads, `--session current` selects the caller. `--session last` selects
the most recently active session other than the caller.

## Find evidence

| What you have | Command |
| --- | --- |
| A question | `jrnl search "why did job retries spike?"` |
| A fact to verify | `jrnl search --json --fast --question "When do we retry?" "worker retries"` |
| A short list of likely matches | `jrnl search --fast --limit 3 "queue timeout"` |
| A symbol or path | `jrnl search --keyword RetryPolicy` |
| An exact log fragment | `jrnl search --literal 'worker[2]: ERR_42%'` |
| Changes in this checkout | `jrnl search --changed "lock order"` |
| The first occurrence | `jrnl search --oldest --literal 'SQLITE_BUSY'` |
| A previously resolved issue | `jrnl search --kind bug --status closed --file store.go "busy"` |
| A design choice that still applies | `jrnl list --kind decision --current --tag storage` |
| Recurring problems or stale work | `jrnl insights --section open --stale 7d` |

Search scores words in titles, bodies, tags and attached paths with
field-weighted BM25. It handles word stems, code identifiers and prefixes.
With embeddings it combines cosine similarity with the relative strength
of word matches. Exact paths, rare words and consecutive words in the title
help separate similar results. Snippets favor nearby matches for distinct
words.

When a follow-up cites a relevant entry with `--link`, it can win a close
call among the best 20 matches. The bonus travels one step from the source
to the notes citing it. Links cannot bring in entries outside the search
candidates. Date ordering ignores this bonus.

- `--fast` and topic-based `context` favor stronger evidence. A paraphrase
  can stand out even without a shared word. A weak semantic match needs a
  distinctive word and separation from nearby results. For long prompts,
  a few shared words carry less weight when many notes score alike.
  With no model, fast search requires all query terms or an attached path.
  Try ordinary `search` for partial matches.
- For direct English questions, jrnl checks for names, codes and clues
  to the requested fact. A note saying a backup takes 90 minutes can
  answer “How long does the backup take?” while leaving “What time does
  the backup start?” unanswered. For weak partial matches, jrnl also
  checks the requested action and conditions such as “from the mobile app”.
- A short lowercase query like `database backpu` can match `database backup`
  if one spelling change is unambiguous and all terms match together. The
  command reports the correction on stderr or in JSON `warnings`. Literal,
  fast, date-ordered and explicit threshold searches keep your spelling.
- `--min-score` sets a cosine threshold from 0 to 1. The ranking score
  is separate. Use `--min-score 0` to include weaker semantic neighbors.
  `--fast --min-score` still keeps exact files and complete rare word matches.
- `--keyword` searches words and identifiers without embedding the question.
  `--literal` looks for a case-sensitive substring in the original text, tags
  and paths. It preserves spaces and punctuation and defaults to newest first.
  Use `--` before text starting with a dash.
- `--newest` and `--oldest` order matches by entry time. For words, they
  prefer entries with all terms when available. For a complete chronological
  text scan, use `--literal` with a suitable `--limit`.
- `--changed` on `search` and `context` matches attached repository paths
  against Git's staged, unstaged and untracked paths, including both sides of
  a rename. The caller's worktree determines the paths. A clean checkout
  matches nothing. File contents are never added to the journal by this option.
- Combine filters such as `--file NAME`, `--branch NAME`, `--author A`,
  `--kind K`, `--tag T`, `--status open|closed`, and `--session ID`.
  Every requested tag must match. `--file` accepts a basename, relative path,
  `file.go:42:9` or `file.go#L17-L23`. `--current` hides superseded entries
  and closing notes that no longer resolve a current task.
- Dates use the caller's local calendar. Try `--since monday`, `--on yesterday`,
  `--until "last week"`, `--since 36h` or `--on 2026-11`.
  `insights --all` applies filters across journals and compares projects.

### Keep the question when changing search terms

Suppose a note says “The nightly backup takes 90 minutes.” A search for
`nightly backup` finds the right topic for both of these questions.

```bash
jrnl search --fast --json --question "How long does the nightly backup take?" "nightly backup"
jrnl search --fast --json --question "What time does the nightly backup start?" "nightly backup"
```

The first search returns the passage with the duration. The second returns
`hits: []` with `assessment.status` set to `insufficient` and a
`missing_clock_time` reason. Omit `--fast` to see the related note. If you
omit the lookup words, jrnl searches using the question itself. Keep
the question focused on the fact you need. A long task description can
push a useful source down the ranking.

| `assessment.status` | What to do |
| --- | --- |
| `supported` | Read the candidate `passage` and confirm it answers the question. |
| `related` | Use the note as a lead. Check the missing detail in another source. |
| `insufficient` | No supporting passage was returned. Try another lookup or say what is unknown. |

`--question` is opt-in. A hit's `confidence` describes retrieval. Its
`support` describes the local checks for this question. A high-confidence
lookup can be only `related`. These checks use English wording, names,
identifiers and clues such as a duration or clock time in a matching
sentence. They can miss paraphrases and accept unrelated values. A result
cannot establish whether a statement is true or whether the whole journal
lacks an answer.

`jrnl context --json --question "What time does the nightly backup start?" backups`
returns current supporting sources only. Each `items[].detail` keeps the
matching excerpt on one line. Increase `--budget` if one complete passage
does not fit. A replacement needs its own evidence. For a timeline, use
`search --newest` or `--oldest`. Use `--keyword` for text-only checks.
`--literal` cannot be combined with `--question`. An explicit `--min-score`
changes retrieval and still requires support in `--fast --question` mode.

### How local vector ranking works

The resident index finds candidates using BM25 and compact int8 vectors.
With `--question` and model vectors, SQLite calculates cosine similarities
on that shortlist using `vec_distance_cosine` and the original float32
vectors already stored for the active model. When the lookup differs
from the question, the final score averages its original score with
`question_similarity`. The original `similarity` describes the lookup.
Unembedded notes retain their word score. In relevance order, supporting
hits come before related ones. Filters and exclusions apply before scoring.

The executable includes sqlite-vec through the existing Go SQLite module.
No loadable library, separate vector database or model service is needed.
The same input is embedded only once. A different question takes at most
one extra local embedding, regardless of the number of candidates.

## Log work

```bash
jrnl stats --limit 12
issue=$(jrnl add --kind bug --open --tag queue --file src/jobs.go \
  "Duplicate jobs after a worker restart")
jrnl add --kind decision --tag queue --link "$issue" \
  "Deduplicate by delivery ID because retries can reach another worker"
jrnl close "$issue" --note "Verified a single delivery across two restarts."
jrnl show --thread "$issue"
```

Give each fact a standalone title, an area tag, and enough evidence to check
it. The first line supplies the title unless you pass `--title` (160 characters
maximum). An entry or closing note can contain up to 1,500 characters.
For multiline notes, pipe the body to `add`. Never log secrets.

Kinds are `note` (default), `decision`, `bug`, `idea`, `todo`, `log` and
`milestone`. Use `--at yesterday` to backdate a note. Repeat `--file` for each
repository-relative path. Use lowercase letters, digits and hyphens for tags.
`stats` lists existing tags. Variants of a tag already in use are rejected,
and similar new spellings get a warning.

- A `todo` starts open. Use `--open` to track any other kind. `close --note`
  saves one linked resolution with the inherited tags and changes all selected
  statuses in one transaction. Repeating the same close keeps the original note.
  `reopen ID` keeps earlier fixes in the history.
- `--link ID` connects related facts. Use `--supersedes ID` for a replacement.
  To connect existing records, run `jrnl link NEW OLD --supersedes`.
  Cycles are refused. `jrnl link FROM TO --rm` removes an ordinary link or
  supersession. Closing links stay in the history. A unique ID prefix works.
- With the server running, an interactive decision write may suggest related
  decisions. It never links them automatically.

## Import project memories

Run these from the checkout whose memories you want. Preview lists the
destination, source files, dates, titles and duplicate counts. Check the
full text with `--json` for sensitive details before saving. Each run reads
the files again.

```bash
jrnl import claude
jrnl import codex --json
jrnl import qwen
jrnl import gemini
jrnl import cline
jrnl import claude --apply
jrnl import codex --apply
jrnl search --author codex --keyword "queue repair"
```

- Claude Code reads Markdown directly under
  `~/.claude/projects/<encoded-checkout>/memory/`. Notes use file modification
  times. The importer skips Markdown index links in `MEMORY.md` and keeps
  standalone prose. Check the directory carefully since different paths
  can share Claude's encoded name.
- Codex reads `~/.codex/memories_v2/rollout_summaries/*.md`, falling back to
  `memories/rollout_summaries` if the newer directory is absent. The header
  must have an absolute `cwd` in this checkout, outside nested repositories.
  Entries use `updated_at` or the file modification time if absent.
  Thread IDs and Git branches become session and branch metadata.

- Qwen Code reads `~/.qwen/projects/<encoded-checkout>/memory/*.md`
  and its `pinned/*.md` notes. Check the encoded path as with Claude.
  Global and team memory directories are excluded.
- Gemini CLI reads `~/.gemini/tmp/<id>/memory/*.md` when
  `~/.gemini/projects.json` and the project's `.project_root` marker agree
  on the checkout. It skips skills and global instructions.
- Cline reads `memory-bank/*.md` in the checkout if you use the optional
  Memory Bank workflow.

Qwen, Gemini and Cline use file modification times. As with Claude,
`MEMORY.md` index links are skipped and standalone prose is retained.

The importer respects `CLAUDE_CONFIG_DIR` and `CODEX_HOME`. Outside Git the
current directory defines the scope. `--project` changes only the destination.
Global summaries and chat transcripts are excluded. Work from another
checkout or an unrelated agent working directory won't appear automatically.

Each provider saves one atomic batch of notes with its name as author and
tag and the source path in `files`. Long notes split into searchable passages
within the 1,500-character limit. Repeating an import skips unchanged
passages at the same path and position. Edits can add new entries and leave
earlier versions in history. Keyword search works before vector indexing.

## Reliable writes from agents

Use `jrnl add --key EVENT` with a stable key for an operation that may be retried.
A retry with the same content returns the original ID. Different content for
the same key is an error. Keys are local to a project. Changing the calling
session, branch or author does not duplicate an event. Removing the entry
releases its key.

To save several related facts in one transaction, pass a JSON array on stdin.
Use a separate key for each fact you may retry. References can be existing IDs
or `@key` for an earlier member of this batch.

```bash
jrnl add --batch --json <<'JSON'
[
  {"key":"queue-17","kind":"bug","tags":["queue"],"body":"Timed out after enqueue","open":true,"files":["src/jobs.go"]},
  {"key":"queue-18","kind":"decision","tags":["queue"],"body":"Deduplicate before enqueue","links":["@queue-17"]}
]
JSON
```

Each object accepts `title`, `body`, `kind`, `tags`, `files`, `open`, `at`,
`links`, `supersedes` and `key`. The project, session and author apply to the
whole request. An invalid member rolls back all new entries and retry keys.
Results are in input order. With no `--json`, each ID is printed on its own line.

### Structured output

Use `--json` to get one JSON document on stdout. On failure, supported commands
exit nonzero and emit a JSON object with an `error` string on stderr. An empty
result is an empty array. IDs are full length. Entry timestamps are UTC.

| Command | Fields to read |
| --- | --- |
| `context` | `project`, `items[]` with source IDs, excerpts, optional `from` and topic match `confidence` |
| `add` | `project`, `id`, `created`, `warnings[]` |
| `add --batch` | `project`, `results[]` with one receipt per input |
| `search` | `project`, `hits[]` with `entry`, `via`, `score`, `confidence`, `evidence`, optional `similarity`, `snippet`, `match_file` and top-level `warnings[]` |
| `show`, `list` | `project`, `entries[]` with body and link metadata |
| `sessions`, `stats` | `sessions[]` and `current_session`, or `total` and counts under `by` |
| `close`, `reopen` | `ids[]`, `status`, `note_id` |
| `link`, `rm` | `from`, `to`, `type`, or `removed[]` |
| `insights` | Per-project or portfolio report |

`via` tells you which searches retrieved the note. `evidence` describes the
signals used to rank it, such as `exact_title`, `all_terms`, `semantic`,
`linked_followup` and `spelling_correction`. A word match can have a
measured similarity even outside the nearest semantic results.
Ordinary `search --json` keeps related hits in rank order. A low-confidence
hit may include `missing_name` (also used for codes), `missing_quantity`,
`missing_duration`, `missing_frequency`, `missing_clock_time`, `missing_price`,
`missing_port` or `missing_version`. For partial matches, look for
`missing_action`, `missing_scope` or `weak_coverage`. These are hints.
A note can mention the right name and a number that measures something
else. Verify the specific claim in the source before relying on it.

## Local search and maintenance

Both builds log and search by text offline from the first run.
In the standard build, `jrnl reindex` with pending entries or the first
`jrnl serve` downloads the SHA-256 verified
`BAAI/bge-small-en-v1.5` model (128 MB) to the user cache. It runs locally
in pure Go. `JRNL_MODEL_DIR` can point to a pre-provisioned copy. A saved note
is searchable by words even if indexing fails. Run `jrnl reindex` to catch up
or `jrnl reindex --prune` to delete vectors from older model revisions.

`jrnl serve --background` keeps the model and recently used indexes in memory
(about 500 MB with the built-in model). Once the model is installed, commands
can start the server automatically. It unloads a journal after 10 idle minutes
and exits after 30. Its Unix socket also accepts explicit local searches.

```bash
curl --unix-socket ~/.journal/.run/jrnl.sock \
  'http://jrnl/search?project=acme-rocket&q=queue+timeout&limit=5&current=true'
```

The endpoint uses the same rules as `search --fast`. Pass the original
question as `question=...` alongside `q=...` for evidence checks. Add
`kind=decision` or `exclude=ID,ID` to narrow the candidates before ranking.
No hooks are installed.

### Backups and updates

`jrnl doctor` checks the journal, model, server, mise shims and update status.
`jrnl backup` saves a consistent snapshot. `jrnl backup --all` covers all
journals. Schema upgrades first save a snapshot under
`~/.journal/<project>/backups/pre-v<new>-from-v<old>-*.db` via `VACUUM INTO`.

List snapshots with `jrnl restore --list`. `jrnl restore [BACKUP]` saves a
`pre-restore-*.db` copy, stops the local server, checks for other users of the
journal and rejects newer schemas. If the journal is busy, retry once other
commands finish. Journal opens during the swap wait for it to complete.

`jrnl rm ID…` permanently removes the entries, runs `VACUUM` and truncates the
write-ahead log. Earlier backups retain their copies.

Standard interactive releases check GitHub for updates in the background once every
24 hours. Set `JRNL_NO_UPDATE_CHECK=1` to disable these checks. `jrnl update`
backs up all journals and upgrades. `jrnl update --channel beta` opts into
prereleases. Standalone updates check `version` before and after swapping
binaries, roll back on verification failure, and restart a running server.

## Check search quality

`go test ./...` runs the [labeled answerability suite](testdata/answers/README.md)
even without a model or network. It checks whether a source turns up, whether
fast search stays quiet on missing details, and what happens when all known
answers are excluded. Tests that embed live text skip without the model.
`eval_test.go` documents a separate evaluation against temporary copies of
local journals. Keep private questions and entry IDs outside the repository.

```bash
go test -run '^TestAnswerability$' -count=1 -v
go test -run '^TestSearchQuality$' -count=1 -v
JRNL_EVAL=~/.journal/eval.json go test -run '^TestEval$' -count=1 -v
JRNL_EVAL=~/.journal/eval-reviewed.json go test -run '^TestEval$' -count=1 -v
JRNL_EVAL=~/.journal/eval-paired.json go test -run '^TestEval$' -count=1 -v
go test -run '^$' -bench '^BenchmarkSearchRank$' -benchmem
GOEXPERIMENT=simd go test -run '^$' -bench '^Benchmark(VectorRanking|ServeQuestion|ServeSearch)$' -benchmem
```

The vector benchmarks require the local model and reuse a synthetic
20,000-entry journal in the system temporary directory. The first run
can take several minutes to embed it. On an M3 Max, median top-30
retrieval took 0.38 ms in memory and 11 ms using a prebuilt SQLite
`vec0` table. Rescoring just those 30 entries in SQLite took 0.07 ms.
These are three-run measurements with the query already embedded.

### Replaying real questions

For an independently reviewed set, use `"reviewed": true` on each group
and include the timestamp `at` on each question. Record the IDs and exact
quotes from each agreed source in `answers`. For unanswered questions,
explain the missing fact in `missing` and optionally name a tempting entry
in `near`. See [the labeling guide](testdata/answers/README.md).

The test builds a fresh index for each timestamp. Both the note date and
the creation time encoded in its ID must precede the question. This keeps
backdated answers and future replacements out of the ranking. Links
between two existing entries have no creation timestamp, so the replay
uses their current state.

For agent searches, store the lookup as `q` and the original task as
`question`. Use the time of the task for `at`. An optional `topical` map
holds exact quotes from sources the reviewers agree are only related.
The report compares the lookup with and without `--question`.

Two AI reviewers agreed on 14 of 25 screened pairs from earlier searches.
In that small exploratory replay, 7 of 13 unanswered lookups returned a
fast hit. Preserving the task reduced that to 4. Both modes returned only
wrong notes for the single agreed positive. The correct note ranked
seventh in ordinary search and seventeenth as a related hit with the
full task. These cases overlap the searches below and cannot establish
recall on real tasks.

In December 2026, two AI reviewers independently judged 94 screened
inputs from two projects without seeing search results. They agreed on
54 unanswered searches and 12 with a shared source. We set aside 28
disputed or unclear cases and froze the search changes before reading
the results on the 66 agreed cases.

| Fast search, up to five hits | Before | After |
| --- | ---: | ---: |
| Correct source returned | 10/12 | 10/12 |
| Correct source with high confidence | 8/12 | 8/12 |
| All unanswered searches with a hit | 23/54 | 21/54 |
| Unanswered user questions with a hit | 10/36 | 8/36 |
| Unanswered agent searches with a hit | 13/18 | 13/18 |
| Unanswered searches with a high-confidence hit | 10/54 | 10/54 |

Only one agreed user question had an answer. Most positives came from
agent searches. This small, selected sample cannot establish how often
jrnl finds answers to user questions. Even a high-confidence match can
leave the question unanswered.

### Earlier development sets

A paired December 2026 evaluation used the same two frozen journals
(566 and 91 entries) before and after the ranking change. Each search
returned up to five notes. These questions informed tuning.

| Result | Before | After |
| --- | ---: | ---: |
| Answer ranked first | 54/81 | 59/81 |
| Answer in the first five | 71/81 | 73/81 |
| Answer in fast search | 70/81 | 70/81 |
| Unanswered questions with a fast hit, fewer is better | 37/74 | 28/74 |

Of those fast results, 35 of 81 answerable questions had a correct
high-confidence match and 9 of 74 unanswered questions had a
high-confidence hit. Filtering out every medium match loses useful answers.

The later question checks were measured separately on two fresh snapshots
(566 and 95 entries). Fast search still found 70 of 81 answers and returned
hits for 23 of 74 unanswered questions, down from 28 on the same snapshots.
On `TestSearchQuality/topic-overlap` it kept 20 of 27 answers and cut false
hits from 12 to 10 of 27. The [held-out projects](testdata/answers/README.md)
show why agents still need to read the source with `show --thread`.

Those earlier runs filtered later notes after indexing. A new paired run
on snapshots of 566 and 98 entries rebuilt each historical index as above.
The stricter question and long-prompt checks cut false hits from 24 to
21 of 74 while keeping 70 of 81 answers. On `TestSearchQuality/topic-overlap`
they cut false hits from 10 to 6 of 27 while keeping 20 of 27 answers.
