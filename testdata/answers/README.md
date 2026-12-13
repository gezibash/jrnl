# Can the journal answer this question?

These four fictional journals contain 144 notes and 216 labeled questions.
They exercise the lookup used by `search --fast --limit 5`. A hit means
jrnl returned a note. A correct hit means at least one returned note
contains enough evidence to answer the question.

Run the development projects while working on search. Run the full suite
to check a finished change. Neither command needs model files or a network
once the Go toolchain and modules are available.

```sh
go test -count=1 -run '^TestAnswerability$/^dev$' -v .
go test -count=1 -run '^TestAnswerability$' -v .
```

## How to label a journal

Each JSON file is a separate project. Give each note a unique local
`id`, a `title` and a `body`. Read the entire project before labeling.
Keep the labels independent of what the search engine returns.

- **Answerable** — Map each sufficient source ID in `answers` to an exact,
  nonempty quote from its body. Include every independently sufficient
  source. An explicit refusal, zero or “we haven't decided” can answer a
  question. A note saying a fee is undecided can answer whether a fee was
  agreed. It cannot give the proposed amount.
- **Missing detail** — Set `near` to a plausible source and explain in
  `missing` which fact is absent from the entire journal. A note about
  Linux capacity leaves macOS capacity unknown.
- **Off topic** — Supply only `q` and `missing` for questions outside the
  journal's subject matter.

The test indexes the titles and bodies under opaque IDs. Only query text goes into a search. It rejects duplicate questions, unknown sources,
conflicting labels, absent quotes and stale vectors. It also repeats each
answerable query with **all** supporting sources excluded, giving 96 extra
checks. These replays reuse the original questions and are scored separately.

## What the scores mean

`first` and `broad` measure ordinary search at ranks one and five.
`fast-first` and `fast` measure the same outcomes in fast search.
`wrong-only` counts answerable questions where fast search returned
something but missed every acceptable source. For a negative, **any**
fast hit counts as an error. The report also shows how often that hit
included the named distractor or a high-confidence result.

Each column shows three runs on the same labels and vectors. The first
used the original ranker. The second added checks for names, codes,
counts, durations and versions. The third added more specific checks
for prices, ports, schedules, actions, conditions and weak matches to
long prompts. Each split has 48 answerable questions, 48 missing details
and 12 off-topic controls.

| Fast search outcome | Dispatch and runner (dev) | Orchard and studio (holdout) |
| --- | ---: | ---: |
| Correct source first, higher is better | 41 → 41 → 41 | 42 → 43 → 43 |
| Correct source in five, higher is better | 45 → 45 → 45 | 44 → 44 → 44 |
| Only wrong sources, lower is better | 2 → 2 → 1 | 1 → 1 → 1 |
| Missing detail with a hit, lower is better | 45 → 36 → 27 | 46 → 38 → 36 |
| Missing detail with a high-confidence hit, lower is better | 32 → 25 → 19 | 34 → 26 → 26 |
| Off-topic with a hit, lower is better | 0 → 0 → 0 | 0 → 0 → 0 |
| Hit after excluding answers, lower is better | 26 → 24 → 21 | 27 → 24 → 21 |

The tests enforce separate limits for these outcomes and ordinary retrieval.
We froze the initial search rules before scoring the holdout projects.
A later check in a fresh journal exposed a bug with mixed-case names
when all supporting notes were excluded. The fix left these scores unchanged.

### Agent lookups with and without the original question

The paired test shortens each question by removing a fixed list of common
words. It runs that identical lookup first by itself and then alongside
`--question`. Both runs keep semantic search enabled. These mechanical
shortenings are a controlled experiment. They cannot predict which words
an agent will choose.

| Fast search at five | Short lookup | Short lookup with original question |
| --- | ---: | ---: |
| Correct source first | 83/96 | 83/96 |
| Correct source in five | 90/96 | 89/96 |
| Only wrong sources for an answerable question | 2/96 | 1/96 |
| Missing detail with a hit | 93/96 | 55/96 |
| Off-topic with a hit | 0/24 | 0/24 |
| Hit after excluding all answers | 58/96 | 35/96 |

For all 89 recovered answers, at least one returned `passage` contained
the labeled quote from its source. The test requires verbatim passages
and measures whether they actually include the answer. It keeps separate
limits on recall, first place, false hits and excluded evidence.

In a separate comparison with the same local model, reusing the
short lookup's cosine for evidence checks found 88 answers, returned
55 false hits on missing details and 38 after excluding the answers.
Scoring the full question separately found 89, with 55 and 35 false
hits respectively. Removing only the ranking blend left those totals
unchanged. The main gain came from preserving the question during
passage checks.

The first paired run on the holdout recovered 43 answers and returned
one off-topic hit. That failure informed a fix for weak partial matches.
Both splits now serve as regression tests. For comparison, ordinary
fast search using the full questions found 89 answers and returned
63 hits on missing details.

A single AI author wrote the synthetic notes and labels. No independent
reviewer has judged them. These regression results cannot estimate the
error rate in a personal journal. Use fresh projects for blind comparisons.
Keep real prompts, private notes and their vectors outside the repository.

## Reviewing private cases

Have two reviewers work independently without seeing ranked results.
Give each reviewer the same screened questions and the notes available
before each question. Keep user prompts, agent searches and short topic
lookups in separate groups. For a positive, require both reviewers to
identify at least one common source. Keep only shared sources and check
the quoted evidence. For a negative, require both reviewers to agree
the journal lacks the answer. Set aside unclear cases and disagreements.

Use a private JSON file like this one, replacing the example ID with the
full ID of the note. Each quote can come from the title or body.

```json
[{
  "name": "user questions",
  "project": "example",
  "reviewed": true,
  "questions": [
    {"at": "2026-01-02T08:00:00Z", "q": "How long does the backup take?",
     "answers": {"01JGFJJZ340000000000000000": "takes 90 minutes"}},
    {"at": "2026-01-02T09:00:00Z", "q": "What time does the backup start?",
     "near": "01JGFJJZ340000000000000000", "missing": "No start time recorded"}
  ]
}]
```

To evaluate agent searches, include `question` alongside the exact
search string `q`. Use the time of the original task, before the search
or any new entries. Label what would answer the task. Put quotes from
agreed related but insufficient sources in `topical`. A source cannot
also appear in `answers`. For example, a reviewed group could include
this case.

```json
{"q": "nightly backup", "question": "What time does the nightly backup start?",
 "at": "2026-01-02T09:00:00Z", "missing": "Only the duration is documented",
 "near": "01JGFJJZ340000000000000000",
 "topical": {"01JGFJJZ340000000000000000": "takes 90 minutes"}}
```

Run `JRNL_EVAL=~/.journal/eval-reviewed.json go test -count=1 -run '^TestEval$' -v .`
with the pinned model available locally. The runner uses temporary copies
of the projects. Set `JRNL_EVAL_HOME` to a directory of frozen project
copies to compare changes against the same data. For timestamped cases,
it rejects future sources and omits entries created in the same millisecond
as the question. Failure messages identify the group and case number.

## Refreshing vectors

After changing notes, questions or the embedding recipe, use the pinned
local model to regenerate the matching `.vec` files. The test never asks
for a download. To refresh one split, use the split selector above.

```sh
CGO_ENABLED=0 GOEXPERIMENT=simd go test -count=1 -run '^TestAnswerability$' . -args -update-answer-vectors
go test -count=1 -run '^TestAnswerability$' -v .
```

Each file stores vectors for notes, full questions and shortened lookups,
in that order. Each group follows the order in the JSON file.
Each vector is a little-endian float32 scale and 384 signed bytes, matching
the in-memory index. A SHA-256 header covers the model ID, formatted inputs
and payload. Changing only an evidence quote or a missing-fact explanation
doesn't require new vectors.
