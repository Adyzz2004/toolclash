# toolclash

Measure which of your agent's tools the model confuses with each other.

When an agent has many tools, the model picks the wrong one more often than
end-to-end tests reveal, because the agent often recovers and still gets the
final answer right. `toolclash` tests tool *selection* directly: it loads your
tool definitions, generates questions, asks the model which tool it would call
(several times per question), and reports a per-tool confusion matrix, a
stability score, and a "mutual confusion" score for every pair of tools. It
runs as a CI gate that fails the build when adding a tool makes an existing one
worse.

Works with MCP, OpenAI and Anthropic tool formats; benches on OpenAI,
Anthropic, Gemini or local Ollama models; ships a free `fake` provider so the
whole pipeline runs without an API key.

## Install

```bash
pip install -e ".[all,dev]"      # or .[openai] / .[anthropic] / plain .
```

## Pipeline

```bash
# 1. See what toolclash sees (format auto-detected: MCP, OpenAI or Anthropic)
toolclash inspect tools.json

# 2. Generate test questions. Use a DIFFERENT model from the one you bench.
#    The generator only sees each tool's name and argument schema, never its description.
toolclash generate tools.json -o questions.json --provider anthropic:<model>

# 3. Ask the benched model which tool it would call, 5 times per question
toolclash run tools.json questions.json -o run.json --provider openai:<model> -n 5

# 4. Confusion matrix, per-tool accuracy / stability / flip rate, most confused pairs
#    (pass the provider's per-million-token prices for a cost-per-run estimate)
toolclash report run.json --json summary.json --price-in 3 --price-out 15

# 5. CI gate: did adding a tool make an existing one worse?
toolclash run tools_v2.json questions.json -o run_v2.json --provider openai:<model>
toolclash compare run.json run_v2.json --max-accuracy-drop 0.10   # exit 1 on regression
```

No API key? Use `--provider fake` (or `fake:0.15` for a 15% random flip rate so
the report has something to show).

| Provider spec | Needs |
|---|---|
| `openai:<model>` | `OPENAI_API_KEY` |
| `anthropic:<model>` | `ANTHROPIC_API_KEY` |
| `gemini:<model>` | `GEMINI_API_KEY` (uses Google's OpenAI-compatible endpoint) |
| `ollama:<model>` | Ollama running locally; `OLLAMA_HOST` to point elsewhere |
| `fake` / `fake:<flip-rate>` | nothing |

## Improving descriptions

```bash
toolclash improve tools.json questions.json -o tools.improved.json \
    --provider anthropic:<model> --writer anthropic:<model> --rounds 3 -n 3
```

`improve` tests your tools on the `dev` questions, asks the `--writer` model to rewrite
the descriptions of the tools the model mixed up (it is shown those `dev` mistakes,
never the held-out questions), re-tests each rewrite on `dev`, and keeps it only if at
least 2 more questions got better than got worse. It then tests the original and the
best rewrite on the held-out questions, question by question. The rewrite is
recommended only if clearly more held-out questions got better than worse (a sign
test: under a 10% chance that luck alone did it), the model does not call tools more
often for questions that need none, and no tool got worse by more than `--max-drop`.
Only then is `tools.improved.json` written, in the same format as your file with only
descriptions changed. Small question sets rarely reach that bar, so generate enough
questions. Neither output may be one of your input files. With no mistakes on `dev`
it stops after one test run. It may suggest a rewrite, but it never renames,
merges or removes tools: those decisions stay yours.

`examples/confusing_tools.json` is a 10-tool issue tracker with deliberately vague,
overlapping descriptions, for trying this out.

## What the numbers mean

| Number | Meaning |
|---|---|
| **accuracy** | share of samples where the right tool was picked, or a sensible first step (see below) |
| **args ok** | share of right picks whose arguments match the tool's schema: required fields present, right types, allowed values |
| **stability** | average agreement with the majority pick per question; 100% = every repeat gave the same answer |
| **flip rate** | share of a tool's questions where the repeats disagreed — "correct but shaky" |
| **mutual confusion (A, B)** | (A→B + B→A) / all picks for A and B — the pairs whose descriptions need work |
| **over-trigger rate** | share of no-tool samples (every repeat counts) where the model called a tool anyway |

A sample where the model gave no usable answer, because its reply was cut off at the
token limit or it refused, is not counted as "called no tool": `run` warns about it and
`report` leaves it out of every number and says how many there were. If a run stops part
way (API error, Ctrl-C), the picks made so far are kept in `run.partial.json` next to the
output file; `toolclash run ... --resume run.partial.json` (same questions, model, `-n`
and `--split`) keeps those answers and asks only the rest, so nothing you paid for is
asked twice. Files are always read and written as UTF-8, on every platform.

**The gate and chance.** With a few samples per tool, one question answered differently
can move accuracy by 10+ points. So `compare` fails only on a drop past the threshold
that chance would rarely produce (a one-sided Fisher exact test, `--significance 0.05`).
A drop past the threshold that could be luck is printed as `WARN`, with the chance and,
when a tool was added, whether the model ever actually picked the new tool for that
tool's questions. `--strict` fails on every drop past the threshold. More questions or
samples (`-n`) turn warnings into a clear answer either way.

**First steps.** Some requests take two calls: to email Dana you may first look up her
address. When writing a question, the generator also lists tools that are a sensible
*first* call for it. Picking one of those counts as right, is not a confusion, and
`report` lists how often it happened.

**Asking for a missing detail.** "Reply saying yes and send the zoom link" leaves out a
link that no tool can find. For requests like that the generator marks that asking the
user is a reasonable reply. If a tool could look the detail up (an address book, an
event list), the agent is expected to use it, and asking does not count. If the model then calls no tool and asks a question instead, it counts
as right, and `report` lists how often. Calling no tool without asking, or asking when
nothing was missing, still counts as a miss.

**Arguments.** For every right pick, the arguments the model passed are checked against
the tool's schema; `report` shows an "args ok" column and the most common problems
(e.g. `'to' should be array, got str`). Only the top level of the arguments is checked.

**Realistic questions.** About a third of generated requests are written the way people
really type: vague, casual, indirect, with a typo or a missing detail. `--clean` turns
this off.

**Big tool sets and real agents.** `--concurrency N` sends N requests at once. Mind your
API rate limits: every request carries all tool definitions (about 5,000 tokens for 30
tools), so a limit such as 500,000 input tokens per minute allows only ~100 requests a
minute; rate-limited requests are retried up to 6 times, waiting as the API asks. `--system-prompt prompt.txt` tests with your agent's own system prompt
instead of a generic one. With more than 11 tools, `report` lists the top confusions
instead of the full matrix (`--matrix` forces it).

## Anti-cheating rules built in

- Questions are generated from **name + schema only**; descriptions are hidden from the generator.
- `run` warns if the generator and the benched model are the same.
- Ambiguous questions target the **tool pairs easiest to confuse** ("route to A, easy to mistake for B").
  The generator picks those pairs by meaning, from names and schemas only, so look-alikes
  whose names share no words (`create_event` / `schedule_meeting`) are caught too.
  `--pairs-by names` uses shared words in the names instead; an unusable reply falls back to it.
- **No-tool** questions measure over-triggering.
- Every question is hashed into a `dev` or `heldout` split; tune on `dev`, report on `heldout`.

## Example output (fake provider, 4 tools, 15% flip rate)

```
overall accuracy 86%   over-trigger rate 0%

expected \ picked    search_docs  get_doc  send_slack_message  create_ticket  (none)
search_docs                   35        1                   1              3       ·
get_doc                        4       54                  11              1       ·
send_slack_message             2        1                  36              1       ·
create_ticket                  1        1                   ·             38       ·
(none)                         ·        ·                   ·              ·      25

FAIL adding send_slack_message made get_doc 33 points worse on accuracy (100% → 67%)
```

## Status

Core pipeline complete: loaders, generator, runner, report, CI gate, cost
estimate, five providers, and `improve` for suggesting better descriptions. Next: run on real public MCP servers and publish the
numbers; concurrency for large runs; accuracy-vs-tool-count chart.

## Development

```bash
pytest -q
ruff check .
```
