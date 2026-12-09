# cominty-harness-bench

GAIA validation-set baseline for the Cominty harness: a reproducible score, cost
per task and time per task, so harness changes can be measured.

Scope of this first iteration: **GAIA only**, against GPT-6 Luna at **High**
reasoning effort, escalating to **xhigh** only if High proves insufficient.

**Rule that governs the whole runner** (see `bench/runner.py`): a task is never
skipped, converted or simplified because it looks hard for the agent. Not being
able to read an attached file, for instance, is a real harness limitation and
exactly what this suite measures -- it's scored `agent_error` / `timeout`, never
excluded. Two statuses exist for "this never properly reached a result, and it
isn't the agent's fault": `infra_error` is the Cominty API or the network
failing (bench.client catches this itself); `bench_error` is *our* side failing
(an upload, a file download, anything in the runner's own code) -- a single
`bench_error` attempt can never bring the rest of a run down, but no baseline
should be accepted while its count is nonzero. Both are excluded from score
denominators and cost.

## Install

```bash
git clone <this repo>
cd cominty-harness-bench
uv sync
cp .env.example .env   # then fill in the values
```

`cominty-sdk` is a private package (not on the public index) -- point `uv`/`pip`
at wherever Cominty publishes it before `uv sync` will resolve cleanly.

## Configuration (`.env`)

```
COMINTY_API_KEY=                          # Cominty API key (Cominty QA workspace)
COMINTY_USER_ID=                          # user id associated with the API key
COMINTY_BASE_URL=https://ds.cominty.com   # default target, overridden by --base-url
COMINTY_PLAYGROUND_URL=                   # override the recorded playground_url template (e.g. for a local stack); blank = production default
COMINTY_MODEL=GPT-6 Luna                  # default model (catalog display name), overridden by --model
COMINTY_REASONING_EFFORT=high             # default reasoning effort, overridden by --reasoning-effort
HF_TOKEN=                                 # GAIA is a gated dataset on Hugging Face
OPENAI_API_KEY_LUNA=                      # needed by the comparisons/ harnesses that hold GPT-6 Luna fixed
TAVILY_API_KEY=                           # needed by comparisons/managed_deepagent_luna
ANTHROPIC_API_KEY=                        # needed by comparisons/managed_claude_agent (Managed Agents beta)
```

Precedence: command-line option > environment variable > `.env` > built-in default.
The API key must come from the environment you target: a key from one environment
will not work against another one or against localhost. It is never passed on the
command line and never written to logs or run outputs.

`--reasoning-effort` accepts `high` or `xhigh`; `COMINTY_MODEL`/`--model` also accepts the ticket's

slug (`gpt-6-luna`) as an alias.

The agent actually run against is resolved per `(model, reasoning_effort)`:
a known, already-created agent is reused where one exists (today, just
`bench-luna-high`, from the exploration work), otherwise one is derived
(e.g. `bench-gpt-6-luna-xhigh`) and created on first use -- so switching effort
never silently reuses the wrong agent, and the default run never creates a
duplicate of the existing one. `bench.client.ensure_agent` also checks a reused
agent's model still matches before handing back its id. Override with
`--agent-name` if you need a specific agent regardless of this resolution.

## Commands

```bash
inv --list                                       # list available tasks
inv gaia --subset smoke                          # ~10 GAIA tasks, fixed list
inv gaia                                         # full GAIA validation set (165 tasks)
inv gaia --reasoning-effort xhigh                # same run at a higher reasoning effort
inv gaia --label fewer-tools                     # tag a run, e.g. for an ablation
inv gaia --resume runs/<run-id>                  # continue an interrupted run
inv gaia --resume runs/<run-id> --retry-infra     # re-run only infra_error attempts
inv report runs/<run-id>                         # summary table of one run
inv compare runs/<run-a> runs/<run-b>            # score, cost and time deltas between two runs
inv download-gaia                                # snapshot GAIA + GAIA-Verified from Hugging Face
inv make-subsets                                 # regenerate subsets/gaia-smoke.txt and gaia-dev30.txt
inv test                                         # run the test suite (no network)
```

### `inv gaia` options

| Option                 | Default                                       | Notes                                                                                              |
| ---------------------- | --------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `--base-url`         | `COMINTY_BASE_URL`                          | e.g. `https://ds.cominty.com` or `http://localhost:<port>`                                     |
| `--model`            | `COMINTY_MODEL`                             | catalog display name, e.g. `GPT-6 Luna`                                                          |
| `--reasoning-effort` | `COMINTY_REASONING_EFFORT`                  | `high` \| `xhigh`                                                                              |
| `--agent-name`       | known agent, else derived from model + effort | override only if you need a specific agent                                                         |
| `--concurrency`      | 3                                             | 2..5                                                                                               |
| `--subset`           | `smoke`                                     | `full`, `smoke`, `dev30`, or a path to a task-id file                                        |
| `--attempts`         | 1                                             | repeat each task k times in one run folder (variance / pass@k)                                     |
| `--label`            | `dev`                                       | free text folder suffix + run metadata                                                             |
| `--timeout`          | 900                                           | seconds per attempt                                                                                |
| `--idle-timeout`     | 90                                            | seconds the live stream can go quiet before polling `threads.get()` for a stall (see Known gaps) |
| `--drain-timeout`    | 60                                            | seconds to wait for a cancelled attempt to drain after a genuine `--timeout`                     |
| `--max-cost`         | 20.0                                          | USD; stops scheduling new attempts once cumulative cost reaches this                               |
| `--harness-version`  | `unknown`                                   | not yet automated                                                                                  |
| `--resume`           | -                                             | path to an existing `runs/<id>/` to continue                                                     |
| `--retry-infra`      | off                                           | with `--resume`, re-run only attempts whose latest status is `infra_error` or `bench_error`  |

Each run writes `runs/<benchmark>-<timestamp>-<label>/` (git-ignored):
`metadata.json`, `tasks.jsonl` (one line per attempt), raw per-attempt events
under `events/`, and any files the agent produced under `files/`. Gold answers
are never written to run outputs, only `correct` / `correct_verified` booleans --
GAIA's terms forbid resharing the dataset.

## Comparison harnesses (`comparisons/`)

Four more runners, invoked directly as their own module. Three hold **GPT-6 Luna** fixed 
and vary only the agent framework around it, so they're comparable to each other and to Cominty on equal
footing; the fourth necessarily runs **Claude Haiku 5.5** instead, since Anthropic's
Managed Agents product doesn't support third-party models -- compare it against
a Cominty run pointed at `--model "Claude Haiku 5.5" --agent-name <your agent>`,
not the default Luna run. Each writes `runs/<prefix>-<timestamp>-<label>/` in the
same `metadata.json`/`tasks.jsonl` schema as Cominty's own runs, so `inv report`
/ `inv compare` work on them unmodified. All five share the same core flags:
`--subset`, `--effort`, `--attempts`, `--concurrency`, `--timeout` (900 by
default, matching Cominty), `--label`, `--max-cost`, `--resume`.

| Harness | Model | Run command | Needs |
| --- | --- | --- | --- |
| `codex_luna` | GPT-6 Luna | `uv run python3 -m comparisons.codex_luna.runner --subset smoke` | `codex` CLI on PATH, `OPENAI_API_KEY_LUNA` |
| `claude_code_luna` | GPT-6 Luna | `uv run python3 -m comparisons.claude_code_luna.runner --subset smoke` | native `claude` CLI on PATH, `OPENAI_API_KEY_LUNA` (spins up its own local LiteLLM proxy) |
| `managed_deepagent_luna` | GPT-6 Luna | `uv run --with langgraph-sdk --with python-dotenv python3 -m comparisons.managed_deepagent_luna.runner --subset smoke` | `OPENAI_API_KEY_LUNA`, `TAVILY_API_KEY` (spins up its own local `mda dev` server(s)) |
| `managed_claude_agent` | Claude Haiku 5.5 | `uv run --with anthropic python3 -m comparisons.managed_claude_agent.runner --subset smoke` | `ANTHROPIC_API_KEY` (hosted product -- no local server) |


## Repository layout

```
bench/
  config.py     Settings, CLI > env > .env > default precedence
  client.py     Cominty API: agent, upload, run_task -> TaskResult
  gaia.py       dataset loading, GAIA-Verified join, prompt, answer extraction
  scoring.py    wrapper over the vendored official scorer
  vendor/scorer.py   official GAIA scorer, unmodified
  pricing.py    optional recomputation of cost from a dated price list
  runner.py     run orchestration: resume, budget guard, per-attempt recording
  stats.py      bootstrap CI, pass@k / pass^k, paired deltas
  report.py     inv report / inv compare (Rich tables)
scripts/download_gaia.py   snapshot GAIA + GAIA-Verified from Hugging Face
subsets/        committed task-id lists (gaia-smoke.txt, gaia-dev30.txt, ...)
pricing/        dated USD/1M-token tables (not required for the ticket's acceptance criteria)
comparisons/    4 standalone GAIA runners (see "Comparison harnesses" above),
                each its own runner.py + whatever framework-specific files it needs
tests/          unit tests, no network, no real GAIA content
data/, runs/    git-ignored: downloaded dataset and run outputs
```

## Testing

`inv test` (or `uv run pytest`)
