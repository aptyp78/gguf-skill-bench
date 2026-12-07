# gguf_skill_bench

A benchmark suite for local GGUF models. It runs a fixed battery of **Go**,
**HTML**, **agent** (tool-calling / code-fixing), **needle-in-a-haystack**,
**structured-output**, **function-calling**, **planning**, **verify-command
generation**, **one-shot execution** and **Russian-text quality** tasks against
a model served by [`llama-server`](https://github.com/ggml-org/llama.cpp),
then scores each task with built-in graders and reports a skill score, a
difficulty-weighted score, generation speed (tok/s, TTFT) and `llama-bench`
numbers. It can also **rank models for a given llama-runner profile**
(root/auto/author/coder/deep) and emit a ready-to-paste config snippet.

The whole thing is a single dependency-free Python 3 script — no pip install
required.

> **Russian version:** [README_RU.md](./README_RU.md)

## What it does

For every `.gguf` file in the model directory it:

1. Starts `llama-server` for that model and waits for `/health`.
2. Picks a safe GPU-offload (`--ngl`) level — either with a quick
   `--fit-target` probe or by walking an ngl ladder.
3. Measures **speed**: native `/completion` timings (warmup + median over
   `--speed-reps`) and streaming TTFT.
4. Runs the **task battery** (Go, HTML, agent, struct, tools, needle, plan,
   verify, step, ru) and grades each answer with a local grader — no API, no
   network.
5. Runs **`llama-bench`** for prompt/token throughput at configurable depths
   and thread counts, and samples peak VRAM.
6. Optionally checks **determinism** (two identical `temp=0` requests) and
   compares against a previous run to flag regressions.

Results are written after every model to `results.json`, `results.tsv` and
`results.md`, plus per-task transcripts in `transcripts/`. In `--profile`
mode it also writes `recommendation.json` with a ranked shortlist and a
config snippet to paste into your llama-runner config.

## Requirements

- Python 3.8+ (standard library only).
- [`llama-server`](https://github.com/ggml-org/llama.cpp) and
  [`llama-bench`](https://github.com/ggml-org/llama.cpp) on `PATH`
  (or via `--server-bin` / `--bench-bin`).
- A directory of `.gguf` files — one file per model.
- **Go toolchain** (`go`, `gofmt`) to run the Go and agent tasks. Without it,
  those categories are skipped with a warning.
- `nvidia-smi` is optional — only used to sample VRAM and pick GPU layers.
- For `--profile` mode: a llama-runner config file
  (`--runner-config`, default `~/.config/llama-runner/config.json`) with the
  profile you want to select a model for.

## Quick start

```bash
# sanity check the graders, contracts and profile logic (no model needed)
./gguf_skill_bench.py --self-test

# list the built-in tasks
./gguf_skill_bench.py --list-tasks

# full run against a model directory (general capability analysis)
./gguf_skill_bench.py ~/GGUF

# quick run, custom server args
LLAMA_EXTRA_ARGS="-c 32768 --parallel 1 --reasoning off" \
./gguf_skill_bench.py ~/GGUF --quick

# general run over several dirs, capped at 3 models
./gguf_skill_bench.py ~/GGUF ~/more-models --quick --limit 3

# select a model for a llama-runner profile
./gguf_skill_bench.py ~/GGUF --profile coder
./gguf_skill_bench.py ~/GGUF --profile auto --runner-config /path/config.json
./gguf_skill_bench.py ~/GGUF --profile deep --resume
```

## Task categories

| Category | What it tests | Graded by |
|---|---|---|
| `go` | Generate / fix Go code that compiles and passes hidden tests | local `go test -race` |
| `html` | Build semantic, accessible, well-formed HTML | DOM checks |
| `agent` | Multi-step tool use: read/edit files, run `go test`, fix bugs | sandbox + grader |
| `struct` | Return strictly schema-valid JSON (`response_format=json_schema`) | JSON-Schema validation |
| `tools` | Single-call function calling with correct tool + arguments | tool/arg matching |
| `needle` | Retrieve a fact from a long context (4k…128k tokens) | exact-match |
| `plan` | llama-runner plan: JSON, DAG, preflight, verify-discrimination | plan coverage |
| `verify` | Generate a verify-command on good/bad fixtures | tool/arg matching |
| `step` | One-shot execution: prior-context, retry, artifact, summary | grader |
| `ru` | Quality of Russian-language text | grader |

A subset of tasks can be run with `--quick` (tasks marked quick only).
Per-category and per-task filtering is available via `--cat` and `--task`
(both repeatable), e.g. `--cat needle` or `--task needle_128k --task go_hello`.
Exact task-ids come from `--list-tasks`; unknown ids/categories fail fast.

## Modes

- **General** (no `--profile`) — runs the full task battery against every
  model and, at the end, prints the best candidate for each llama-runner
  profile (root/auto/author/coder/deep) over the same runs.
- **Profile** (`--profile NAME`) — runs only that profile's tasks with the
  profile's server args (read from your llama-runner config), ranks the
  models by profile score, and writes `recommendation.json` with a ranked
  shortlist and a `"model"` snippet for the right config target.

## Metrics

- **Skill** — mean score across categories that produced a result.
- **SkillW** — difficulty-weighted score (weights `easy:medium:hard`, default
  `1:2:3`, via `--weights`).
- **Repeats** — `--repeats` runs at a non-zero `--temperature` give
  mean±std and an unbiased `pass@k`.
- **Determinism** — two identical `temp=0` requests; hashes must match.
- **Speed** — median tok/s (native `/completion`, fallback to streaming) and
  TTFT from streaming.
- **Profile score** — weighted score + coverage (share of the profile's tasks
  actually executed) in `--profile` mode; coverage < 100% means the verdict
  is preliminary (quick/limit/skip).
- **Regressions** — `--compare previous/results.tsv --regress-threshold 5`
  highlights pp/tg/tok/s drops deeper than the threshold.

## Reproducibility

Every run records a fingerprint and full environment (script version, server
argv, Go version, GPU/driver, timestamps, raw `llama-bench` rows) in
`results.json`. Use `--resume` to reuse completed models from a previous run
when the model file, model key and settings match.

## Configuration

Every flag has an environment-variable override (see `--help`). Highlights:

| Flag | Default | Meaning |
|---|---|---|
| `--port` | `8080` | `llama-server` port |
| `--ready-timeout` | `600` | seconds to wait for the server to be ready |
| `--server-args` | `-c 32768 --parallel 1 --reasoning off` | extra `llama-server` args (appended after profile args in `--profile` mode) |
| `--runner-config` | `~/.config/llama-runner/config.json` | llama-runner config (required in `--profile` mode) |
| `--bench-bin` | `llama-bench` | `llama-bench` binary |
| `--ngl-ladder` | `999 64 48 40 32 24 16 8 0` | GPU-layer ladder to try |
| `--quick` | off | run only tasks marked `quick` |
| `--task` | – | run only the given task id(s), repeatable (see `--list-tasks`) |
| `--cat` | – | run only the given category(ies), repeatable |
| `--limit` | `0` | cap on number of models (`0` = all) |
| `--resume` | off | reuse completed models from `results.json` |

Run `./gguf_skill_bench.py --help` for the full, documented list.

## License

See [LICENSE](./LICENSE).
