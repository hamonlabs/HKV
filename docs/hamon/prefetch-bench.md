# Prefetch baseline benchmark (Phase 1)

## One command on the Mac (start here)

`scripts/hamon_mac_run_all.sh` runs everything below plus the stage 1 drift arms
([drift-refresh.md](drift-refresh.md)) in one go: unattended, no questions, safe to rerun.
On a fresh Mac (or an existing `~/hamon-bench`), paste this one line, with `<stage1-sha>`
replaced by the commit you were given:

```bash
mkdir -p ~/hamon-bench && cd ~/hamon-bench && { [ -d HKV/.git ] || git clone https://github.com/hamonlabs/HKV.git; } && cd HKV && git fetch origin && git checkout --detach <stage1-sha> && bash scripts/hamon_mac_run_all.sh --stage1-sha <stage1-sha>
```

What it does, in order (it prints the plan with a time per step and the expected finish time
at the start, and logs everything to `~/hamon-bench/run_all.log`):

1. Setup: clones or fetches `~/hamon-bench/HKV`, makes two detached worktrees
   (`~/hamon-bench/wt/baseline-<sha>` at the Phase 1 commit `fa8e2cf`, and
   `~/hamon-bench/wt/stage1-<sha>`), one venv each (Python from
   `scripts/hamon_pick_python.sh`, `pip install -e . -c constraints-apple-silicon.txt`,
   `psutil==7.2.2`), and downloads the models + LongBench v2 data into
   `~/hamon-bench/models` only if they are missing.
2. Baseline: smoke test (if it fails, the script stops and says why), hook overhead check,
   then the needle, longgen and longbench suites.
3. Stage 1: smoke test with a drift arm, the overhead-control smoke (`--tau 1e9`), tau per
   layer from the baseline needle traces, then arms A (fixed RI 1/8/16/32), B (drift cap 32)
   and C (drift cap 128) on needle, longgen and longbench. No `stock_full_kv` here: the
   baseline has the full-KV reference on the same items. If the stage 1 smoke fails, stage 1
   stops and the baseline results are still packed.
4. One tarball: `~/hamon-bench/hkv-results-<YYYY-MM-DD>.tar.gz` with every output folder
   and the logs (no models, no saved sessions). It prints the path and size at the end, with a
   pass/fail line and the time per step.

The whole run is wrapped in `caffeinate -dims`, so the Mac stays awake. **Expected time:
about 8 h 40 min; pessimistic about 13 h** (every suite using its full time budget). A
suite that stops at its budget or with failed runs is rerun once automatically, which can
add up to that suite's budget again. Disk: about 40 GB free.

**If it stops or a step says FAIL:** run the same line again. Finished steps are skipped
(done-markers in `~/hamon-bench/state/`), and an unfinished suite resumes where it stopped.
If `stock_full_kv` runs out of memory twice in a baseline suite, the script reruns that
suite with `--no-stock` by itself and says so in the summary. If the baseline smoke test
fails, look at the lines printed above the summary (also in `~/hamon-bench/logs/`). The
script never touches `~/Workspace/Projects/HKV`: it refuses to run if any of its paths is
inside that folder.

`--baseline-sha <sha>` changes the baseline commit; `--dry-run` runs the whole flow on any
machine without MLX (the bench scripts' own dry-runs), as the tests do.

The sections below describe the individual commands the script runs.

## What the benchmark is

Measures HorizonKV's MLX decode path at several cold-tier `refresh_interval` values
(default 1, 8, 16, 32) on 128K-class prompts, plus a plain MLX full-KV reference arm
(`stock_full_kv`). Script: `scripts/hamon_prefetch_bench.py`.

Three suites, picked with `--suite` (each one is its own command, writes to its own
`--out` directory, has its own time budget and resumes on its own):

- `needle` (default): RULER needle-in-a-haystack, short answers, recall.
- `longgen`: ~512-token free-running answers that must pull facts from several depths
  of a ~128K document, graded per check (see "Long-generation suite"). This is the
  suite aimed at the gap between refresh intervals: a long answer keeps querying the
  cold tier while it is written.
- `longbench`: LongBench v2 items whose prompt fits the 128K window, accuracy per arm.
  LongBench v2 answers are a single letter (A-D), so a run shows little of the
  refresh-interval gap; it is a sanity check on real long documents, not the main signal.

Time on an M5 Pro class Mac (pessimistic estimates the script prints at start): needle
about 115 min (budget 175), longgen about 75 min (budget 90), longbench about 45 min
(budget 60). The two new suites add about 2 h.

Everything below runs non-interactively from a fresh clone on Apple Silicon. The
instrumentation it uses (`palimpsest/mlx_x0/prefetch_probe.py`) is off unless the
benchmark installs a recorder, so normal HorizonKV use is unchanged.

## What it records

Per (refresh_interval, sample), one JSON file in `results/riNNN/`:

- decode tokens/s and per-step decode time; prefill time (each sample is prefilled
  once, saved with `horizonkv.save_session`, and re-opened with
  `load_session(refresh_interval=ri)` for every interval, so all intervals start
  from the identical prefill state). **Warm-up:** `decode_tps` leaves out decode
  step 0, which carries the Metal kernel compile and first-touch cost (it also holds
  the first refresh after the session load, at every interval). `decode_tps_median`
  (1 / median step time, also without step 0) and `decode_tps_all_steps` are reported
  next to it; the raw `decode_step_s` list keeps every step;
- refresh wait: wall time blocked on cold-tier refresh (block selection + SSD reads +
  value residual), total and per decode step, measured after `mx.eval` of the query so
  earlier GPU work is not counted. It is split into `refresh_read_total_s` (time inside
  the cold-tier reads, from `GroupL4Archive.total_read_ms`; `read_ms` per refresh in
  the events) and `refresh_other_total_s` (the rest: block selection, host copies,
  value residual). Timed runs record only cheap counters; block ids are built only in
  the untimed trace pass;
- refresh count per layer and the cause of each refresh: `interval` (working set aged
  out), `hot_window` (hot-window promotion invalidated it), `new_chunk` (multi-token
  chunk), `empty` (no working set yet, e.g. the first step after a session load);
- recall: RULER grader from `scripts/58_bench_ruler_longbench_v2.py`;
- KL(RI=1 || RI) and top-1 agreement, teacher-forced on the RI=1 token stream so every
  position has the same prefix;
- memory:
  - `mx_peak_gib`: MLX peak during the run (all live MLX buffers, including the model
    weights and, from the first `stock_full_kv` arm on, the kept second model copy);
  - `mx_base_gib`: MLX active memory just before the run starts (weights plus any
    kept model copy);
  - `mx_peak_over_base_gib` = peak - base: what opening the session and decoding
    added. **Use this one to compare samples and intervals**; the raw peak jumps by
    the size of the stock model copy after sample 1's stock arm;
  - `rss_peak_gib`: peak process RSS. On macOS RSS leaves out most Metal / unified
    memory allocations, so this is the host-side (numpy, reads) peak, not the total
    footprint;
- cold-tier bytes: HorizonKV's logical byte counter, the OS physical counters
  (system-wide disk read bytes and this process's block reads), and a verdict
  (`ssd (file cache bypassed)`, `file cache (reads were cached)`, `mixed`).
  HorizonKV opens cold-tier files with `F_NOCACHE` on macOS; on top of that the script
  evicts the saved session files from the OS file cache before every run
  (`msync(MS_INVALIDATE)`, no sudo). The verdict shows whether that worked. If a run
  read more than 64 MiB without an `ssd` verdict, the log prints a `WARNING` line and
  the result gets `cache_warning` (also a column in `summary.csv`); the final summary
  counts them.

At RI=1 an extra, untimed teacher-forced pass on the same token stream writes
`traces/<sample>/`:

- `ri001_block_ids.jsonl.gz`: one line per (decode step, layer) with the selected cold
  block ids per KV group (`position // box_block_size`);
- `ri001_queries.npz`: mean pre-RoPE query per KV group, `queries[steps, layers, groups, head_dim]`, fp16;
- `ri001_gold_in_ws.npz`: share of the needle's token positions held in hot / L2 or the
  selected cold blocks, per step and layer (diagnostic only; needle positions never
  reach the selection logic).

`results/stock_full_kv/` holds the plain MLX KV cache run (no offload) on the same
prompts: recall, prefill time, decode tokens/s, peak memory.

Every suite writes the same per-run fields (decode tok/s without step 0, refresh wait
and read time, refresh counts and causes, KL/top-1 vs RI=1, `mx_peak_over_base_gib`,
`cache_verdict`, traces at RI=1). `summary.csv` also has `suite`, `sample_idx` and
`grade_checks`. Tau for drift-adaptive refresh is tuned on odd `sample_idx` and reported
on even `sample_idx`; every suite's default plan has both.

### Long-generation suite (`--suite longgen`)

The document, the task prompts and the graders come from
`scripts/54_eval_qwen4_long_gen_io.py`; the builders live in `scripts/hamon_bench_tasks.py`.
A technical document (source files) of exactly `--target-tokens` tokens (default 129024)
has seven planted blocks at 10%-81% depth. Tasks (default: the first two):

- `code_gen`: write three functions from specifications at 12%, 48% and 81%; graded by
  running script 54's six unit tests on the extracted code in a subprocess (5 s limit).
  Checks: `t1_parse_happy` ... `t6_reconcile_empty_and_void_only`.
- `multihop_correction`: policy v1 at 18%, a derived rule at 44%, a superseding erratum
  at 76%. Checks: `active_retry_19`, `active_region_ap_northeast_1`, `unchanged_ttl_900`
  (active vs superseded values), `correction_explained`, `no_stale_as_active`,
  `multihop_backoff_cap_76` (multi-hop arithmetic). `no_stale_as_active` passes for any
  answer that states no stale value, so read it together with the active-value checks.
- `cross_section_runbook` (opt-in): a JSON block with facts from all seven blocks.

Answers are up to 512 tokens (`--max-new-tokens`). Sample 0 is exactly script 54's
document; every other sample rotates the filler files and moves all blocks by the same
small depth shift (at most 6%), so odd and even samples are different documents with
the same facts. Default plan: 4 prompts (both tasks x sample 0 and 1). Per result:
`score` (share of checks passed), `grade.checks` (each check), `grade.detail`,
`grade.health` (4-/8-gram repetition). Per arm: `summary_by_ri.csv` has `score_mean`
plus one `score_<task>` column; `summary_by_check.csv` has the pass rate of every check
per (arm, task), plus `score_mean`. The RI=1 trace `ri001_gold_in_ws.npz` watches the
planted blocks the task needs.

### LongBench v2 suite (`--suite longbench`)

Uses script 58's LongBench v2 prompt template and answer extractor and its selection
(per domain, easy and hard interleaved, shortest first), with three changes: the
dataset is pinned (`zai-org/LongBench-v2`, formerly `THUDM/LongBench-v2`, revision
`2b48e494`, `data.json` sha256 `15d61c22...`), only prompts of 64000 to 129024 tokens
(chat template included) are used, so every item fits the 128K window with room for the
answer, and the picks go round-robin over the six domains. Default: 8 items (all six
domains, both difficulties; mean about 81K tokens), answers up to 32 tokens. The
selection is made once and stored in `<out>/longbench_selection.json`; a rerun reuses it,
and other settings in the same `--out` are refused. Per result: `score` (1 = correct
letter), `grade.checks` (`correct`, `answered`), `longbench` (id, domain, difficulty).
Per arm: `accuracy` in `summary_by_ri.csv`.

## Setup (once, from a fresh clone)

Requirements: Apple Silicon Mac, Python 3.12 to 3.14 (upstream verified 3.14), git,
**about 40 GB free disk**: models and LongBench v2 data ~5.5 GB, plus saved 128K sessions of ~2-3 GB each.
A finished sample deletes its session, but a sample with a failed run keeps it so
a rerun can reuse it, so several can pile up after failures (see "After a crash or
failed runs").

```bash
cd ~/hamon-bench
git clone https://github.com/hamonlabs/HKV.git
cd HKV
git checkout feat/1-prefetch-bench        # or the exact commit you were given
PY=$(sh scripts/hamon_pick_python.sh)     # prints a Python 3.12-3.14, or the exact install command
"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e . -c constraints-apple-silicon.txt
python -m pip install psutil==7.2.2
```

`scripts/hamon_pick_python.sh` takes the first of `python3.14`, `python3.13`,
`python3.12`, `python3` that is 3.12-3.14. If there is none (e.g. `python3` is the
Command Line Tools 3.9), it prints the command to run instead (`brew install
python@3.12`) and exits 1, so `PY` is empty and `"$PY" -m venv` fails; run that
command, then the block again.

Download the two pinned model snapshots (Llama-3.1-8B-Instruct 4-bit, ~4.5 GB, not
gated; Qwen2.5-0.5B-Instruct 4-bit, ~0.3 GB, for the smoke test) and the pinned
LongBench v2 `data.json` (~465 MB, public, not gated; the sha256 is checked):

```bash
python scripts/hamon_prefetch_bench.py --fetch-models all --models-dir ~/hamon-bench/models
```

The data lands in `~/hamon-bench/models/longbench-v2/data.json`, next to the models; the
longbench suite finds it there from `--model` (or pass `--longbench-data <path>`). If it
is missing, the suite downloads it into the Hugging Face cache at start.

(Equivalent with the Hugging Face CLI:
`hf download mlx-community/Meta-Llama-3.1-8B-Instruct-4bit --revision 241a666dad6cb93c8ff213d39a7f34a36bf26db4 --local-dir ~/hamon-bench/models/llama-3.1-8b-instruct-4bit`
and
`hf download mlx-community/Qwen2.5-0.5B-Instruct-4bit --revision a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3 --local-dir ~/hamon-bench/models/qwen2.5-0.5b-instruct-4bit`.)

## 1. Smoke test (about 10 minutes)

```bash
cd ~/hamon-bench/HKV && source .venv/bin/activate
python scripts/hamon_prefetch_bench.py --smoke \
  --model ~/hamon-bench/models/qwen2.5-0.5b-instruct-4bit \
  --out ~/hamon-bench/out/smoke
echo "exit code: $?"
```

The smoke run covers all three suites with one model load, one subdirectory each:
`needle` (2 RULER prompts of 4096 tokens), `longgen` (one `multihop_correction` prompt
of 4096 tokens, answers up to 64 tokens) and `longbench` (the shortest LongBench v2 item
that fits 16384 tokens, about 12.6K, answers up to 16 tokens), each at RI 1 and 8 plus
`stock_full_kv`. The 0.5B model's grades mean nothing here; the smoke run only proves
every suite runs end to end. Add `--suite <name>` to smoke a single suite.

Pass criteria:

- exit code 0, and the last line `Suites finished: {'needle': 0, 'longgen': 0, 'longbench': 0}`;
- in each of `~/hamon-bench/out/smoke/{needle,longgen,longbench}/`, `summary_by_ri.csv`
  has rows for refresh_interval `1`, `8` and `stock_full_kv`, and `summary.csv`
  column `decode_paths` says `flash` (the refresh-interval path);
- `longgen/` and `longbench/` also have `summary_by_check.csv`; `longbench/bench.log`
  shows `LongBench v2 data: ... (sha256 ok)`;
- the log line `RI=1 traces: [...]` lists three files for needle and longgen, two for
  longbench (no gold positions for a letter answer).

## 1b. Hook speed check: main vs this branch (about 10 minutes)

Shows that the recorder hooks cost nothing when the recorder is off: decode
tokens/s of upstream `main` (9e08461) against this branch, same model, prompt and
settings, recorder not installed. Run it after the smoke test and before the full run.

```bash
cd ~/hamon-bench/HKV && source .venv/bin/activate
python scripts/hamon_hook_overhead.py \
  --model ~/hamon-bench/models/qwen2.5-0.5b-instruct-4bit \
  --out ~/hamon-bench/out/overhead
echo "exit code: $?"
```

How it works: `git archive 9e08461` puts the main tree in `<out>/main-9e08461/`
(this checkout is untouched, the same venv is used). Each measurement is a fresh
process that imports HorizonKV from one tree only (checked), prefills the same 4096
token prompt, decodes 8 untimed + 128 timed greedy steps at refresh_interval 1 (the
hooked refresh branch runs on every step, the worst case). Arms alternate main,
branch, main, ... with one uncounted warm-up per arm and 5 counted runs per arm.
Rerunning the same command reuses finished runs.

Output: `overhead.json` (mean, spread, min/max per arm, difference in %, a ~95%
noise band and a verdict), `overhead.csv` (one row per run), `overhead.log`, and
`runs/`. Pass criteria: verdict `no measurable difference` and
`tokens_identical_across_runs: true` (both trees produce the same tokens). Options:
`--repeats N`, `--target-tokens N`, `--decode-tokens N`, `--ri N`, or a larger model
with `--model ~/hamon-bench/models/llama-3.1-8b-instruct-4bit --target-tokens 16384`.

## 2. Full runs

Run the three commands one after another (any order; needle first is the usual one).
Each resumes on its own: if one crashes or stops at its budget, rerun that same command
and only its missing runs are done; the other suites are not touched.

### 2a. needle (about 115 min, budget 175)

```bash
cd ~/hamon-bench/HKV && source .venv/bin/activate
caffeinate -dims python scripts/hamon_prefetch_bench.py \
  --model ~/hamon-bench/models/llama-3.1-8b-instruct-4bit \
  --out ~/hamon-bench/out/full
echo "exit code: $?"
```

Defaults: 3 RULER tasks (`niah_multikey_2`, `niah_multivalue`, `niah_multiquery`)
x 4 samples = 12 prompts of ~129K tokens, RI 1 8 16 32, cold codec `wht4` with value
residual (the HorizonKV v0.8 configuration), hot window 512, plus `stock_full_kv`.
The script prints a pessimistic estimate at start (about 115 min) and a refined one
after each sample. It stops starting new samples once the next one would pass
175 min (`--time-budget-min`).

### 2b. longgen (about 75 min, budget 90)

```bash
cd ~/hamon-bench/HKV && source .venv/bin/activate
caffeinate -dims python scripts/hamon_prefetch_bench.py --suite longgen \
  --model ~/hamon-bench/models/llama-3.1-8b-instruct-4bit \
  --out ~/hamon-bench/out/longgen
echo "exit code: $?"
```

Defaults: 4 prompts of 129024 tokens (`code_gen` and `multihop_correction`, samples 0
and 1), answers up to 512 tokens, RI 1 8 16 32 plus `stock_full_kv`. Options:
`--longgen-items N`, `--longgen-tasks ...` (add `cross_section_runbook`),
`--max-new-tokens N`, `--time-budget-min N`.

### 2c. longbench (about 45 min, budget 60)

```bash
cd ~/hamon-bench/HKV && source .venv/bin/activate
caffeinate -dims python scripts/hamon_prefetch_bench.py --suite longbench \
  --model ~/hamon-bench/models/llama-3.1-8b-instruct-4bit \
  --out ~/hamon-bench/out/longbench
echo "exit code: $?"
```

Defaults: 8 LongBench v2 items of 64K-129K tokens over all six domains, answers up to 32
tokens, RI 1 8 16 32 plus `stock_full_kv`. Choosing the items tokenizes the candidate
prompts once (under a minute) and stores them in `longbench_selection.json`. Options:
`--longbench-items N`, `--longbench-min-tokens N`, `--longbench-data <path>`.

### Exit codes and reruns (all suites)

Exit codes: `0` all done; `2` finished with some failed runs (details in
`bench.log`); `3` stopped at the time budget. For `2` or `3`, run the same command
again: finished (refresh_interval, sample) files are skipped, saved sessions are
reused, only missing or failed runs are redone. A suite refuses an `--out` directory
that holds another suite's results.

### After a crash or failed runs

- **Any other exit** (the process aborts or is killed, no exit code 0/2/3, e.g. a
  Metal out-of-memory abort: MLX usually ends the process instead of raising an
  error, so the script cannot record it): run the same command once more. It resumes
  where it stopped.
- **If it dies again in the same place**, look at the last lines of `bench.log`. If
  the last thing started was `stock_full_kv` (plain MLX cache at 128K needs the most
  memory), rerun with `--no-stock` added. The HKV runs and their results are complete
  without it; only the full-KV recall reference is missing.
- **Disk:** a sample whose runs did not all finish keeps its saved session in
  `<out>/sessions/<sample>/` (~2-3 GB at 128K) for the rerun. Check with
  `du -sh ~/hamon-bench/out/full/sessions` (same for `out/longgen`, `out/longbench`).
  When you are done with a run directory (results copied, no rerun planned), free the
  space with
  `rm -rf ~/hamon-bench/out/full/sessions ~/hamon-bench/out/full/work ~/hamon-bench/out/full/ref`
  (results, CSVs, log and traces are kept). A later rerun then prefills those samples
  again.

## 3. Files to bring back

```bash
cd ~/hamon-bench/out
tar czf prefetch_smoke.tgz --exclude '*/sessions' --exclude '*/work' --exclude '*/ref' smoke
tar czf prefetch_overhead.tgz --exclude 'overhead/main-*' --exclude 'overhead/work' overhead
tar czf prefetch_full.tgz --exclude 'full/sessions' --exclude 'full/work' --exclude 'full/ref' full
tar czf prefetch_longgen.tgz --exclude 'longgen/sessions' --exclude 'longgen/work' --exclude 'longgen/ref' longgen
tar czf prefetch_longbench.tgz --exclude 'longbench/sessions' --exclude 'longbench/work' --exclude 'longbench/ref' longbench
```

The archives contain `results.json`, `summary.csv`, `summary_by_ri.csv`,
`manifest.json` (config, versions, chip), `bench.log`, `results/` and `traces/`; the
longgen and longbench ones also `summary_by_check.csv`, and longbench
`longbench_selection.json`. `sessions/`, `ref/` and `work/` are scratch; the script
deletes them as samples complete.

## Options worth knowing

- `--suite needle|longgen|longbench` (one suite per `--out`)
- `--ri 1 8 16 32`, `--tasks ...`, `--samples-per-task N`, `--target-tokens N` (needle;
  `--target-tokens` also sets the longgen prompt size and the longbench length limit)
- `--longgen-items N`, `--longgen-tasks ...`, `--longbench-items N`,
  `--longbench-min-tokens N`, `--longbench-data <path>`, `--max-new-tokens N`
- `--cold-quant int8|wht4|wht3`, `--no-value-residual`, `--hot-window N`
- `--no-stock` skips the full-KV reference; `--no-evict` keeps the OS file cache warm
- `--keep-sessions` keeps the saved prefill sessions (several GB each)
- `--time-budget-min N` sets the suite's hard stop (defaults 175 / 90 / 60)
- `--dry-run` runs every suite on a fake backend without MLX (CI / Linux)
- `--drift-caps 32 128`, `--tau`, `--tau-file`: drift-adaptive refresh arms, see
  [drift-refresh.md](drift-refresh.md)

## Notes and limits

- Only the GQA MLX path (Llama, Qwen2/3, Mistral, ...) is instrumented; other model
  families are refused.
- Refresh timing covers the flash-decode refresh (`_query_l4_packed` + value residual).
  If a model falls back to the generic decode path (`decode_paths` = `generic`), HKV
  queries the cold tier every step regardless of `refresh_interval`; the residual on
  that path is not inside the timed window.
- Refreshes on the MLX GQA path are not staggered across layers: all layers refresh on
  the same step. Per-step wait therefore spikes every `refresh_interval` steps.
- `physical_bytes_read_system` is system-wide; keep the Mac otherwise idle.
- Result files carry `schema_version` 2. Files from an older version of the script
  are not counted as finished, so a rerun redoes them.
- Llama-3.1's native window is 131072 tokens, so the default prompt size is
  131072 - 2048 = 129024 tokens to leave room for the chat template and the answer.
  The same 129024 is the longest LongBench v2 prompt the longbench suite accepts (313 of
  the 503 items fit; 126 of those are 64K or longer).
- LongBench v2 answers are a single letter, so its accuracy moves little between
  refresh intervals; the long-generation suite is the one built to show that gap.
- The longgen code grader runs the model's code in a separate Python process
  (`python -I`, 5 s limit), as script 54 does.
