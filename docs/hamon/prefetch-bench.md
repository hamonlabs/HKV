# Prefetch baseline benchmark (Phase 1)

Measures HorizonKV's MLX decode path at several cold-tier `refresh_interval` values
(default 1, 8, 16, 32) on 128K-class RULER needle-in-a-haystack prompts, plus a plain
MLX full-KV recall reference. Script: `scripts/hamon_prefetch_bench.py`.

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

## Setup (once, from a fresh clone)

Requirements: Apple Silicon Mac, Python 3.12 to 3.14 (upstream verified 3.14), git,
**about 40 GB free disk**: models ~5 GB, plus saved 128K sessions of ~2-3 GB each.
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
gated; Qwen2.5-0.5B-Instruct 4-bit, ~0.3 GB, for the smoke test):

```bash
python scripts/hamon_prefetch_bench.py --fetch-models all --models-dir ~/hamon-bench/models
```

(Equivalent with the Hugging Face CLI:
`hf download mlx-community/Meta-Llama-3.1-8B-Instruct-4bit --revision 241a666dad6cb93c8ff213d39a7f34a36bf26db4 --local-dir ~/hamon-bench/models/llama-3.1-8b-instruct-4bit`
and
`hf download mlx-community/Qwen2.5-0.5B-Instruct-4bit --revision a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3 --local-dir ~/hamon-bench/models/qwen2.5-0.5b-instruct-4bit`.)

## 1. Smoke test (a few minutes)

```bash
cd ~/hamon-bench/HKV && source .venv/bin/activate
python scripts/hamon_prefetch_bench.py --smoke \
  --model ~/hamon-bench/models/qwen2.5-0.5b-instruct-4bit \
  --out ~/hamon-bench/out/smoke
echo "exit code: $?"
```

Pass criteria:

- exit code 0;
- `~/hamon-bench/out/smoke/summary_by_ri.csv` has rows for refresh_interval `1`, `8`
  and `stock_full_kv`;
- `summary.csv` column `decode_paths` says `flash` (the refresh-interval path);
- the log line `RI=1 traces: [...]` lists three files.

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

## 2. Full run (target under 3 h)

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

Exit codes: `0` all done; `2` finished with some failed runs (details in
`bench.log`); `3` stopped at the time budget. For `2` or `3`, run the same command
again: finished (refresh_interval, sample) files are skipped, saved sessions are
reused, only missing or failed runs are redone.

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
  `du -sh ~/hamon-bench/out/full/sessions`. When you are done with a run directory
  (results copied, no rerun planned), free the space with
  `rm -rf ~/hamon-bench/out/full/sessions ~/hamon-bench/out/full/work ~/hamon-bench/out/full/ref`
  (results, CSVs, log and traces are kept). A later rerun then prefills those samples
  again.

## 3. Files to bring back

```bash
cd ~/hamon-bench/out
tar czf prefetch_full.tgz --exclude 'full/sessions' --exclude 'full/work' --exclude 'full/ref' full
tar czf prefetch_smoke.tgz --exclude 'smoke/sessions' --exclude 'smoke/work' --exclude 'smoke/ref' smoke
tar czf prefetch_overhead.tgz --exclude 'overhead/main-*' --exclude 'overhead/work' overhead
```

The archives contain `results.json`, `summary.csv`, `summary_by_ri.csv`,
`manifest.json` (config, versions, chip), `bench.log`, `results/` and `traces/`.
`sessions/`, `ref/` and `work/` are scratch; the script deletes them as samples
complete.

## Options worth knowing

- `--ri 1 8 16 32`, `--tasks ...`, `--samples-per-task N`, `--target-tokens N`
- `--cold-quant int8|wht4|wht3`, `--no-value-residual`, `--hot-window N`
- `--no-stock` skips the full-KV reference; `--no-evict` keeps the OS file cache warm
- `--keep-sessions` keeps the saved prefill sessions (several GB each)
- `--dry-run` runs the whole pipeline on a fake backend without MLX (CI / Linux)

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
