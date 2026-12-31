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
  from the identical prefill state);
- refresh wait: wall time blocked on cold-tier refresh (block selection + SSD reads +
  value residual), total and per decode step, measured after `mx.eval` of the query so
  earlier GPU work is not counted;
- refresh count per layer and the cause of each refresh: `interval` (working set aged
  out), `hot_window` (hot-window promotion invalidated it), `new_chunk` (multi-token
  chunk), `empty` (no working set yet, e.g. the first step after a session load);
- recall: RULER grader from `scripts/58_bench_ruler_longbench_v2.py`;
- KL(RI=1 || RI) and top-1 agreement, teacher-forced on the RI=1 token stream so every
  position has the same prefix;
- peak MLX memory and peak process RSS;
- cold-tier bytes: HorizonKV's logical byte counter, the OS physical counters
  (system-wide disk read bytes and this process's block reads), and a verdict
  (`ssd (file cache bypassed)`, `file cache (reads were cached)`, `mixed`).
  HorizonKV opens cold-tier files with `F_NOCACHE` on macOS; on top of that the script
  evicts the saved session files from the OS file cache before every run
  (`msync(MS_INVALIDATE)`, no sudo). The verdict shows whether that worked.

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
about 20 GB free disk (models ~5 GB, one saved 128K session at a time, a few GB).

```bash
cd ~/hamon-bench
git clone https://github.com/hamonlabs/HKV.git
cd HKV
git checkout feat/1-prefetch-bench        # or the exact commit you were given
python3 --version                         # must print 3.12, 3.13 or 3.14
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e . -c constraints-apple-silicon.txt
python -m pip install psutil
```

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

## 3. Files to bring back

```bash
cd ~/hamon-bench/out
tar czf prefetch_full.tgz --exclude 'full/sessions' --exclude 'full/work' --exclude 'full/ref' full
tar czf prefetch_smoke.tgz --exclude 'smoke/sessions' --exclude 'smoke/work' --exclude 'smoke/ref' smoke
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
- Llama-3.1's native window is 131072 tokens, so the default prompt size is
  131072 - 2048 = 129024 tokens to leave room for the chat template and the answer.
