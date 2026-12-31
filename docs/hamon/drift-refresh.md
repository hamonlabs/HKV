# Drift-adaptive refresh (Phase 2, stage 1)

Adds a refresh policy to HorizonKV's MLX GQA decode path
(`palimpsest/mlx_x0/refresh_policy.py`) and two benchmark arms to
`scripts/hamon_prefetch_bench.py`. Setup, smoke test and file conventions are the same as in
[prefetch-bench.md](prefetch-bench.md).

## What changed in the engine

`X0LayerState.forward_chunk` (flash-decode branch) used to rebuild the cold-tier working set
when it was missing or `age >= refresh_interval`. It now asks its layer's policy:

- `FixedPolicy` (default): exactly that old rule. Nothing changes unless a caller installs
  another policy.
- `DriftPolicy`: also refreshes when the query has moved away from the query the working set
  was built for. Per KV group: mean pre-RoPE query over the group's heads; drift = 1 - cosine
  to the value at the last refresh; layer drift = max over groups. Trigger:
  `working set missing OR drift(t-1) > tau[layer] OR age >= cap`, with
  `refresh_interval` as the cap. Drift is computed on step t as a lazy MLX scalar, scheduled
  with `mx.async_eval`, and read on step t+1, so there is no extra blocking GPU->CPU sync; a
  jump is acted on one step late.

The generic (non-flash) decode path queries the cold tier on every step and is unchanged. If
`decode_paths` in `summary.csv` says `generic`, the drift policy has no effect.

## Benchmark arms

- **A**: fixed `refresh_interval` 1, 8, 16, 32 (the Phase 1 sweep, same folders `results/riNNN/`).
  On this branch it must match the Phase 1 numbers within noise.
- **B**: drift, cap 32 (`results/drift_c032/`): RI=32 speed with better recall?
- **C**: drift, cap 128 (`results/drift_c128/`): faster than RI=32 at RI=1 recall?

All arms run in one sweep on the same saved prefill per sample, with the same prompts and the
Phase 1 defaults (3 tasks x 4 samples, ~129K tokens, `wht4`, value residual, hot window 512).
Drift arms get KL/top-1 vs RI=1 like every other arm.

Extra fields per result: `arm`, `policy`, `cap`, `tau` (`0.2` for a global value or
`per-layer:<hash>`), `tau_config`, `drift.per_step` (per decode step, per layer: the drift the
policy read on that step; `null` = not measured because the previous step refreshed),
`refresh.refreshes_per_layer`, `refresh.refresh_causes` and `refresh.refresh_event_log`
(`[step, layer, cause]` per refresh; causes `drift`, `cap`, `interval`, `hot_window`,
`new_chunk`, `empty`). `summary_by_ri.csv` has one row per arm, with `recall_mean_even`
(report these: tau is tuned on odd samples) and `recall_mean_odd`.

## Tau

`--tau 0.2` (the default) is an uncalibrated placeholder. Calibrate tau per layer from the
Phase 1 RI=1 traces with the replay script. It replays the drift rule offline on the logged
pre-RoPE queries and RI=1 block ids, counts a step as stale when the kept block set overlaps
the block set RI=1 picked by less than 80%, and per layer takes the largest tau with at most
5% stale steps. It tunes on odd `sample_idx` only; even samples are shown as held out.

```bash
python scripts/hamon_tau_replay.py --traces ~/hamon-bench/out/full --out ~/hamon-bench/out/phase3/tau.json
```

Options: `--cap` (default 128), `--min-overlap 0.8`, `--max-stale 0.05`, `--global` (one tau
for all layers), `--target-interval 8` (pick the tau that refreshes about as often as RI=8,
e.g. to set a new default from smoke traces with `--split all`).

## Mac commands (stage 1 run, unattended)

Use the existing setup from prefetch-bench.md (`~/hamon-bench/HKV`, venv, models). The
Phase 1 output must be in `~/hamon-bench/out/full`.

```bash
cd ~/hamon-bench/HKV && git fetch && git checkout <commit you were given> && source .venv/bin/activate
python -m pip install -e . -c constraints-apple-silicon.txt

# 0. Smoke check of the drift arm (a few minutes)
python scripts/hamon_prefetch_bench.py --smoke --drift-caps 8 \
  --model ~/hamon-bench/models/qwen2.5-0.5b-instruct-4bit --out ~/hamon-bench/out/smoke-drift
echo "exit code: $?"

# 1. Tau per layer from the Phase 1 traces (CPU, about a minute)
python scripts/hamon_tau_replay.py --traces ~/hamon-bench/out/full --out ~/hamon-bench/out/phase3/tau.json
echo "exit code: $?"

# 2. Arms A + B + C (rerun the same command after exit code 2 or 3: it resumes)
caffeinate -dims python scripts/hamon_prefetch_bench.py \
  --model ~/hamon-bench/models/llama-3.1-8b-instruct-4bit \
  --out ~/hamon-bench/out/phase3 \
  --drift-caps 32 128 --tau-file ~/hamon-bench/out/phase3/tau.json
echo "exit code: $?"
```

The start estimate is about 125 min (Phase 1 sweep alone: about 115 min), within the default
175 min budget.

If step 1 fails (no Phase 1 traces), drop `--tau-file ...` from step 2: the run then uses the
placeholder `--tau 0.2`, and the result files say so (`tau` = `0.2`).

Smoke pass criteria: exit code 0; `summary_by_ri.csv` has rows `1`, `8`, `drift_c8`,
`stock_full_kv`; `results/drift_c008/*.json` have a non-empty `drift.per_step`.

Files to bring back: as in prefetch-bench.md, plus `tau.json`:

```bash
cd ~/hamon-bench/out
tar czf phase3.tgz --exclude 'phase3/sessions' --exclude 'phase3/work' --exclude 'phase3/ref' phase3
```

## What only the Mac can show

- Off-mode speed: arm A tokens/s must equal Phase 1 (the default policy is one extra Python
  method call per layer per step).
- Drift-arm overhead: one small `async_eval` per layer per step. If decode tokens/s in arm C
  between refreshes is clearly below RI=32 on non-refresh steps, that overhead is the cause.
- Real drift values and whether the calibrated tau fires at a sensible rate (see
  `refresh_causes`).
