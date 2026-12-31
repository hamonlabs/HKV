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

Pipelined generation: a generator that queues step t+1 before it reads step t's token (as
`mlx_lm`'s `generate_step` does) partly loses that CPU/GPU overlap under the drift policy,
because the lagged `.item()` at step t+1 waits for step t's drift. The benchmark evaluates
every step before the next one, so its numbers are not affected.

A deep copy of a `HorizonGQACache` (prompt-cache reuse) gives the copy a fresh policy with the
same settings (`policy.clone()`); the copy never shares drift state with the original.

## Benchmark arms

- **A**: fixed `refresh_interval` 1, 8, 16, 32 (the Phase 1 sweep, same folders `results/riNNN/`).
  On this branch it must match the Phase 1 numbers within noise.
- **B**: drift, cap 32 (`results/drift_c032/`): RI=32 speed with better recall?
- **C**: drift, cap 128 (`results/drift_c128/`): faster than RI=32 at RI=1 recall?

All arms run in one sweep on the same saved prefill per sample, in every Phase 1 suite
(`--suite needle|longgen|longbench`), with the same items, settings and fields as Phase 1
(needle: 3 tasks x 4 samples at ~129K tokens; longgen: 4 prompts, 512-token graded answers;
longbench: the same 8 LongBench v2 items; `wht4`, value residual, hot window 512). Drift arms
get KL/top-1 vs RI=1, the longgen/longbench grades and `summary_by_check.csv` rows like every
other arm. The stage 1 run leaves out `stock_full_kv` (`--no-stock`): the Phase 1 run already
has the full-KV reference on the same items, and the comparison is drift vs fixed RI.

Extra fields per result: `arm`, `policy`, `cap`, `tau` (`0.2` for a global value or
`per-layer:<hash>`), `tau_config`, `drift.per_step` (per decode step, per layer: the drift the
policy read on that step; `null` = not measured because the previous step refreshed),
`refresh.refreshes_per_layer`, `refresh.refresh_causes` and `refresh.refresh_event_log`
(`[step, layer, cause]` per refresh; causes `drift`, `cap`, `interval`, `hot_window`,
`new_chunk`, `empty`). `summary_by_ri.csv` has one row per arm, with the suite's score
(`recall_mean`, `score_mean` or `accuracy`) and its `_even` (report these: tau is tuned on odd
samples) and `_odd` splits.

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

**Low tau and the time budget.** The runtime estimate and the suites' time budgets assume a
drift arm runs about as fast as fixed RI = its cap. A low tau makes the drift arms refresh
almost every step, i.e. close to RI=1 speed, and a suite can then pass its budget. The replay
prints a `WARNING: low tau ...` line (and writes it to `warnings` in the tau file) when a
chosen tau refreshes a layer every 4 steps or more often on the tuning samples. If a suite does
stop at its budget (exit code 3), run the same command again: it resumes.

## Mac commands (stage 1 run, unattended)

The one-line command at the top of [prefetch-bench.md](prefetch-bench.md)
(`scripts/hamon_mac_run_all.sh --stage1-sha <commit>`) runs the baseline and stage 1 in one go.
The stage 1 part runs these commands in the stage 1 worktree (`OUT` = its output folder,
`M` = `~/hamon-bench/models`, `BASE` = the baseline needle output with its RI=1 traces):

```bash
# 0a. Smoke test with a drift arm, all three suites (about 10 min)
python scripts/hamon_prefetch_bench.py --smoke --drift-caps 8 \
  --model $M/qwen2.5-0.5b-instruct-4bit --longbench-data $M/longbench-v2/data.json --out $OUT/smoke

# 0b. Overhead control (about 10 min): tau 1e9 never fires, so drift_c8 refreshes exactly like
#     RI=8; its tokens/s next to RI=8 shows the policy's own cost (one async_eval per layer per step)
python scripts/hamon_prefetch_bench.py --smoke --ri 1 8 --drift-caps 8 --tau 1e9 \
  --model $M/qwen2.5-0.5b-instruct-4bit --longbench-data $M/longbench-v2/data.json --out $OUT/smoke-tau1e9

# 1. Tau per layer from the baseline needle traces (CPU, about a minute)
python scripts/hamon_tau_replay.py --traces $BASE --out $OUT/tau/tau.json

# 2. Arms A + B + C on every suite (each resumes on a rerun after exit code 2 or 3)
ARMS="--ri 1 8 16 32 --drift-caps 32 128 --no-stock --tau-file $OUT/tau/tau.json"
python scripts/hamon_prefetch_bench.py $ARMS --model $M/llama-3.1-8b-instruct-4bit --out $OUT/needle
python scripts/hamon_prefetch_bench.py --suite longgen $ARMS --model $M/llama-3.1-8b-instruct-4bit --out $OUT/longgen
python scripts/hamon_prefetch_bench.py --suite longbench $ARMS --model $M/llama-3.1-8b-instruct-4bit \
  --longbench-data $M/longbench-v2/data.json --out $OUT/longbench
```

Start estimates (pessimistic model): needle about 95 min, longgen about 73 min, longbench about
36 min, all within the Phase 1 budgets (175 / 90 / 60 min). If step 1 fails (no baseline
traces), the run-all script drops `--tau-file` and the drift arms use the placeholder
`--tau 0.2` (the result files and the summary say so); it keeps that choice on reruns, so one
output folder never mixes two taus.

Smoke pass criteria: exit code 0; each suite's `summary_by_ri.csv` has rows `1`, `8`,
`drift_c8`, `stock_full_kv`; `results/drift_c008/*.json` have a non-empty `drift.per_step`.
Overhead control: in `smoke-tau1e9`, `drift_c8` has the same refresh count as RI=8 and no
`drift` causes; compare its `decode_tps` with RI=8.

## What only the Mac can show

- Off-mode speed: arm A tokens/s must equal Phase 1 (the default policy is one extra Python
  method call per layer per step).
- Drift-arm overhead: one small `async_eval` per layer per step. If decode tokens/s in arm C
  between refreshes is clearly below RI=32 on non-refresh steps, that overhead is the cause.
- Real drift values and whether the calibrated tau fires at a sensible rate (see
  `refresh_causes`).
