#!/usr/bin/env bash
# One command for the whole HKV prefetch benchmark on an Apple Silicon Mac:
# Phase 1 baseline (pinned commit) and the stage 1 drift-refresh arms (commit you pass),
# unattended, non-interactive and safe to rerun.
#
#   bash scripts/hamon_mac_run_all.sh --stage1-sha <40-hex commit> [--baseline-sha <commit>] [--dry-run]
#
# Everything lives under ~/hamon-bench (HKV_BENCH_ROOT overrides it, for tests):
#   HKV/                     clone of https://github.com/hamonlabs/HKV.git (cloned if missing, else fetched)
#   wt/baseline-<sha12>/     detached worktree at the baseline commit
#   wt/stage1-<sha12>/       detached worktree at the stage 1 commit
#   venvs/<label>-<sha12>/   one venv per worktree
#   models/                  models + LongBench v2 data, shared (downloaded only if missing)
#   out/baseline-<sha12>/    smoke, overhead, needle, longgen, longbench
#   out/stage1-<sha12>/      smoke, smoke-tau1e9, tau, needle, longgen, longbench
#   logs/<step>.log          output of each step
#   state/                   done-markers: a finished step is skipped on the next run
#   run_all.log              log of every run of this script
#   hkv-results-<date>.tar.gz  the one file to send back
#
# It refuses to run if any of its paths resolves inside ~/Workspace/Projects/HKV (the
# founder's own checkout; compared case-insensitively, as on macOS).
#
# Exit codes: 0 every step passed; 1 stopped early (setup or baseline smoke failed);
# 2 finished, but some steps failed or were skipped (see the summary at the end).
# Rerun the same command after any stop: finished steps are skipped and unfinished suites resume.
#
# Written for the macOS system bash (3.2): no associative arrays, no ${x,,}.

set -o pipefail

BASELINE_SHA_DEFAULT="fa8e2cffe46b5f1b9adfd9db2b577882ddafc43f"
REPO_URL="${HKV_REPO_URL:-https://github.com/hamonlabs/HKV.git}"
FORBIDDEN="$HOME/Workspace/Projects/HKV"
SCRIPT_PATH="$0"

usage() {
    cat <<'EOF'
Usage: bash scripts/hamon_mac_run_all.sh --stage1-sha <commit> [--baseline-sha <commit>] [--dry-run]

  --stage1-sha <sha>    stage 1 commit (required, full 40-hex sha)
  --baseline-sha <sha>  Phase 1 baseline commit (default fa8e2cffe46b5f1b9adfd9db2b577882ddafc43f)
  --dry-run             exercise the whole flow without MLX (Linux/CI): the bench steps run the
                        scripts' own --dry-run, venv/model steps are stubs
Environment: HKV_BENCH_ROOT (default ~/hamon-bench), HKV_REPO_URL (default the GitHub repo).
EOF
}

STAGE1_SHA=""
BASELINE_SHA="$BASELINE_SHA_DEFAULT"
DRY=0
ORIG_ARGS=("$@")
while [ $# -gt 0 ]; do
    case "$1" in
        --stage1-sha) STAGE1_SHA="${2:-}"; shift 2 || { usage; exit 64; } ;;
        --stage1-sha=*) STAGE1_SHA="${1#*=}"; shift ;;
        --baseline-sha) BASELINE_SHA="${2:-}"; shift 2 || { usage; exit 64; } ;;
        --baseline-sha=*) BASELINE_SHA="${1#*=}"; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 64 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

is_sha() { [[ "$1" =~ ^[0-9a-f]{40}$ ]]; }
[ -n "$STAGE1_SHA" ] || { usage >&2; die "--stage1-sha is required"; }
is_sha "$STAGE1_SHA" || die "--stage1-sha must be a full 40-character commit sha (got '$STAGE1_SHA')"
is_sha "$BASELINE_SHA" || die "--baseline-sha must be a full 40-character commit sha (got '$BASELINE_SHA')"

# ---------------------------------------------------------------------------------------
# Paths and the founder-checkout guard
# ---------------------------------------------------------------------------------------

# Absolute path with symlinks resolved for the part that exists (the rest is appended as is).
resolve_path() {
    local p="$1" rest="" base
    case "$p" in /*) ;; *) p="$PWD/$p" ;; esac
    while [ ! -d "$p" ]; do
        base=$(basename "$p")
        rest="/$base$rest"
        p=$(dirname "$p")
    done
    p=$(cd -P "$p" 2>/dev/null && pwd -P) || p="/"
    [ "$p" = "/" ] && p=""
    printf '%s%s\n' "$p" "$rest"
}

lower() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]'; }

# True if $1 is the founder's checkout or inside it (literal or resolved, case-insensitive).
inside_forbidden() {
    local p_lit p_res f_lit f_res cand f
    case "$1" in /*) p_lit="$1" ;; *) p_lit="$PWD/$1" ;; esac
    p_lit=$(lower "${p_lit%/}")
    p_res=$(lower "$(resolve_path "$1")")
    f_lit=$(lower "${FORBIDDEN%/}")
    f_res=$(lower "$(resolve_path "$FORBIDDEN")")
    for cand in "$p_lit" "$p_res"; do
        for f in "$f_lit" "$f_res"; do
            if [ "$cand" = "$f" ] || [[ "$cand" == "$f"/* ]]; then
                return 0
            fi
        done
    done
    return 1
}

guard_paths() {
    local p
    for p in "$@"; do
        case "/$p/" in
            */../*|*/./*) die "refusing to run: path '$p' contains '.' or '..'; give a plain absolute path" ;;
        esac
        if inside_forbidden "$p"; then
            die "refusing to run: '$p' is inside $FORBIDDEN (the founder's own checkout). Use ~/hamon-bench."
        fi
    done
}

ROOT_IN="${HKV_BENCH_ROOT:-$HOME/hamon-bench}"
case "$ROOT_IN" in /*) ;; *) ROOT_IN="$PWD/$ROOT_IN" ;; esac
ROOT="${ROOT_IN%/}"
B12="${BASELINE_SHA:0:12}"
S12="${STAGE1_SHA:0:12}"
REPO="$ROOT/HKV"
WT_B="$ROOT/wt/baseline-$B12"
WT_S="$ROOT/wt/stage1-$S12"
VENV_B="$ROOT/venvs/baseline-$B12"
VENV_S="$ROOT/venvs/stage1-$S12"
MODELS="$ROOT/models"
OUT_B="$ROOT/out/baseline-$B12"
OUT_S="$ROOT/out/stage1-$S12"
LOGS="$ROOT/logs"
STATE="$ROOT/state"
LOG="$ROOT/run_all.log"
SMOKE_MODEL="$MODELS/qwen2.5-0.5b-instruct-4bit"
FULL_MODEL="$MODELS/llama-3.1-8b-instruct-4bit"
LB_DATA="$MODELS/longbench-v2/data.json"
SCRIPT_DIR=$(cd "$(dirname "$SCRIPT_PATH")" 2>/dev/null && pwd -P || echo "$PWD")
ALL_PATHS=("$ROOT" "$REPO" "$WT_B" "$WT_S" "$VENV_B" "$VENV_S" "$MODELS" "$OUT_B" "$OUT_S" "$LOGS" "$STATE"
           "$LOG" "$SCRIPT_DIR" "$PWD")

guard_paths "${ALL_PATHS[@]}"

# Keep the Mac awake for the whole run (display, idle, disk and system sleep).
if [ -z "${HKV_CAFFEINATED:-}" ] && command -v caffeinate >/dev/null 2>&1; then
    export HKV_CAFFEINATED=1
    exec caffeinate -dims /bin/bash "$SCRIPT_PATH" ${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}
fi

mkdir -p "$ROOT" "$LOGS" "$STATE" || die "cannot create $ROOT"
guard_paths "${ALL_PATHS[@]}"   # again, now that symlinks along the way exist

# ---------------------------------------------------------------------------------------
# Logging, timing, markers
# ---------------------------------------------------------------------------------------

say() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG"; }
now() { date +%s; }
hm() {
    local s="$1"
    if [ "$s" -ge 3600 ]; then printf '%dh%02dm' $((s / 3600)) $(((s % 3600) / 60)); else printf '%dm%02ds' $((s / 60)) $((s % 60)); fi
}
clock_at() { date -r "$1" '+%a %H:%M' 2>/dev/null || date -d "@$1" '+%a %H:%M'; }

marker() { printf '%s/%s.done\n' "$STATE" "$1"; }
is_done() { [ -f "$(marker "$1")" ]; }
mark_done() { printf 'finished %s after %ss %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$2" "${3:-}" > "$(marker "$1")"; }

SUMMARY=()
FLAGS=()
FAILED=0
add_summary() { SUMMARY+=("$(printf '%-5s %-26s %8s  %s' "$1" "$2" "$3" "${4:-}")"); }

# Step ids, ETAs in minutes (typical / pessimistic = the suite's time budget).
STEPS=(setup venv-baseline venv-stage1 models baseline-smoke baseline-overhead baseline-needle baseline-longgen
       baseline-longbench stage1-smoke stage1-overhead-control stage1-tau stage1-needle stage1-longgen
       stage1-longbench tarball)
ETA_TYP=(1 5 5 15 10 10 115 75 45 10 10 1 100 75 40 1)
ETA_MAX=(3 10 10 40 15 15 175 90 60 15 15 3 175 90 60 2)

print_plan() {
    local i total_t=0 total_m=0 state t m
    say "Plan (minutes: typical / pessimistic; finished steps are skipped):"
    for i in "${!STEPS[@]}"; do
        t=${ETA_TYP[$i]}; m=${ETA_MAX[$i]}; state=""
        if [ "${STEPS[$i]}" != "setup" ] && [ "${STEPS[$i]}" != "tarball" ] && is_done "${STEPS[$i]}-$(sha_of "${STEPS[$i]}")"; then
            state="(done, skipped)"; t=0; m=0
        fi
        total_t=$((total_t + t)); total_m=$((total_m + m))
        say "$(printf '  %-26s %4s / %4s min %s' "${STEPS[$i]}" "$t" "$m" "$state")"
    done
    local start; start=$(now)
    say "$(printf '  %-26s %4s / %4s min  = %s / %s; done about %s (pessimistic %s)' total "$total_t" "$total_m" \
        "$(hm $((total_t * 60)))" "$(hm $((total_m * 60)))" "$(clock_at $((start + total_t * 60)))" \
        "$(clock_at $((start + total_m * 60)))")"
    say "  A suite that fails or hits its time budget is rerun once automatically, which can add up to its budget again."
}

# Markers are keyed by the commit the step ran on, so a new --stage1-sha reruns stage 1.
sha_of() {
    case "$1" in
        venv-baseline|models|baseline-*) echo "$B12" ;;
        *) echo "$S12" ;;
    esac
}

# ---------------------------------------------------------------------------------------
# Running one command (real or dry-run)
# ---------------------------------------------------------------------------------------

# HKV_DRY_FAIL="step:code[:attempts],..." makes a dry-run step exit with `code` on its first
# `attempts` attempts (default: every attempt). Code 134 also logs a stock_full_kv start first,
# like a Metal out-of-memory abort inside the full-KV arm. Tests only.
dry_injected() {
    local step="$1" attempt="$2" spec s c n
    IFS=',' read -r -a spec <<< "${HKV_DRY_FAIL:-}"
    for s in ${spec[@]+"${spec[@]}"}; do
        IFS=':' read -r s c n <<< "$s"
        if [ "$s" = "$step" ] && { [ -z "$n" ] || [ "$attempt" -le "$n" ]; }; then
            echo "$c"
            return 0
        fi
    done
    return 1
}

# run_cmd <step> <attempt> <cwd> <out dir or -> <dry command...> -- <real command...>
# In a real run the real command runs; in --dry-run the dry command does (both are logged).
run_cmd() {
    local step="$1" attempt="$2" cwd="$3" out="$4"; shift 4
    local dry_cmd=() real_cmd=() seen=0 a code rc
    for a in "$@"; do
        if [ $seen -eq 0 ] && [ "$a" = "--" ]; then seen=1; continue; fi
        if [ $seen -eq 0 ]; then dry_cmd+=("$a"); else real_cmd+=("$a"); fi
    done
    say "  [$step] attempt $attempt: (cd $cwd && ${real_cmd[*]})"
    printf '=== %s attempt %s: (cd %s && %s)\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$attempt" "$cwd" "${real_cmd[*]}" \
        >> "$LOGS/$step.log"
    if [ $DRY -eq 1 ]; then
        if code=$(dry_injected "$step" "$attempt"); then
            say "  [$step] dry-run: injected exit code $code"
            if [ "$code" = "134" ] && [ "$out" != "-" ]; then
                mkdir -p "$out"
                printf '[%s] [dry] stock_full_kv (plain MLX cache) ...\n' "$(date '+%Y-%m-%d %H:%M:%S')" >> "$out/bench.log"
            fi
            return "$code"
        fi
        [ ${#dry_cmd[@]} -gt 0 ] || return 0
        if [ "${HKV_DRY_STUB:-0}" = 1 ]; then   # tests: fake output instead of the scripts' --dry-run
            say "  [$step] dry-run stub"
            if [ "$out" != "-" ]; then
                mkdir -p "$out/results/ri001" "$out/sessions/s0" "$out/work" "$out/ref"
                echo '{"status": "ok"}' > "$out/results/ri001/s0.json"
                echo x > "$out/sessions/s0/blob"; echo x > "$out/work/tmp"; echo x > "$out/ref/s0.npz"
                echo "[stub] done" >> "$out/bench.log"
                case "$step" in
                    *-overhead) mkdir -p "$out/main-9e08461"; echo x > "$out/main-9e08461/README" ;;
                esac
            fi
            return 0
        fi
        say "  [$step] dry-run: ${dry_cmd[*]}"
        (cd "$cwd" && "${dry_cmd[@]}") 2>&1 | tee -a "$LOG" >> "$LOGS/$step.log"
        rc=${PIPESTATUS[0]}
    else
        (cd "$cwd" && "${real_cmd[@]}") 2>&1 | tee -a "$LOGS/$step.log" | tee -a "$LOG"
        rc=${PIPESTATUS[0]}
    fi
    say "  [$step] exit code $rc"
    return "$rc"
}

# True if the full-KV arm is what failed: the process died right after starting it (last
# bench.log line; MLX usually aborts on out-of-memory), or the only error results are stock ones.
stock_failed() {
    local out="$1" f errs other
    f="$out/bench.log"
    if [ -f "$f" ] && tail -n 1 "$f" | grep -q 'stock_full_kv (plain MLX cache) \.\.\.'; then
        return 0
    fi
    errs=$(grep -l '"status": *"error"' "$out"/results/*/*.json 2>/dev/null)
    [ -n "$errs" ] || return 1
    other=$(printf '%s\n' "$errs" | grep -v '/stock_full_kv/')
    [ -z "$other" ]
}

# ---------------------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------------------

STOP_ALL=0
STOP_STAGE1=0

# A one-shot step (setup-like): run_simple <step> <critical: all|stage1|no> <cwd> <out> <dry...> -- <real...>
run_simple() {
    local step="$1" critical="$2" cwd="$3" out="$4"; shift 4
    local id t0 dt rc
    id="$step-$(sha_of "$step")"
    if is_done "$id"; then
        say "SKIP $step (done earlier: $(cat "$(marker "$id")"))"
        add_summary SKIP "$step" "-" "done in an earlier run"
        return 0
    fi
    say "START $step (ETA ${ETA_TYP[$(step_index "$step")]}-${ETA_MAX[$(step_index "$step")]} min)"
    t0=$(now)
    run_cmd "$step" 1 "$cwd" "$out" "$@"
    rc=$?
    dt=$(( $(now) - t0 ))
    if [ $rc -eq 0 ]; then
        mark_done "$id" "$dt"
        say "PASS $step ($(hm "$dt"))"
        add_summary PASS "$step" "$(hm "$dt")"
        return 0
    fi
    FAILED=1
    add_summary FAIL "$step" "$(hm "$dt")" "exit code $rc, see $LOGS/$step.log"
    say "FAIL $step (exit code $rc after $(hm "$dt")). Last lines of $LOGS/$step.log:"
    tail -n 25 "$LOGS/$step.log" 2>/dev/null | sed 's/^/    | /' | tee -a "$LOG"
    case "$critical" in
        all) STOP_ALL=1 ;;
        stage1) STOP_STAGE1=1 ;;
    esac
    return "$rc"
}

# A benchmark suite: rerun once on any failure (2 = failed runs, 3 = time budget, else a crash);
# if both attempts died inside stock_full_kv and the suite has that arm, a third attempt with --no-stock.
run_suite() {
    local step="$1" out="$2" cwd="$3"; shift 3
    local id t0 dt rc attempt crash_stock=0 nostock=0
    id="$step-$(sha_of "$step")"
    if is_done "$id"; then
        say "SKIP $step (done earlier: $(cat "$(marker "$id")"))"
        add_summary SKIP "$step" "-" "done in an earlier run"
        return 0
    fi
    say "START $step (ETA ${ETA_TYP[$(step_index "$step")]}-${ETA_MAX[$(step_index "$step")]} min; out $out)"
    t0=$(now)
    for attempt in 1 2 3; do
        if [ $attempt -eq 3 ]; then
            if [ $crash_stock -lt 2 ] || [ "$CAN_NOSTOCK" != 1 ]; then break; fi
            nostock=1
            say "  [$step] died twice in stock_full_kv (out of memory?): retrying with --no-stock"
        fi
        if [ $nostock -eq 1 ]; then
            run_cmd "$step" "$attempt" "$cwd" "$out" "$@" --no-stock
        else
            run_cmd "$step" "$attempt" "$cwd" "$out" "$@"
        fi
        rc=$?
        [ $rc -eq 0 ] && break
        if [ $rc -ne 3 ] && stock_failed "$out"; then crash_stock=$((crash_stock + 1)); fi
        [ $attempt -ge 2 ] && continue
        case $rc in
            2) say "  [$step] exit 2: some runs failed; rerunning the same command (it redoes only those)" ;;
            3) say "  [$step] exit 3: time budget reached; rerunning the same command (it resumes)" ;;
            *) say "  [$step] exit $rc: the process stopped; rerunning the same command (it resumes)" ;;
        esac
    done
    dt=$(( $(now) - t0 ))
    if [ $rc -eq 0 ]; then
        mark_done "$id" "$dt" "$([ $nostock -eq 1 ] && echo '(--no-stock)')"
        if [ $nostock -eq 1 ]; then
            FLAGS+=("$step: stock_full_kv ran out of memory twice; finished with --no-stock (no full-KV reference)")
            add_summary PASS "$step" "$(hm "$dt")" "--no-stock (stock_full_kv OOM twice)"
        else
            add_summary PASS "$step" "$(hm "$dt")"
        fi
        say "PASS $step ($(hm "$dt"))"
        return 0
    fi
    FAILED=1
    add_summary FAIL "$step" "$(hm "$dt")" "exit code $rc after retry; rerun this script to resume it"
    say "FAIL $step (exit code $rc after $(hm "$dt")); continuing with the next step. Last lines:"
    tail -n 15 "$LOGS/$step.log" 2>/dev/null | sed 's/^/    | /' | tee -a "$LOG"
    return "$rc"
}

step_index() {
    local i
    for i in "${!STEPS[@]}"; do [ "${STEPS[$i]}" = "$1" ] && { echo "$i"; return; }; done
    echo 0
}

skip_rest() {
    local s
    for s in "$@"; do add_summary SKIP "$s" "-" "not run: stopped earlier"; done
}

# --- setup: clone/fetch + worktrees (always runs; cheap and idempotent) ----------------------

setup_repo() {
    local t0; t0=$(now)
    say "START setup (repo $REPO_URL)"
    if [ -d "$REPO/.git" ]; then
        say "  git fetch in $REPO"
        git -C "$REPO" fetch --quiet origin 2>&1 | tee -a "$LOG" || say "  WARNING: git fetch failed; using the commits already here"
    elif [ -e "$REPO" ]; then
        die "$REPO exists but is not a git clone; move it away and rerun"
    else
        say "  git clone $REPO_URL $REPO"
        git clone --quiet "$REPO_URL" "$REPO" 2>&1 | tee -a "$LOG"
        [ -d "$REPO/.git" ] || die "git clone of $REPO_URL failed"
    fi
    local sha
    for sha in "$BASELINE_SHA" "$STAGE1_SHA"; do
        git -C "$REPO" cat-file -e "$sha^{commit}" 2>/dev/null \
            || die "commit $sha is not in $REPO (wrong sha, or not pushed yet?)"
    done
    make_worktree "$WT_B" "$BASELINE_SHA"
    make_worktree "$WT_S" "$STAGE1_SHA"
    add_summary PASS setup "$(hm $(( $(now) - t0 )))"
}

make_worktree() {
    local wt="$1" sha="$2" head dirty
    if [ -e "$wt" ]; then
        git -C "$wt" rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "$wt exists but is not a git worktree"
        dirty=$(git -C "$wt" status --porcelain --untracked-files=no)
        [ -z "$dirty" ] || die "worktree $wt has local changes; refusing to touch it:
$dirty"
        head=$(git -C "$wt" rev-parse HEAD)
        if [ "$head" != "$sha" ]; then
            say "  $wt is at $head; checking out $sha (detached)"
            git -C "$wt" checkout --quiet --detach "$sha" || die "checkout of $sha in $wt failed"
        fi
    else
        mkdir -p "$(dirname "$wt")"
        say "  git worktree add --detach $wt $sha"
        git -C "$REPO" worktree add --quiet --detach "$wt" "$sha" 2>&1 | tee -a "$LOG"
        [ -d "$wt" ] || die "git worktree add $wt failed"
    fi
    say "  $wt at $(git -C "$wt" rev-parse --short=12 HEAD) (clean)"
}

# --- venvs and models ----------------------------------------------------------------------------

venv_step() {
    local step="$1" wt="$2" venv="$3" py
    if [ $DRY -eq 1 ]; then
        run_simple "$step" all "$wt" - true -- \
            "PY=\$(sh scripts/hamon_pick_python.sh)" "&&" "\$PY -m venv $venv" "&&" \
            "$venv/bin/python -m pip install -e . -c constraints-apple-silicon.txt psutil==7.2.2"
        return $?
    fi
    if ! is_done "$step-$(sha_of "$step")"; then
        py=$(cd "$wt" && sh scripts/hamon_pick_python.sh 2>>"$LOG") || {
            FAILED=1; STOP_ALL=1
            add_summary FAIL "$step" "-" "no Python 3.12-3.14 (see $LOG for the install command)"
            say "FAIL $step: no Python 3.12-3.14 found:"; tail -n 4 "$LOG" | sed 's/^/    | /'
            return 1
        }
        say "  Python for $step: $py"
    fi
    # shellcheck disable=SC2016  # $1/$2 expand in the inner bash, not here
    run_simple "$step" all "$wt" - true -- /bin/bash -c '
        set -e
        "$1" -m venv "$2"
        "$2/bin/python" -m pip install --upgrade pip
        "$2/bin/python" -m pip install -e . -c constraints-apple-silicon.txt
        "$2/bin/python" -m pip install psutil==7.2.2
        "$2/bin/python" -c "import mlx.core, mlx_lm, horizonkv, psutil; print(\"venv ok\")"
    ' _ "${py:-python3}" "$venv"
}

models_step() {
    local missing=0
    [ -d "$SMOKE_MODEL" ] || missing=1
    [ -d "$FULL_MODEL" ] || missing=1
    [ -f "$LB_DATA" ] || missing=1
    if [ $missing -eq 0 ] && [ $DRY -eq 0 ]; then
        is_done "models-$B12" || mark_done "models-$B12" 0 "(already present)"
    fi
    run_simple models all "$WT_B" - true -- \
        "$PY_B" scripts/hamon_prefetch_bench.py --fetch-models all --models-dir "$MODELS"
}

# ---------------------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------------------

T_START=$(now)
say "=== hamon_mac_run_all start: baseline $BASELINE_SHA, stage 1 $STAGE1_SHA, root $ROOT$([ $DRY -eq 1 ] && echo ', DRY RUN') ==="
if [ -n "${HKV_CAFFEINATED:-}" ]; then
    say "Running under caffeinate -dims."
else
    say "caffeinate not available: the machine may sleep (fine for --dry-run on Linux)."
fi
print_plan

setup_repo

if [ $DRY -eq 1 ]; then
    PY_B="${HKV_DRY_PYTHON:-python3}"
    PY_S="${HKV_DRY_PYTHON:-python3}"
else
    PY_B="$VENV_B/bin/python"
    PY_S="$VENV_S/bin/python"
fi
BENCH=scripts/hamon_prefetch_bench.py

finish() {
    local s line total size tarball list
    total=$(( $(now) - T_START ))
    if [ "${1:-}" != "notar" ]; then
        tarball="$ROOT/hkv-results-$(date +%F).tar.gz"
        list="$STATE/tar-list.txt"
        (
            cd "$ROOT" || exit 1
            paths=()
            for s in "out/baseline-$B12" "out/stage1-$S12" logs run_all.log; do [ -e "$s" ] && paths+=("$s"); done
            find "${paths[@]}" \( -type d \( -name sessions -o -name work -o -name ref -o -path '*/overhead/main-*' \) \) -prune \
                -o -type f -print > "$list"
        )
        if tar czf "$tarball.tmp" -C "$ROOT" -T "$list" 2>>"$LOG" && mv "$tarball.tmp" "$tarball"; then
            size=$(du -h "$tarball" | cut -f1)
            add_summary PASS tarball "-" "$tarball ($size)"
        else
            add_summary FAIL tarball "-" "tar failed (see $LOG)"
            FAILED=1
        fi
    fi
    say "=== Summary (this run took $(hm "$total")) ==="
    for line in ${SUMMARY[@]+"${SUMMARY[@]}"}; do say "  $line"; done
    for line in ${FLAGS[@]+"${FLAGS[@]}"}; do say "  NOTE: $line"; done
    if [ -n "${tarball:-}" ] && [ -f "$tarball" ]; then
        say "Results: $tarball ($size). Send this one file back."
    fi
}

venv_step venv-baseline "$WT_B" "$VENV_B" || true
[ $STOP_ALL -eq 0 ] && { venv_step venv-stage1 "$WT_S" "$VENV_S" || true; }
[ $STOP_ALL -eq 0 ] && { models_step || true; }
if [ $STOP_ALL -eq 1 ]; then
    say "STOPPED: setup failed (see above). Fix it and rerun the same command."
    finish notar
    exit 1
fi

# --- Phase 1 baseline -------------------------------------------------------------------------
run_simple baseline-smoke all "$WT_B" "$OUT_B/smoke" "$PY_B" $BENCH --dry-run --out "$OUT_B/smoke/dry-$$" -- \
    "$PY_B" $BENCH --smoke --model "$SMOKE_MODEL" --longbench-data "$LB_DATA" --out "$OUT_B/smoke"
if [ $STOP_ALL -eq 1 ]; then
    say "STOPPED: the baseline smoke test failed, so nothing else would work either."
    say "Why: see the lines above and $LOGS/baseline-smoke.log (and $OUT_B/smoke/*/bench.log)."
    say "Fix the cause, then rerun the same command; finished steps are skipped."
    skip_rest baseline-overhead baseline-needle baseline-longgen baseline-longbench stage1-smoke \
        stage1-overhead-control stage1-tau stage1-needle stage1-longgen stage1-longbench
    finish
    exit 1
fi

run_simple baseline-overhead no "$WT_B" "$OUT_B/overhead" "$PY_B" scripts/hamon_hook_overhead.py --dry-run --out "$OUT_B/overhead" -- \
    "$PY_B" scripts/hamon_hook_overhead.py --model "$SMOKE_MODEL" --out "$OUT_B/overhead"
if [ -f "$OUT_B/overhead/overhead.json" ]; then
    v=$(grep -o '"verdict": *"[^"]*"' "$OUT_B/overhead/overhead.json" | head -n 1)
    [ -n "$v" ] && say "  hook overhead $v"
fi

CAN_NOSTOCK=1
run_suite baseline-needle "$OUT_B/needle" "$WT_B" "$PY_B" $BENCH --dry-run --out "$OUT_B/needle/dry-$(now)" -- \
    "$PY_B" $BENCH --model "$FULL_MODEL" --out "$OUT_B/needle"
run_suite baseline-longgen "$OUT_B/longgen" "$WT_B" "$PY_B" $BENCH --dry-run --out "$OUT_B/longgen/dry-$(now)" -- \
    "$PY_B" $BENCH --suite longgen --model "$FULL_MODEL" --out "$OUT_B/longgen"
run_suite baseline-longbench "$OUT_B/longbench" "$WT_B" "$PY_B" $BENCH --dry-run --out "$OUT_B/longbench/dry-$(now)" -- \
    "$PY_B" $BENCH --suite longbench --model "$FULL_MODEL" --longbench-data "$LB_DATA" --out "$OUT_B/longbench"

# --- Stage 1: drift-adaptive refresh, arms A (fixed RI 1/8/16/32), B (drift cap 32), C (cap 128) ---
# No stock_full_kv here: the baseline already has the full-KV reference on the same items.
run_simple stage1-smoke stage1 "$WT_S" "$OUT_S/smoke" "$PY_S" $BENCH --dry-run --out "$OUT_S/smoke/dry-$$" -- \
    "$PY_S" $BENCH --smoke --drift-caps 8 --model "$SMOKE_MODEL" --longbench-data "$LB_DATA" --out "$OUT_S/smoke"
if [ $STOP_STAGE1 -eq 0 ]; then
    # Overhead control: tau 1e9 never fires, so drift_c8 refreshes like RI=8; tok/s must match RI=8.
    run_simple stage1-overhead-control stage1 "$WT_S" "$OUT_S/smoke-tau1e9" \
        "$PY_S" $BENCH --dry-run --out "$OUT_S/smoke-tau1e9/dry-$$" -- \
        "$PY_S" $BENCH --smoke --ri 1 8 --drift-caps 8 --tau 1e9 --model "$SMOKE_MODEL" \
        --longbench-data "$LB_DATA" --out "$OUT_S/smoke-tau1e9"
fi

if [ $STOP_STAGE1 -eq 1 ]; then
    say "STOPPED stage 1: its smoke test failed (see above and $LOGS/). The baseline results are complete."
    skip_rest stage1-tau stage1-needle stage1-longgen stage1-longbench
    FAILED=1
else
    # Tau per layer from the baseline needle RI=1 traces (tuned on odd samples). If that fails,
    # the default tau is used. The choice is stored, so a rerun keeps the same tau.
    TAU_FILE="$OUT_S/tau/tau.json"
    TRACES="$OUT_B/needle"
    SPLIT=()
    if [ $DRY -eq 1 ]; then
        TRACES=""
        for d in "$OUT_B"/needle/dry-*/needle; do [ -d "$d" ] && TRACES="$d"; done
        SPLIT=(--split all)
    fi
    mkdir -p "$OUT_S/tau"
    if ! is_done "stage1-tau-$S12"; then
        say "START stage1-tau (traces ${TRACES:-none})"
        t0=$(now)
        if run_cmd stage1-tau 1 "$WT_S" - "$PY_S" scripts/hamon_tau_replay.py --traces "${TRACES:-$OUT_B/needle}" \
                --out "$TAU_FILE" ${SPLIT[@]+"${SPLIT[@]}"} -- \
                "$PY_S" scripts/hamon_tau_replay.py --traces "$OUT_B/needle" --out "$TAU_FILE" \
            && [ -f "$TAU_FILE" ]; then
            mark_done "stage1-tau-$S12" $(( $(now) - t0 )) "tau=file"
            add_summary PASS stage1-tau "$(hm $(( $(now) - t0 )))" "per-layer tau from the baseline traces"
        else
            mark_done "stage1-tau-$S12" $(( $(now) - t0 )) "tau=default"
            add_summary WARN stage1-tau "$(hm $(( $(now) - t0 )))" "no tau from traces; drift arms use the default tau 0.2"
            FLAGS+=("stage1-tau: replay failed (see $LOGS/stage1-tau.log); drift arms ran with the placeholder tau 0.2")
        fi
    else
        say "SKIP stage1-tau (done earlier: $(cat "$(marker "stage1-tau-$S12")"))"
        add_summary SKIP stage1-tau "-" "$(grep -o 'tau=[a-z]*' "$(marker "stage1-tau-$S12")")"
    fi
    TAU_ARGS=()
    if grep -q 'tau=file' "$(marker "stage1-tau-$S12")" && [ -f "$TAU_FILE" ]; then
        TAU_ARGS=(--tau-file "$TAU_FILE")
    fi
    ARMS=(--ri 1 8 16 32 --drift-caps 32 128 --no-stock ${TAU_ARGS[@]+"${TAU_ARGS[@]}"})
    CAN_NOSTOCK=0
    run_suite stage1-needle "$OUT_S/needle" "$WT_S" "$PY_S" $BENCH --dry-run --out "$OUT_S/needle/dry-$(now)" -- \
        "$PY_S" $BENCH "${ARMS[@]}" --model "$FULL_MODEL" --out "$OUT_S/needle"
    run_suite stage1-longgen "$OUT_S/longgen" "$WT_S" "$PY_S" $BENCH --dry-run --out "$OUT_S/longgen/dry-$(now)" -- \
        "$PY_S" $BENCH --suite longgen "${ARMS[@]}" --model "$FULL_MODEL" --out "$OUT_S/longgen"
    run_suite stage1-longbench "$OUT_S/longbench" "$WT_S" "$PY_S" $BENCH --dry-run --out "$OUT_S/longbench/dry-$(now)" -- \
        "$PY_S" $BENCH --suite longbench "${ARMS[@]}" --model "$FULL_MODEL" --longbench-data "$LB_DATA" \
        --out "$OUT_S/longbench"
fi

finish
if [ $FAILED -eq 1 ]; then
    say "Finished with failures (see the summary). Rerun the same command to retry them; finished steps are skipped."
    exit 2
fi
say "All steps passed."
exit 0
