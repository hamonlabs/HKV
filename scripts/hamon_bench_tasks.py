"""Task builders and graders for the prefetch harness suites `longgen` and `longbench`.

No MLX import here, so everything is unit-testable on any OS.

longgen   ~512-token free-running answers over a ~128K technical document. The document
          builder, the task prompts and the graders come from
          scripts/54_eval_qwen4_long_gen_io.py: the planted specifications and policies sit
          at 10%-81% depth, and each task has to pull facts from several of them.
            code_gen               three functions from specs at 12/48/81%, graded by running
                                   6 unit tests in a subprocess;
            multihop_correction    policy v1 at 18%, derived rule at 44%, superseding erratum
                                   at 76%: active vs superseded values + multi-hop arithmetic;
            cross_section_runbook  JSON summary of everything (canary, specs, policy).
          sample_idx 0 gives exactly script 54's document; every other sample_idx rotates the
          filler corpus and shifts all anchor depths by the same small amount, so odd and even
          samples are different documents with the same planted facts (tau is tuned on odd
          sample_idx and reported on even).

longbench LongBench v2 (multiple choice, single-letter answers) through script 58's path:
          its official prompt template, its answer extractor and its easy/hard stratified
          selection per domain. Only items whose chat-formatted prompt fits the token budget
          (default 129024 = 131072 - 2048, the same budget as the needle suite) are used. The
          dataset file is pinned by revision and sha256.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent

LONGGEN_TASKS = ("code_gen", "multihop_correction", "cross_section_runbook")
LONGGEN_DEFAULT_TASKS = ("code_gen", "multihop_correction")
LONGBENCH_TASK = "longbench_v2"

LONGBENCH_REPO = "zai-org/LongBench-v2"  # formerly THUDM/LongBench-v2 (the old id redirects here)
LONGBENCH_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
LONGBENCH_FILE = "data.json"
LONGBENCH_SHA256 = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
LONGBENCH_BYTES = 465490535

_MODS: dict[str, Any] = {}


def _load_script(name: str, filename: str) -> Any:
    if name not in _MODS:
        spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / filename)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # dataclasses resolve annotations through sys.modules
        spec.loader.exec_module(mod)
        _MODS[name] = mod
    return _MODS[name]


def bench54() -> Any:
    return _load_script("hkv_bench54", "54_eval_qwen4_long_gen_io.py")


def bench58() -> Any:
    return _load_script("hkv_bench58", "58_bench_ruler_longbench_v2.py")


# --------------------------------------------------------------------------------------
# longgen
# --------------------------------------------------------------------------------------

# Anchors each task depends on (tags from script 54's ANCHOR_SPECS); their token ranges are
# the "gold" positions for the gold-in-working-set diagnostic.
_TASK_ANCHORS = {
    "code_gen": ("spec1_parse_ledger_entry_12pct", "spec2_sliding_checksum_48pct", "spec3_reconcile_manifest_81pct"),
    "multihop_correction": ("policy_v1_18pct", "policy_dependent_rule_44pct", "policy_v2_erratum_76pct"),
    "cross_section_runbook": ("early_canary_10pct", "spec1_parse_ledger_entry_12pct", "policy_v1_18pct",
                              "policy_dependent_rule_44pct", "spec2_sliding_checksum_48pct",
                              "policy_v2_erratum_76pct", "spec3_reconcile_manifest_81pct"),
}

# The unit tests of script 54's code grader (`_TASK1_HARNESS`), in its order.
CODE_TESTS = ("t1_parse_happy", "t2_parse_errors", "t3_checksum_values_and_mod", "t4_checksum_edges",
              "t5_reconcile_integration", "t6_reconcile_empty_and_void_only")

_TASK_GOLD = {
    "code_gen": ["parse_ledger_entry", "compute_sliding_checksum", "reconcile_manifest", "6 unit tests pass"],
    "multihop_correction": ["MAX_RETRY_BUDGET=19", "PRIMARY_REGION=ap-northeast-1", "TOKEN_TTL_SEC=900",
                            "backoff_cap=76", "superseded: 7, eu-west-2"],
    "cross_section_runbook": ["checksum_modulus=997", "canary_token=ORBIT-4419", "MAX_RETRY_BUDGET=19",
                              "PRIMARY_REGION=ap-northeast-1", "TOKEN_TTL_SEC=900", "backoff_cap=76"],
}


def task_prompt(task: str) -> str:
    b = bench54()
    return {"code_gen": b.TASK1_PROMPT, "multihop_correction": b.TASK2_PROMPT,
            "cross_section_runbook": b.TASK3_PROMPT}[task]


def depth_shift(sample_idx: int) -> float:
    """Same shift for every anchor of a sample: 0 for sample 0, else within +-0.06 (keeps 10%..81% inside)."""
    if int(sample_idx) == 0:
        return 0.0
    return ((int(sample_idx) * 37) % 13 - 6) / 100.0


def build_longgen_document(tokenizer: Any, context_tokens: int, sample_idx: int = 0) -> dict[str, Any]:
    """Script 54's `build_32k_document` placement, with a per-sample corpus rotation and depth shift.

    sample_idx 0 returns the same token ids as script 54's builder.
    """
    b = bench54()
    chat_pre, chat_suf = b._chat_prefix_suffix(tokenizer)
    intro_text = (
        chat_pre
        + "# Technical Repository & Operations Archive\n"
        + "Read the repository source files, module specifications, and operations policies below carefully.\n\n"
    )
    doc_ids: list[int] = list(tokenizer.encode(intro_text, add_special_tokens=False))
    shift = depth_shift(sample_idx)
    anchors = [(depth + shift, depth, tag, tokenizer.encode(txt, add_special_tokens=False))
               for depth, tag, txt in b.ANCHOR_SPECS]

    corpus = b._collect_haystack_corpus()
    rot = (int(sample_idx) * 7) % len(corpus)
    corpus = corpus[rot:] + corpus[:rot]
    filler: list[int] = []
    i = 0
    while len(filler) < context_tokens + 4096:
        name, txt = corpus[i % len(corpus)]
        filler.extend(tokenizer.encode(f"\n# --- FILE: {name} (part {i // len(corpus) + 1}) ---\n" + txt + "\n",
                                       add_special_tokens=False))
        i += 1

    f_ptr = 0
    placements: dict[str, dict[str, Any]] = {}
    for depth, base_depth, tag, a_toks in anchors:
        target = max(len(doc_ids), int(round(context_tokens * depth)))
        need = target - len(doc_ids)
        if need > 0:
            doc_ids.extend(filler[f_ptr: f_ptr + need])
            f_ptr += need
        start = len(doc_ids)
        doc_ids.extend(a_toks)
        placements[tag] = {"target_depth": round(depth, 4), "script54_depth": base_depth, "actual_start_token": start,
                           "actual_end_token": len(doc_ids), "actual_depth": round(start / max(1, context_tokens), 4),
                           "token_len": len(a_toks)}
    if len(doc_ids) < context_tokens:
        doc_ids.extend(filler[f_ptr: f_ptr + context_tokens - len(doc_ids)])
    elif len(doc_ids) > context_tokens:
        last = max(v["actual_end_token"] for v in placements.values())
        if context_tokens < last:
            raise ValueError(f"context_tokens={context_tokens} is too small to fit all anchors (need >= {last}).")
        doc_ids = doc_ids[:context_tokens]
    return {"doc_ids": doc_ids, "context_tokens": len(doc_ids), "chat_suffix": chat_suf, "placements": placements,
            "depth_shift": shift, "corpus_rotation": rot}


def build_longgen_item(tokenizer: Any, task: str, sample_idx: int, target_tokens: int, max_new_tokens: int) -> dict[str, Any]:
    """One long-generation prompt of exactly `target_tokens` tokens: document + task + chat suffix."""
    if task not in LONGGEN_TASKS:
        raise ValueError(f"unknown longgen task {task!r}")
    b = bench54()
    _, chat_suf = b._chat_prefix_suffix(tokenizer)
    tail = tokenizer.encode(f"\n\n{task_prompt(task)}{chat_suf}", add_special_tokens=False)
    doc = build_longgen_document(tokenizer, int(target_tokens) - len(tail), sample_idx)
    ids = list(doc["doc_ids"]) + list(tail)
    watch: list[int] = []
    for tag in _TASK_ANCHORS[task]:
        pl = doc["placements"][tag]
        watch.extend(range(pl["actual_start_token"], pl["actual_end_token"]))
    return {
        "suite": "longgen",
        "task": task,
        "sample_idx": int(sample_idx),
        "target_tokens": int(target_tokens),
        "prompt_ids": ids,
        "watch_positions": sorted(set(watch)),
        "depths": [round(doc["placements"][t]["target_depth"], 4) for t in _TASK_ANCHORS[task]],
        "placements": doc["placements"],
        "depth_shift": doc["depth_shift"],
        "corpus_rotation": doc["corpus_rotation"],
        "gold": list(_TASK_GOLD[task]),
        "max_new_tokens": int(max_new_tokens),
    }


def grade_longgen(task: str, text: str, tokens: Optional[Sequence[int]] = None) -> dict[str, Any]:
    """Script 54's grader for `task`. Returns score (0..1), named pass/fail checks and details."""
    b = bench54()
    if task == "code_gen":
        g = b.grade_task1_code_gen(text)
        tests = g.get("tests") or {}
        # Same six names on every item; no code / a compile error counts every test as failed.
        checks = {name: bool((tests.get(name) or {}).get("passed")) for name in CODE_TESTS}
        detail = {"compile_error": g.get("compile_error"), "passed": g["code_tests_passed"],
                  "total": g["code_tests_total"]}
    elif task == "multihop_correction":
        g = b.grade_task2_multihop_correction(text)
        checks = {k: bool(v) for k, v in g["checks"].items()}
        detail = {"active_bindings": g["active_bindings"], "stale_flags": g["stale_flags"]}
    elif task == "cross_section_runbook":
        g = b.grade_task3_runbook_json(text)
        checks = {k: bool(v) for k, v in g["checks"].items()}
        detail = {"parse_error": g.get("parse_error")}
    else:
        raise ValueError(f"unknown longgen task {task!r}")
    out = {"score": float(g["score_frac"]), "checks": checks, "detail": detail}
    if tokens is not None:
        toks = [int(t) for t in tokens]
        out["health"] = {"rep_4gram_ratio": b.ngram_repetition_ratio(toks, 4),
                         "rep_8gram_ratio": b.ngram_repetition_ratio(toks, 8)}
    return out


# --------------------------------------------------------------------------------------
# longbench
# --------------------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def longbench_candidates(raw: Sequence[dict[str, Any]], count: Callable[[str], int], *, min_tokens: int,
                         max_tokens: int) -> dict[str, list[tuple[int, dict[str, Any]]]]:
    """Script 58's filter: char pre-filter (2-6 chars/token), then the exact token count of the
    prompt must lie in [min_tokens, max_tokens]. Grouped by domain."""
    fmt = bench58().format_longbench_v2_prompt
    by_domain: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for item in raw:
        n_chars = len(item.get("context", ""))
        if n_chars < min_tokens * 2 or n_chars > max_tokens * 6:
            continue
        ntok = int(count(fmt(item)))
        if min_tokens <= ntok <= max_tokens:
            by_domain.setdefault(str(item.get("domain", "Unknown")), []).append((ntok, item))
    return by_domain


def select_longbench(raw: Sequence[dict[str, Any]], count: Callable[[str], int], *, n_items: int, min_tokens: int,
                     max_tokens: int) -> list[dict[str, Any]]:
    """`n_items` items, script 58's stratification: per domain (sorted), easy and hard interleaved in
    ascending length; then round-robin across domains so any prefix covers every domain.
    sample_idx = position in that order (odd/even split mixes domains and difficulty)."""
    if n_items <= 0:
        return []
    by_domain = longbench_candidates(raw, count, min_tokens=min_tokens, max_tokens=max_tokens)
    per_domain: list[list[tuple[int, dict[str, Any]]]] = []
    for dom in sorted(by_domain):
        key = lambda x: (x[0], str(x[1].get("_id", "")))  # noqa: E731
        easy = sorted([x for x in by_domain[dom] if str(x[1].get("difficulty", "")).lower() == "easy"], key=key)
        hard = sorted([x for x in by_domain[dom] if str(x[1].get("difficulty", "")).lower() != "easy"], key=key)
        cand: list[tuple[int, dict[str, Any]]] = []
        for i in range(max(len(easy), len(hard))):
            if i < len(easy):
                cand.append(easy[i])
            if i < len(hard):
                cand.append(hard[i])
        per_domain.append(cand[: max(1, math.ceil(n_items / max(1, len(by_domain))))])
    picked: list[tuple[int, dict[str, Any]]] = []
    for rank in range(max((len(c) for c in per_domain), default=0)):
        for cand in per_domain:
            if rank < len(cand):
                picked.append(cand[rank])
    out = []
    for idx, (ntok, item) in enumerate(picked[:n_items]):
        out.append({
            "_id": str(item["_id"]),
            "domain": str(item.get("domain", "Unknown")),
            "sub_domain": item.get("sub_domain", ""),
            "difficulty": item.get("difficulty", ""),
            "length_bucket": item.get("length", ""),
            "prompt_tokens": int(ntok),
            "sample_idx": idx,
        })
    return out


def longbench_item(raw_item: dict[str, Any], sel: dict[str, Any], *, target_tokens: int, max_new_tokens: int) -> dict[str, Any]:
    gold = str(raw_item["answer"]).strip().upper()
    return {
        "suite": "longbench",
        "task": LONGBENCH_TASK,
        "sample_idx": int(sel["sample_idx"]),
        "target_tokens": int(target_tokens),
        "prompt": bench58().format_longbench_v2_prompt(raw_item),
        "gold": [gold],
        "max_new_tokens": int(max_new_tokens),
        "longbench_id": sel["_id"],
        "domain": sel["domain"],
        "sub_domain": sel.get("sub_domain", ""),
        "difficulty": sel["difficulty"],
        "length_bucket": sel.get("length_bucket", ""),
        "selected_prompt_tokens": sel["prompt_tokens"],
        "depths": [],
    }


def grade_longbench(text: str, gold: Sequence[str]) -> dict[str, Any]:
    pred = bench58().extract_longbench_v2_answer(text or "")
    correct = pred is not None and pred == str(gold[0]).strip().upper()
    return {"score": 1.0 if correct else 0.0, "checks": {"correct": bool(correct), "answered": pred is not None},
            "detail": {"extracted": pred, "gold": str(gold[0])}}


def load_json_file(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
