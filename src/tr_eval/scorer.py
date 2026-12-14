"""Independent scorer: lm-eval --log_samples -> item records -> chance-normalized domain macro
+ paired, stratified bootstrap 95% CI -> summary.json / predictions.parquet (spec §7-§10)."""
from __future__ import annotations

import datetime as _dt
import glob
import hashlib
import json
import os
import re
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from . import __version__
from .constants import (BOOTSTRAP_B, BOOTSTRAP_SEED, DATASETS, DOMAINS, MAX_CUT_RATE, MAX_LOOP_RATE, MCQ_TASKS,
                        OLYMPIAD_GROUP, OLYMPIAD_GROUPS, PARSE_RATE_THRESHOLD, PRIMARY_METRIC, SYSTEM_PROMPT_SHA256, TASK_KEYS)
from .items import ItemScore, score_generation, score_loglik

_SAMPLES_RE = re.compile(r"samples_(?P<task>.+?)_(?P<ts>\d{4}-\d{2}-\d{2}T[\d\-.:]+)\.jsonl$")


def parse_task_name(lm_task: str) -> Tuple[str, str, Optional[str]]:
    """'tr_eval_olympiad_tr_fizik_instruct' -> ('olympiad_tr', 'instruct', 'fizik')."""
    name, track = lm_task, "base"
    if name.endswith("_instruct"):
        track, name = "instruct", name[: -len("_instruct")]
    if not name.startswith("tr_eval_"):
        raise ValueError(f"not a tr-eval task: {lm_task}")
    name = name[len("tr_eval_"):]
    if name.startswith("olympiad_tr_"):
        return "olympiad_tr", track, name[len("olympiad_tr_"):]
    if name not in TASK_KEYS:
        raise ValueError(f"unknown tr-eval task: {lm_task}")
    return name, track, None


def _sample_files(samples_dir: str, track: Optional[str] = None) -> Dict[str, str]:
    """Latest lm-eval samples_*.jsonl per task under samples_dir, optionally for one track.
    Raises ValueError if they come from several runs (folders) or tracks."""
    latest: Dict[str, Tuple[str, str]] = {}
    runs = set()
    for path in glob.glob(os.path.join(samples_dir, "**", "samples_*.jsonl"), recursive=True):
        m = _SAMPLES_RE.search(os.path.basename(path))
        if not m or not m.group("task").startswith("tr_eval_"):
            continue
        task, ts = m.group("task"), m.group("ts")
        task_track = "instruct" if task.endswith("_instruct") else "base"
        if track and task_track != track:
            continue
        runs.add((os.path.dirname(path), task_track))
        if task not in latest or ts > latest[task][0]:
            latest[task] = (ts, path)
    if len(runs) > 1:
        raise ValueError("samples from several runs/tracks: "
                         + ", ".join(f"{folder} [{tr}]" for folder, tr in sorted(runs))
                         + "; pass --track or point --samples-dir at a single run")
    return {task: path for task, (_, path) in sorted(latest.items())}


def load_meta(samples_dir: str, track: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """meta.json of the run the samples belong to: checks sample dir, its parent, and ancestors up to samples_dir."""
    root = os.path.abspath(samples_dir)
    for path in _sample_files(samples_dir, track).values():
        cur = os.path.dirname(os.path.abspath(path))
        candidates = [cur, os.path.dirname(cur)]
        p = cur
        while True:
            if p not in candidates:
                candidates.append(p)
            if p == root or p == os.path.dirname(p):
                break
            p = os.path.dirname(p)
        for d in candidates:
            meta_path = os.path.join(d, "meta.json")
            if os.path.exists(meta_path):
                with open(meta_path, encoding="utf-8") as fh:
                    return json.load(fh)
    return None


def load_samples(samples_dir: str, track: Optional[str] = None) -> Dict[str, List[dict]]:
    """Rows of the latest samples file per task (see _sample_files)."""
    out: Dict[str, List[dict]] = {}
    for task, path in _sample_files(samples_dir, track).items():
        with open(path, encoding="utf-8") as fh:
            out[task] = [json.loads(l) for l in fh if l.strip()]
    return out


def _prompt_of(sample: dict) -> str:
    args = sample.get("arguments")
    try:
        if isinstance(args, dict):
            first = args[sorted(args)[0]]
            return str(first.get("arg_0", ""))
        if isinstance(args, list) and args:
            a0 = args[0]
            return str(a0[0] if isinstance(a0, (list, tuple)) else a0)
    except Exception:
        pass
    return ""


def _choice_strings(sample: dict) -> Optional[List[str]]:
    args = sample.get("arguments")
    try:
        if isinstance(args, dict):
            keys = sorted(args, key=lambda s: int(s.split("_")[-1]))
            return [str(args[k].get("arg_1", "")).strip() for k in keys]
        if isinstance(args, list):
            return [str(a[1]).strip() for a in args]
    except Exception:
        return None
    return None


def _gen_text(sample: dict) -> str:
    fr = sample.get("filtered_resps", sample.get("resps"))
    while isinstance(fr, list) and fr:
        fr = fr[0]
    return "" if fr is None or isinstance(fr, list) else str(fr)


def _logliks(sample: dict) -> List[float]:
    fr = sample.get("filtered_resps") or sample.get("resps") or []
    out = []
    for r in fr:
        while isinstance(r, list) and r and isinstance(r[0], list):
            r = r[0]
        out.append(float(r[0] if isinstance(r, (list, tuple)) else r))
    return out


def _max_gen_toks(sample: dict) -> Optional[int]:
    """Token limit this answer was generated with, as logged by lm-eval."""
    args = sample.get("arguments")
    try:
        first = args[sorted(args)[0]] if isinstance(args, dict) else args[0]
        kwargs = first["arg_1"] if isinstance(first, dict) else first[1]
        return int(kwargs["max_gen_toks"])
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def max_model_len(meta: Optional[Dict[str, Any]]) -> Optional[int]:
    """Context size the run passed to lm-eval (--extra-model-args comes last and wins)."""
    found = re.findall(r"\b(?:max_model_len|max_length)=(\d+)", " ".join((meta or {}).get("command") or []))
    return int(found[-1]) if found else None


def _looped(text: str) -> bool:
    """True if the end of the text keeps repeating itself: it compresses to under a fifth of its size (short or
    counting loops), or its last 120 characters occur at least three times in the text (long blocks)."""
    tail = text[-1500:].encode("utf-8")
    return len(tail) > 300 and (len(zlib.compress(tail)) < 0.2 * len(tail) or text.count(text[-120:]) >= 3)


def score_samples(samples: Dict[str, List[dict]], *, exec_code: bool = False, timeout: float = 10.0,
                  workers: Optional[int] = None,
                  count_tokens: Optional[Callable[[str], int]] = None,
                  context_len: Optional[int] = None) -> List[Dict[str, Any]]:
    """count_tokens (model tokenizer) marks answers that were cut off at the token limit, and which of them looped;
    with context_len (the run's max_model_len) also the prompts that lost their beginning."""
    jobs = []
    for lm_task, rows in samples.items():
        try:
            task, track, split = parse_task_name(lm_task)
        except ValueError:
            continue
        for s in rows:
            jobs.append((lm_task, task, track, split, s))

    def _one(job) -> Dict[str, Any]:
        lm_task, task, track, split, s = job
        doc = s.get("doc", {})
        if task in MCQ_TASKS and track == "base":
            lls = _logliks(s)
            it: ItemScore = score_loglik(task, doc, lls, _choice_strings(s))
            raw = json.dumps(lls)
            # vLLM needs room for one more token than the longest choice.
            room = 1 + max((count_tokens(c) for c in _choice_strings(s) or []), default=0) if count_tokens else None
        else:
            raw = _gen_text(s)
            limit = room = _max_gen_toks(s)
            measured = bool(count_tokens and limit)
            # Tokenizing the text again can give slightly fewer tokens than were generated.
            cut = measured and count_tokens(raw) >= limit - max(2, limit // 100)
            it = score_generation(task, doc, raw, exec_code=exec_code, timeout=timeout, cut=cut)
            if measured:
                it.extra.update(truncated=cut, looped=cut and _looped(raw))
        prompt = _prompt_of(s)
        if count_tokens and context_len and room:
            # lm-eval cuts the prompt from the left if it does not fit. There are never more tokens than bytes, so
            # most prompts need no tokenizer call.
            it.extra["context_truncated"] = (len(prompt.encode("utf-8")) + room > context_len
                                             and count_tokens(prompt) + room > context_len)
        gold = it.gold
        return {
            "task": task, "lm_eval_task": lm_task, "track": track, "split": split,
            "subgroup": OLYMPIAD_GROUP.get(split) if task == "olympiad_tr" else None,
            "doc_id": int(s.get("doc_id", -1)), "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest() if prompt else None,
            "raw_output": raw,
            "extracted": None if it.extracted is None else str(it.extracted),
            "gold": None if gold is None else (json.dumps(gold, ensure_ascii=False) if isinstance(gold, list) else str(gold)),
            "score": it.score, "correct": it.correct, "parse_ok": bool(it.parse_ok),
            "chance": it.chance, "n_choices": it.n_choices,
            "extra": json.dumps(it.extra, ensure_ascii=False, default=str),
        }

    if exec_code:
        with ThreadPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 2))) as ex:
            recs = list(ex.map(_one, jobs))
    else:
        recs = [_one(j) for j in jobs]
    recs.sort(key=lambda r: (r["task"], r["split"] or "", r["doc_id"]))
    return recs


def _norm(scores: np.ndarray, chance: np.ndarray) -> np.ndarray:
    """(acc - c) / (1 - c) with c = mean(1/k_i); negatives are NOT clipped (spec §8)."""
    acc = scores.mean(axis=-1)
    c = chance.mean(axis=-1)
    return np.where(c > 0, (acc - c) / np.where(c < 1, 1 - c, 1.0), acc)


def task_value(task: str, scores: np.ndarray, chance: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Chance-normalized task score; Olympiad = equal-weight macro over its 3 sub-groups."""
    if task == "olympiad_tr":
        vals = [_norm(scores[..., groups == g], chance[..., groups == g])
                for g in OLYMPIAD_GROUPS if (groups == g).any()]
        return np.mean(np.stack(vals, axis=0), axis=0)
    return _norm(scores, chance)


def combine(task_vals: Dict[str, Any]) -> Tuple[Dict[str, Any], Any, bool]:
    """Domain scores (0-100) and TR-Eval score = 100 * mean(domain_norm) when all 6 domains exist."""
    domains: Dict[str, Any] = {}
    for d, members in DOMAINS.items():
        if all(task_vals.get(t) is not None for t in members):
            domains[d] = 100.0 * sum(task_vals[t] for t in members) / len(members)
        else:
            domains[d] = None
    all_present = all(v is not None for v in domains.values())
    overall = (sum(domains.values()) / len(DOMAINS)) if all_present else None
    return domains, overall, all_present


def _arrays(recs: List[Dict[str, Any]]):
    recs = sorted(recs, key=lambda r: (r["subgroup"] or "", r["split"] or "", r["doc_id"]))
    s = np.array([r["score"] for r in recs], dtype=float)
    c = np.array([r["chance"] or 0.0 for r in recs], dtype=float)
    g = np.array([r["subgroup"] or "" for r in recs], dtype=object)
    return s, c, g


def bootstrap_indices(task: str, groups: np.ndarray, B: int, seed: int) -> np.ndarray:
    """Stratified (per sub-group) resampling; RNG seeded per task -> identical draws across models."""
    rng = np.random.default_rng([seed, zlib.crc32(task.encode())])
    idx = np.empty((B, len(groups)), dtype=np.int64)
    for g in sorted(set(groups.tolist())):
        pos = np.flatnonzero(groups == g)
        idx[:, pos] = pos[rng.integers(0, len(pos), size=(B, len(pos)))]
    return idx


def _ci(x: np.ndarray) -> List[float]:
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def _expected_keys(task: str) -> set:
    if task == "olympiad_tr":
        fp = DATASETS[task]["fewshot_per_split"]
        return {(sp, i) for sp, n in DATASETS[task]["n_mcq_per_split"].items() for i in range(n - fp)}
    return {(None, i) for i in range(DATASETS[task]["n_scored"])}


def aggregate(records: List[Dict[str, Any]], *, B: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED,
              parse_threshold: float = PARSE_RATE_THRESHOLD, model_id: Optional[str] = None,
              track: Optional[str] = None, run_id: Optional[str] = None,
              meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_task.setdefault(r["task"], []).append(r)
    tracks = sorted({r["track"] for r in records})
    if len(tracks) > 1:
        raise ValueError(f"cannot aggregate several tracks into one score: {tracks}")
    tasks_out: Dict[str, Any] = {}
    point: Dict[str, Any] = {}
    boot: Dict[str, Any] = {}
    failures: List[str] = []
    limit_failures: List[str] = []
    for task in TASK_KEYS:
        recs = by_task.get(task)
        if not recs:
            point[task] = boot[task] = None
            continue
        keys = [(r["split"], r["doc_id"]) for r in recs]
        if len(keys) != len(set(keys)):
            raise ValueError(f"duplicate (split, doc_id) rows in {task}")
        s, c, g = _arrays(recs)
        parse_rate = float(np.mean([r["parse_ok"] for r in recs]))
        # Unreadable cut-off answers count as wrong, but say nothing about the format: gate on the rest. A loop is
        # the model's fault; if most answers were cut off without looping, the token limit is what was measured, and
        # if nearly all of them loop, the setup is probably broken.
        extra = [json.loads(r["extra"] or "{}") for r in recs]
        measured = any("truncated" in x for x in extra)
        looped = sum(x.get("looped") is True for x in extra)
        cut = [x for r, x in zip(recs, extra) if x.get("truncated") is True and not r["parse_ok"]]
        cut_rate = sum(x.get("looped") is not True for x in cut) / len(recs)
        loop_cut_rate = len(cut) / len(recs) - cut_rate
        finished = len(recs) - len(cut)
        format_rate = sum(bool(r["parse_ok"]) for r in recs) / finished if finished else 0.0
        gate = "ok"
        if cut_rate > MAX_CUT_RATE:
            gate = "token-limit"
            limit_failures.append(task)
        elif loop_cut_rate > MAX_LOOP_RATE:
            gate = "loop-limit"
            limit_failures.append(task)
        elif format_rate < parse_threshold:
            gate = "format-failure"
            failures.append(task)
        entry: Dict[str, Any] = {"n": len(recs), "metric": PRIMARY_METRIC[task], "parse_rate": parse_rate,
                                 "format_rate": format_rate, "truncated_unparsed": len(cut) if measured else None,
                                 "cut_rate": cut_rate if measured else None,
                                 "loop_rate": looped / len(recs) if measured else None,
                                 "context_truncated": sum(x["context_truncated"] for x in extra)
                                 if all("context_truncated" in x for x in extra) else None, "parse_gate": gate}
        if np.isnan(s).any():
            entry.update({"score": None, "score_norm": None, "ci95": None, "chance": None,
                          "note": "not scored (code execution disabled: pass --allow-code-exec)"})
            point[task] = boot[task] = None
            tasks_out[task] = entry
            continue
        val = float(task_value(task, s, c, g))
        bidx = bootstrap_indices(task, g, B, seed)
        bvals = task_value(task, s[bidx], c[bidx], g)
        point[task], boot[task] = val, bvals
        entry.update({"score": float(s.mean()), "chance": float(c.mean()), "score_norm": val, "ci95": _ci(bvals)})
        if task == "olympiad_tr":
            entry["subgroups"] = {grp: {"n": int((g == grp).sum()), "acc": float(s[g == grp].mean()),
                                        "score_norm": float(_norm(s[g == grp], c[g == grp]))}
                                  for grp in OLYMPIAD_GROUPS if (g == grp).any()}
        extras: Dict[str, List[float]] = {}
        for r in recs:
            for k, v in json.loads(r["extra"] or "{}").items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    extras.setdefault(k, []).append(float(v))
        entry["secondary"] = {k: float(np.mean(v)) for k, v in extras.items()}
        tasks_out[task] = entry

    domains, overall, complete = combine(point)
    # Smoke (--limit), partial, split-mismatched or crashed runs must never look like a publishable score.
    incomplete = {}
    for task in TASK_KEYS:
        exp = _expected_keys(task)
        got = {(r["split"], r["doc_id"]) for r in by_task.get(task, [])}
        if got != exp:
            incomplete[task] = {"n": len(got & exp), "expected": len(exp)}
    run_failed = bool((meta or {}).get("return_code"))
    complete = complete and not incomplete and not run_failed
    bdom, boverall, _ = combine(boot)
    official_threshold = (parse_threshold == PARSE_RATE_THRESHOLD)
    valid = not failures and not limit_failures and official_threshold
    eff_track = track or (tracks[0] if tracks else None)
    summary = {
        "tr_eval_version": __version__,
        "model_id": model_id, "track": eff_track,
        "run_id": run_id or _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "tr_eval_score": overall if (valid and complete) else None,
        "tr_eval_score_raw": overall,
        "ci95": _ci(boverall) if (valid and complete and boverall is not None) else None,
        "complete": complete, "valid": valid,
        "incomplete_tasks": incomplete, "run_failed": run_failed,
        "format_failures": failures, "limit_failures": limit_failures,
        "flagged_domains": [d for d, ts in DOMAINS.items() if any(t in failures + limit_failures for t in ts)],
        "n_items": len(records),
        # Prompts that lost their beginning because prompt + answer limit is over the context (#3); None = not measured.
        "context_truncated": None if any(e["context_truncated"] is None for e in tasks_out.values())
        else sum(e["context_truncated"] for e in tasks_out.values()),
        "domains": {d: {"score": domains[d], "tasks": DOMAINS[d],
                        "ci95": _ci(bdom[d]) if bdom[d] is not None else None} for d in DOMAINS},
        "tasks": tasks_out,
        "bootstrap": {"B": B, "seed": seed, "ci": "percentile 2.5-97.5",
                      "method": "item bootstrap (per-task seeded RNG for paired comparisons, stratified by Olympiad sub-group)"},
        "parse_threshold": parse_threshold,
        "system_prompt_sha256": SYSTEM_PROMPT_SHA256 if eff_track == "instruct" else None,
        "scales": {"tasks": "0-1 (score raw, score_norm chance-adjusted)", "domains_and_overall": "0-100"},
    }
    if meta:
        summary["meta"] = meta
    return summary


def export(records: List[Dict[str, Any]], summary: Dict[str, Any], out_dir: str) -> Tuple[str, str]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([
        ("run_id", pa.string()), ("model_id", pa.string()), ("task", pa.string()),
        ("lm_eval_task", pa.string()), ("track", pa.string()), ("split", pa.string()),
        ("subgroup", pa.string()), ("doc_id", pa.int64()), ("prompt", pa.string()),
        ("prompt_sha256", pa.string()), ("raw_output", pa.string()), ("extracted", pa.string()),
        ("gold", pa.string()), ("score", pa.float64()), ("correct", pa.bool_()),
        ("parse_ok", pa.bool_()), ("chance", pa.float64()), ("n_choices", pa.int64()),
        ("extra", pa.string()),
    ])
    os.makedirs(out_dir, exist_ok=True)
    sp = os.path.join(out_dir, "summary.json")
    with open(sp, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    rows = [{"run_id": summary["run_id"], "model_id": summary.get("model_id"), **r} for r in records]
    pp = os.path.join(out_dir, "predictions.parquet")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), pp)
    return sp, pp


def format_table(summary: Dict[str, Any]) -> str:
    lines = [f"{'task':<18}{'n':>6}{'score':>9}{'norm':>9}{'parse':>8}{'cut':>6}{'loop':>7}  gate", "-" * 73]
    for t, e in summary["tasks"].items():
        sc = "-" if e.get("score") is None else f"{e['score']:.3f}"
        nm = "-" if e.get("score_norm") is None else f"{e['score_norm']:.3f}"
        cut, loop = ("-", "-") if e["loop_rate"] is None else (e["truncated_unparsed"], f"{e['loop_rate']:.1%}")
        lines.append(f"{t:<18}{e['n']:>6}{sc:>9}{nm:>9}{e['parse_rate']:>8.2f}{cut:>6}{loop:>7}  {e['parse_gate']}")
    lines.append("-" * 73)
    for d, e in summary["domains"].items():
        lines.append(f"  {d:<14}{'-' if e['score'] is None else format(e['score'], '.1f'):>8}")
    r2 = lambda x: None if x is None else round(x, 2)
    ci = summary.get("ci95")
    lines.append(f"TR-Eval: {r2(summary['tr_eval_score'])} (raw {r2(summary['tr_eval_score_raw'])}, "
                 f"CI95 {None if ci is None else [r2(x) for x in ci]}, complete={summary['complete']}, "
                 f"valid={summary['valid']})")
    if summary["context_truncated"]:
        lines.append(f"prompts that lost their beginning (over the context length): {summary['context_truncated']}")
    if summary["run_failed"]:
        lines.append("!! lm-eval exited with an error: score withheld")
    if summary["incomplete_tasks"]:
        lines.append("!! INCOMPLETE, score withheld: "
                     + ", ".join(f"{t} {e['n']}/{e['expected']}" for t, e in summary["incomplete_tasks"].items()))
    if summary["format_failures"]:
        lines.append("!! FORMAT-FAILURE (readable < %.0f%% of finished answers): %s"
                     % (100 * summary["parse_threshold"], ", ".join(summary["format_failures"])))
    if summary["limit_failures"]:
        lines.append("!! TOKEN-LIMIT / LOOP-LIMIT (cut off before an answer: over %.0f%% without looping, or over %.0f%% in a loop): %s"
                     % (100 * MAX_CUT_RATE, 100 * MAX_LOOP_RATE, ", ".join(summary["limit_failures"])))
    return "\n".join(lines)
