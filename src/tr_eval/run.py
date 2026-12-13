"""tr-eval-run: deterministic lm-eval wrapper for the Base / Instruct tracks (spec §4, §6)."""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

from . import __version__
from .constants import DATASETS, GROUP_BASE, GROUP_INSTRUCT, SYSTEM_PROMPT, SYSTEM_PROMPT_SHA256

SEED = "0,1234,1234,1234"
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_REV_RE = re.compile(r"^[A-Za-z0-9._/-]+$")


def validate_args(a: argparse.Namespace) -> None:
    if any(ch in a.model_id for ch in ",=\r\n\t") or ".." in Path(a.model_id).parts:
        raise ValueError(f"invalid --model-id: {a.model_id!r}")
    if not ((_HF_REPO_RE.fullmatch(a.model_id) and ".." not in a.model_id) or os.path.isdir(a.model_id)):
        raise ValueError(f"invalid --model-id (expected org/model or existing directory): {a.model_id!r}")
    if a.revision and (not _REV_RE.fullmatch(a.revision) or ".." in a.revision):
        raise ValueError(f"invalid --revision: {a.revision!r}")
    if a.extra_model_args and "trust_remote_code" in a.extra_model_args.lower():
        raise ValueError("trust_remote_code is disabled for security")
    if a.extra_model_args and "enable_thinking" in a.extra_model_args:
        raise ValueError("use --think, so that meta.json records the thinking mode")


def find_tasks_dir(explicit: Optional[str] = None) -> str:
    cands = [explicit, os.environ.get("TR_EVAL_TASKS_DIR"), os.path.join(os.getcwd(), "tasks"),
             str(Path(__file__).resolve().parents[2] / "tasks")]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "utils.py")):
            return os.path.abspath(c)
    raise SystemExit("tasks/ directory not found; pass --tasks-dir or set TR_EVAL_TASKS_DIR")


def lm_eval_cmd() -> List[str]:
    exe = shutil.which("lm-eval") or shutil.which("lm_eval")
    return [exe] if exe else [sys.executable, "-m", "lm_eval"]


def build_command(a: argparse.Namespace, tasks_dir: str) -> List[str]:
    validate_args(a)
    margs = [f"pretrained={a.model_id}", f"dtype={a.dtype}"]
    if a.revision:
        margs.append(f"revision={a.revision}")
    if a.backend == "vllm":
        margs += [f"gpu_memory_utilization={a.gpu_memory_utilization}", f"max_model_len={a.max_model_len}", "seed=1234"]
    else:
        margs.append(f"max_length={a.max_model_len}")
    if a.track == "instruct" and a.think == "off":
        margs.append("enable_thinking=False")
    elif a.track == "instruct" and a.think == "on":
        # lm-eval requires think_end_token here. Empty keeps the raw output: the scorer strips the thinking itself.
        margs += ["enable_thinking=True", "think_end_token="]
    tasks = a.tasks or (GROUP_BASE if a.track == "base" else GROUP_INSTRUCT)
    cmd = lm_eval_cmd() + ([] if a.legacy_cli else ["run"])
    cmd += ["--model", a.backend, "--model_args", ",".join(margs)]
    if a.extra_model_args:
        # A separate value: lm-eval parses the first one as JSON if it contains "{", as in attention_config={...}.
        cmd.append(a.extra_model_args)
    cmd += ["--tasks", tasks, "--include_path", tasks_dir, "--seed", SEED, "--batch_size", str(a.batch_size),
            "--log_samples", "--output_path", a.output_dir]
    if a.backend == "vllm":
        # lm-eval's default (False) makes vLLM return Gemma's indentation tokens as raw U+2581, so code never compiles.
        cmd += ["--gen_kwargs", "spaces_between_special_tokens=True"]
    if a.track == "instruct":
        cmd += ["--apply_chat_template", "--system_instruction", SYSTEM_PROMPT]
    # Base track: never a chat template; stop sequences are pinned per task YAML.
    if a.limit:
        cmd += ["--limit", str(a.limit)]
    if a.use_cache:
        cmd += ["--use_cache", a.use_cache]
    return cmd


def _gpu_name() -> Optional[str]:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def _git_info() -> dict:
    root = str(Path(__file__).resolve().parents[2])
    try:
        commit = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=5, check=True).stdout.strip() or None
        status = subprocess.run(["git", "-C", root, "status", "--porcelain"],
                                capture_output=True, text=True, timeout=5, check=True).stdout
        return {"commit": commit, "dirty": bool(status.strip())}
    except Exception:
        return {"commit": None, "dirty": None}


def _versions() -> dict:
    from importlib.metadata import version
    out = {"tr_eval": __version__, "python": sys.version.split()[0]}
    for dist in ("lm-eval", "vllm", "torch", "transformers", "datasets"):
        try:
            out[dist] = version(dist)
        except Exception:
            out[dist] = None
    return out


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tr-eval-run", description=__doc__)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--track", choices=["base", "instruct"], required=True)
    ap.add_argument("--revision", default=None, help="model commit SHA (pin for publishable runs)")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: N docs per (sub)task")
    ap.add_argument("--tasks", default=None, help="override task/group list (comma-separated)")
    ap.add_argument("--tasks-dir", default=None)
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--batch-size", default="auto")
    ap.add_argument("--think", choices=["off", "on", "auto"], default="off",
                    help="instruct only: 'off' (default) and 'on' pass enable_thinking; 'auto' leaves the template default")
    ap.add_argument("--extra-model-args", default=None)
    ap.add_argument("--use-cache", default=None, help="lm-eval sqlite cache path (resume)")
    ap.add_argument("--legacy-cli", action="store_true", help="call 'lm_eval --model ...' without 'run'")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv=None) -> int:
    a = make_parser().parse_args(argv)
    tasks_dir = find_tasks_dir(a.tasks_dir)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "__", a.model_id.replace("/", "__")).strip("._") or "model"
    a.output_dir = a.output_dir or os.path.join("out", slug, a.track)
    cmd = build_command(a, tasks_dir)
    print("$ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    if a.dry_run:
        return 0
    if cmd[:3] == [sys.executable, "-m", "lm_eval"] and importlib.util.find_spec("lm_eval") is None:
        raise SystemExit("lm-eval not installed; run: pip install -e '.[run]' or '.[vllm,hf]'")
    os.makedirs(a.output_dir, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("VLLM_MAX_STOP_STRINGS", "16")
    start, started = time.time(), _dt.datetime.now(_dt.timezone.utc)
    rc = subprocess.call(cmd, env=env)
    meta = {
        "run_id": started.strftime("%Y%m%dT%H%M%SZ"), "model_id": a.model_id, "revision": a.revision,
        "track": a.track, "think": a.think if a.track == "instruct" else None,
        "limit": a.limit, "smoke_test": a.limit is not None, "backend": a.backend,
        "command": cmd, "return_code": rc, "started_at": started.isoformat(),
        "finished_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "wall_clock_s": round(time.time() - start, 1), "gpu": _gpu_name(), "versions": _versions(),
        "git": _git_info(),
        "seed": SEED, "system_prompt_sha256": SYSTEM_PROMPT_SHA256 if a.track == "instruct" else None,
        "decoding": {"temperature": 0.0, "do_sample": False, "top_p": 1.0, "n": 1},
        "dataset_revisions": {k: {"path": v["path"], "revision": v["revision"]} for k, v in DATASETS.items()},
    }
    with open(os.path.join(a.output_dir, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(f"lm-eval exit code {rc}; wall-clock {meta['wall_clock_s']} s; meta -> {a.output_dir}/meta.json")
    return rc


if __name__ == "__main__":
    sys.exit(main())
