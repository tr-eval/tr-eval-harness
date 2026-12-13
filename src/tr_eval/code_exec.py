"""Sandboxed HumanEval+-TR execution (two-stage subprocess + rlimits + timeout, isolated mode).

Expected outputs come from running the dataset's canonical solution in a separate process before
running the candidate solution, so candidate code never sees canonical code, reference outputs, or
the test verdict. Best-effort isolation only: run in a disposable environment (e.g. Colab).
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from .docs import maybe_json
from .normalize import strip_thinking

FENCE = "\x60" * 3  # three backticks
_MAX_OUT_BYTES = 10 * 1024 * 1024
_MAX_DEPTH = 200

_DRIVER = r'''
import copy, json, math, os, sys

def enc(v, d=0):
    if d > 200:
        raise ValueError("max depth")
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return v if abs(v) < (1 << 53) else ["int", str(v)]
    if isinstance(v, float):
        if math.isnan(v):
            return ["float", "nan"]
        if math.isinf(v):
            return ["float", "inf" if v > 0 else "-inf"]
        return ["float", v.hex()]
    if isinstance(v, list):
        return ["list", [enc(x, d + 1) for x in v]]
    if isinstance(v, tuple):
        return ["tuple", [enc(x, d + 1) for x in v]]
    if isinstance(v, dict):
        return ["dict", [[enc(k, d + 1), enc(val, d + 1)] for k, val in v.items()]]
    if isinstance(v, (set, frozenset)):
        return ["set", [enc(x, d + 1) for x in v]]
    if isinstance(v, complex):
        def _fh(x):
            return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf") if math.isinf(x) else x.hex()
        return ["complex", _fh(v.real), _fh(v.imag)]
    if isinstance(v, (bytes, bytearray)):
        return ["bytes", bytes(v).hex()]
    return ["repr", f"{type(v).__module__}.{type(v).__qualname__}", repr(v)]

in_fd, out_fd = int(sys.argv[1]), int(sys.argv[2])
sys.argv[:] = ["driver.py"]
with os.fdopen(in_fd, "rb", closefd=True) as fh:
    cfg = json.loads(fh.read().decode("utf-8"))
mode, code, entry_point, inputs = cfg["mode"], cfg["code"], cfg["entry_point"], cfg["inputs"]
del cfg

def finish(obj):
    data = json.dumps(obj).encode("utf-8")
    with os.fdopen(out_fd, "wb", closefd=True) as fh:
        fh.write(data)
    sys.exit(0)

if mode == "cand":
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    except Exception:
        pass

ns = {}
try:
    exec(compile(code, mode, "exec"), ns)
    fn = ns[entry_point]
except BaseException as e:
    finish({"ok": False, "error": "load: " + type(e).__name__})

if mode == "ref":
    indices, outs = [], []
    for i, inp in enumerate(inputs):
        try:
            outs.append(enc(fn(*copy.deepcopy(inp))))
            indices.append(i)
        except Exception:
            pass  # input rejected by the reference contract -> skipped
    finish({"ok": True, "indices": indices, "outs": outs})

outs = []
for i, inp in enumerate(inputs):
    try:
        outs.append(enc(fn(*copy.deepcopy(inp))))
    except BaseException as e:
        finish({"ok": False, "error": "case %d: %s" % (i, type(e).__name__)})
finish({"ok": True, "outs": outs})
'''


def _dec(v: Any, d: int = 0) -> Any:
    if d > _MAX_DEPTH:
        raise ValueError("max depth")
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v
    if isinstance(v, list) and v:
        tag = v[0]
        if tag == "int":
            return int(v[1])
        if tag == "float":
            return float(v[1]) if v[1] in ("nan", "inf", "-inf") else float.fromhex(v[1])
        if tag == "list":
            return [_dec(x, d + 1) for x in v[1]]
        if tag == "tuple":
            return tuple(_dec(x, d + 1) for x in v[1])
        if tag == "dict":
            return {_dec(k, d + 1): _dec(val, d + 1) for k, val in v[1]}
        if tag == "set":
            return frozenset(_dec(x, d + 1) for x in v[1])
        if tag == "complex":
            def _pf(s):
                return float(s) if s in ("nan", "inf", "-inf") else float.fromhex(s)
            return complex(_pf(v[1]), _pf(v[2]))
        if tag == "bytes":
            return bytes.fromhex(v[1])
        if tag == "repr":
            return ("__treval_repr__", v[1], v[2])
    raise ValueError(f"invalid encoded value: {type(v).__name__}")


def eq(a: Any, b: Any, atol: float) -> bool:
    num = (int, float)
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, num) and isinstance(b, num) and (isinstance(a, float) or isinstance(b, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=max(atol, 1e-9))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(eq(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(eq(a[k], b[k], atol) for k in a)
    if isinstance(a, (set, frozenset)) and isinstance(b, (set, frozenset)):
        if a == b:
            return True
        if len(a) != len(b):
            return False
        an = sum(isinstance(x, float) and math.isnan(x) for x in a)
        bn = sum(isinstance(x, float) and math.isnan(x) for x in b)
        return (an > 0 and an == bn
                and {x for x in a if not (isinstance(x, float) and math.isnan(x))}
                == {x for x in b if not (isinstance(x, float) and math.isnan(x))})
    return a == b


def _prelude(prompt: str, defre: str) -> str:
    """Everything the prompt defines before the target function: imports and helper functions."""
    m = re.search(r"^" + defre, prompt, re.M)
    return prompt[: m.start()] if m else ""


def extract_program(text: str, prompt: str, entry_point: str) -> Tuple[str, bool]:
    """Builds a runnable program. Returns (program, parse_ok); parse_ok = non-empty and compiles."""
    raw = text or ""
    t = strip_thinking(raw) if ("<think" in raw or "</think" in raw) else raw
    lang = r"[ \t]*(?:python3|python|py)?[ \t]*\r?\n"
    blocks = re.findall(FENCE + lang + r"(.*?)" + FENCE, t, re.S | re.I)
    if not blocks:
        m = re.search(FENCE + lang + r"(.*)", t, re.S | re.I)
        blocks = [m.group(1)] if m else []
    defre = r"def\s+" + re.escape(entry_point) + r"\s*\("
    if blocks:
        with_def = [b for b in blocks if re.search(defre, b)]
        code = with_def[-1] if with_def else blocks[0]
        program = (_prelude(prompt, defre) + "\n" + code) if with_def else (prompt + code)
    elif re.search(r"^" + defre, t, re.M):
        program = _prelude(prompt, defre) + "\n" + t
    else:
        program = prompt + t
    if not t.strip():
        return program, False
    try:
        ast.parse(program)
        return program, True
    except SyntaxError:
        return program, False


def _parse_inputs(v: Any) -> List[Any]:
    v = maybe_json(v)
    return v if isinstance(v, list) else []


def _limits(timeout: float):
    def _set():  # pragma: no cover - runs in child
        import resource
        cpu = int(timeout) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        mem = 4 * 1024 ** 3
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        except (ValueError, OSError):
            pass
        resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 ** 2, 10 * 1024 ** 2))
    return _set


def _run_worker(payload: Dict[str, Any], timeout: float) -> Tuple[Optional[Dict[str, Any]], str]:
    with tempfile.TemporaryDirectory(prefix="treval_he_") as d:
        drv_path = os.path.join(d, "driver.py")
        with open(drv_path, "w", encoding="utf-8") as f:
            f.write(_DRIVER)
        env = {
            "PATH": "/usr/bin:/bin",
            "PYTHONHASHSEED": "0",
            "HOME": d,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        with tempfile.TemporaryFile(dir=d) as in_f, tempfile.TemporaryFile(dir=d) as out_f:
            in_f.write(json.dumps(payload).encode("utf-8"))
            in_f.flush()
            in_f.seek(0)
            in_fd, out_fd = in_f.fileno(), out_f.fileno()
            p = subprocess.Popen(
                [sys.executable, "-I", drv_path, str(in_fd), str(out_fd)],
                cwd=d, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                pass_fds=(in_fd, out_fd), start_new_session=True,
                preexec_fn=_limits(timeout) if os.name == "posix" else None,
            )
            try:
                _, stderr = p.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                return None, "timeout"
            finally:
                if os.name == "posix":
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, AttributeError):
                        pass
                else:
                    try:
                        p.kill()
                    except OSError:
                        pass
                p.wait()
            out_f.seek(0)
            raw = out_f.read(_MAX_OUT_BYTES + 1)
            if len(raw) > _MAX_OUT_BYTES:
                return None, "output too large"
            if not raw:
                tail = (stderr.strip().split("\n") or [""])[-1][:200]
                return None, "crash: " + tail
            try:
                return json.loads(raw.decode("utf-8")), ""
            except (UnicodeDecodeError, json.JSONDecodeError):
                return None, "bad driver output"


def run_suite(program: str, doc: Dict[str, Any], suite: str = "plus", timeout: float = 10.0) -> Dict[str, Any]:
    """suite: 'base' (base_input) or 'plus' (plus_input)."""
    inputs = _parse_inputs(doc.get("base_input" if suite == "base" else "plus_input"))
    try:
        atol = float(doc.get("atol") or 0)
    except (TypeError, ValueError):
        atol = 0.0
    entry_point = str(doc["entry_point"])
    ref_res, err = _run_worker({
        "mode": "ref",
        "code": str(doc["prompt"]) + str(doc["canonical_solution"]),
        "entry_point": entry_point,
        "inputs": inputs,
    }, timeout)
    if ref_res is None or not ref_res.get("ok"):
        return {"passed": False, "error": "ref: " + (err or (ref_res or {}).get("error", "failed"))}
    valid_inputs = [inputs[i] for i in ref_res["indices"]]
    ref_outs = ref_res["outs"]

    cand_res, err = _run_worker({
        "mode": "cand",
        "code": program,
        "entry_point": entry_point,
        "inputs": valid_inputs,
    }, timeout)
    if cand_res is None:
        return {"passed": False, "error": err}
    if not cand_res.get("ok"):
        return {"passed": False, "error": cand_res.get("error", "failed")}
    cand_outs = cand_res.get("outs")
    if not isinstance(cand_outs, list) or len(cand_outs) != len(ref_outs):
        return {"passed": False, "error": "bad driver output"}
    for i, (co, ro) in enumerate(zip(cand_outs, ref_outs)):
        try:
            if not eq(_dec(co), _dec(ro), atol):
                return {"passed": False, "error": f"case {i}: wrong output"}
        except ValueError:
            return {"passed": False, "error": f"case {i}: bad output value"}
    return {"passed": True, "n_cases": len(ref_outs)}
