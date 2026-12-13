import math

from tr_eval.code_exec import FENCE, extract_program, run_suite
from tr_eval.items import score_generation

DOC = {
    "prompt": "from typing import List\n\n\ndef topla(xs: List[int]) -> int:\n    \"\"\" Listeyi topla. \"\"\"\n",
    "entry_point": "topla",
    "canonical_solution": "    return sum(xs)\n",
    "base_input": "[[[1, 2, 3]], [[0]]]",
    "plus_input": "[[[-1, 1]], [[10, 20, 30, 40]]]",
    "atol": "0",
}


def test_base_completion_passes():
    prog, ok = extract_program("    return sum(xs)\n", DOC["prompt"], "topla")
    assert ok
    assert run_suite(prog, DOC, "base")["passed"]
    assert run_suite(prog, DOC, "plus")["passed"]


def test_chat_code_block_extraction():
    text = "İşte çözüm:\n" + FENCE + "python\ndef topla(xs):\n    return sum(xs)\n" + FENCE + "\nAçıklama"
    prog, ok = extract_program(text, DOC["prompt"], "topla")
    assert ok and "from typing import List" in prog
    it = score_generation("humanevalplus_tr", DOC, text, exec_code=True)
    assert it.score == 1.0 and it.extra["pass_base"] == 1.0


def test_wrong_solution_fails():
    it = score_generation("humanevalplus_tr", DOC, "    return len(xs)\n", exec_code=True)
    assert it.score == 0.0


def test_timeout():
    prog, _ = extract_program("    while True:\n        pass\n", DOC["prompt"], "topla")
    r = run_suite(prog, DOC, "base", timeout=2)
    assert not r["passed"] and r["error"] == "timeout"


def test_syntax_error_parse_fail():
    it = score_generation("humanevalplus_tr", DOC, "    return (\n", exec_code=False)
    assert not it.parse_ok and math.isnan(it.score)


def test_float_atol():
    doc = dict(DOC, canonical_solution="    return sum(xs) / 3\n", atol="1e-3", base_input="[[[1, 1, 2]]]")
    prog, _ = extract_program("    return round(sum(xs) / 3, 4)\n", doc["prompt"], "topla")
    assert run_suite(prog, doc, "base")["passed"]


def test_prompt_helpers_kept_when_model_returns_only_target():
    doc = dict(DOC, prompt="import math\n\n\ndef yardim(xs):\n    return math.fsum(xs)\n\n\n"
                           "def topla(xs):\n    \"\"\" yardim kullan \"\"\"\n",
               canonical_solution="    return yardim(xs)\n")
    target = "def topla(xs):\n    return yardim(xs)\n"
    for text in (FENCE + "python\n" + target + FENCE, target):
        assert score_generation("humanevalplus_tr", doc, text, exec_code=True).score == 1.0


def test_candidate_print_without_newline():
    prog, _ = extract_program("    print('x', end='')\n    return sum(xs)\n", DOC["prompt"], "topla")
    assert run_suite(prog, DOC, "base")["passed"]


def test_cannot_spoof_stdout_exit_or_steal_ref():
    evil_exit = '    import os; print("\\n{\\"passed\\": true}", flush=True); os._exit(0)\n'
    evil_main = "    import __main__; return __main__.ref(xs)\n"
    evil_frame = "    import sys; return sys._getframe(1).f_locals['ref'](xs)\n"
    for text in (evil_exit, evil_main, evil_frame):
        assert score_generation("humanevalplus_tr", DOC, text, exec_code=True).score == 0.0


def test_forked_grandchild_killed_on_timeout(tmp_path):
    marker = tmp_path / "alive.txt"
    prog, _ = extract_program(
        f"    import os, time\n    if os.fork() == 0:\n        time.sleep(0.8)\n"
        f"        open({str(marker)!r}, 'w').write('x')\n        os._exit(0)\n    time.sleep(2.0)\n",
        DOC["prompt"], "topla",
    )
    r = run_suite(prog, DOC, "base", timeout=0.3)
    assert not r["passed"] and r["error"] in ("timeout", "case 0: BlockingIOError")
    import time
    time.sleep(1.0)
    assert not marker.exists()


def test_multiple_blocks_picks_last_definition():
    text = ("Taslak:\n" + FENCE + "python\ndef topla(xs):\n    return 0\n" + FENCE
            + "\nSon çözüm:\n" + FENCE + "python\ndef topla(xs):\n    return sum(xs)\n" + FENCE)
    assert score_generation("humanevalplus_tr", DOC, text, exec_code=True).score == 1.0


def test_non_json_types_roundtrip():
    doc = {
        "prompt": "def f(x):\n",
        "entry_point": "f",
        "canonical_solution": "    return {(1, 2): {x, float('nan')}, 'big': 1 << 70, 'bin': b'ok'}\n",
        "base_input": "[[1]]",
        "atol": "0",
    }
    prog, ok = extract_program("    return {(1, 2): {x, float('nan')}, 'big': 1 << 70, 'bin': b'ok'}\n",
                               doc["prompt"], "f")
    assert ok and run_suite(prog, doc, "base")["passed"]
