import json
import math
import os

import numpy as np
import pyarrow.parquet as pq
import pytest

from tr_eval.constants import DATASETS, DOMAINS, N_SCORED_TOTAL, OLYMPIAD_GROUP, SYSTEM_PROMPT_SHA256, TASK_KEYS
from tr_eval.scorer import (_norm, aggregate, bootstrap_indices, combine, format_table, load_samples, max_model_len,
                            parse_task_name, score_samples, task_value)
from tr_eval.score_cli import main as score_main


def rec(task, i, score, chance=0.0, parse_ok=True, subgroup=None, split=None):
    return {"task": task, "lm_eval_task": "tr_eval_" + task, "track": "base", "split": split, "subgroup": subgroup,
            "doc_id": i, "prompt": "p", "prompt_sha256": None, "raw_output": "", "extracted": None, "gold": None,
            "score": float(score), "correct": bool(score), "parse_ok": parse_ok, "chance": chance,
            "n_choices": None, "extra": "{}"}


def full_records(seed=0, parse_fail_task=None):
    rng = np.random.default_rng(seed)
    out = []
    for t in TASK_KEYS:
        if t == "olympiad_tr":
            for sp, n in DATASETS[t]["n_mcq_per_split"].items():
                out += [rec(t, i, rng.random() < 0.5, 0.2, subgroup=OLYMPIAD_GROUP[sp], split=sp)
                        for i in range(n - DATASETS[t]["fewshot_per_split"])]
            continue
        for i in range(DATASETS[t]["n_scored"]):
            if t in ("arc_tr", "belebele_tr"):
                out.append(rec(t, i, rng.random() < 0.6, 0.25))
            else:
                out.append(rec(t, i, rng.random() < 0.4, 0.0, parse_ok=not (t == parse_fail_task and i % 2)))
    return out


def test_counts_constant():
    assert N_SCORED_TOTAL == 6418
    assert len(DOMAINS) == 6 and sum(len(v) for v in DOMAINS.values()) == 7


def test_parse_task_name():
    assert parse_task_name("tr_eval_gsm8k_tr") == ("gsm8k_tr", "base", None)
    assert parse_task_name("tr_eval_arc_tr_instruct") == ("arc_tr", "instruct", None)
    assert parse_task_name("tr_eval_olympiad_tr_ortaokul_matematik_instruct") == ("olympiad_tr", "instruct", "ortaokul_matematik")
    with pytest.raises(ValueError):
        parse_task_name("arc_easy")


def test_chance_normalization():
    s = np.array([1, 1, 0, 0], float)
    assert float(_norm(s, np.full(4, 0.25))) == pytest.approx((0.5 - 0.25) / 0.75)
    assert float(_norm(s, np.zeros(4))) == 0.5
    assert float(_norm(np.zeros(4), np.full(4, 0.25))) == pytest.approx(-1 / 3)   # negatives not clipped
    # per-item chance 1/k_i with mixed choice counts (ARC 3/4/5-choice items)
    c = np.array([1 / 3, 1 / 4, 1 / 5, 1 / 4])
    assert float(_norm(s, c)) == pytest.approx((0.5 - c.mean()) / (1 - c.mean()))


def test_olympiad_macro_equal_weight():
    s = np.array([1, 1, 1, 1, 0, 0], float)
    g = np.array(["bilgisayar"] * 4 + ["fizik", "matematik"], dtype=object)
    v = float(task_value("olympiad_tr", s, np.full(6, 0.2), g))
    assert v == pytest.approx((1.0 + (-0.25) + (-0.25)) / 3)


def test_combine_domains():
    tv = {t: 0.5 for t in TASK_KEYS}
    tv["xquad_tr"] = 0.7
    dom, overall, complete = combine(tv)
    assert dom["okuma"] == pytest.approx(60.0) and complete
    assert overall == pytest.approx((50 * 5 + 60) / 6)
    tv["humanevalplus_tr"] = None
    dom, overall, complete = combine(tv)
    assert dom["kod"] is None and overall is None and not complete


def test_bootstrap_deterministic_and_paired():
    g = np.array(["a"] * 10 + ["b"] * 5, dtype=object)
    i1, i2 = bootstrap_indices("arc_tr", g, 1000, 42), bootstrap_indices("arc_tr", g, 1000, 42)
    assert (i1 == i2).all()
    assert not (i1 == bootstrap_indices("arc_tr", g, 1000, 43)).all()
    assert (i1[:, :10] < 10).all() and (i1[:, 10:] >= 10).all()       # stratified
    s1 = aggregate(full_records(), B=1000, seed=42)
    s2 = aggregate(full_records(), B=1000, seed=42)
    assert s1["ci95"] == s2["ci95"] and s1["tasks"]["arc_tr"]["ci95"] == s2["tasks"]["arc_tr"]["ci95"]
    lo, hi = s1["ci95"]
    assert lo <= s1["tr_eval_score"] <= hi and hi - lo > 0
    assert s1["bootstrap"] == {**s1["bootstrap"], "B": 1000, "seed": 42}


def test_parse_rate_gate_flags_silent_zero():
    s = aggregate(full_records(parse_fail_task="gsm8k_tr"), B=200, seed=42)
    assert s["tasks"]["gsm8k_tr"]["parse_gate"] == "format-failure"
    assert s["tasks"]["gsm8k_tr"]["parse_rate"] == pytest.approx(0.5, abs=1e-3)
    assert s["format_failures"] == ["gsm8k_tr"] and s["flagged_domains"] == ["matematik"]
    assert s["valid"] is False and s["tr_eval_score"] is None and s["tr_eval_score_raw"] is not None
    ok = aggregate(full_records(), B=200, seed=42)
    assert ok["valid"] and ok["tr_eval_score"] is not None


def test_gate_ignores_cut_off_answers_but_not_unreadable_ones():
    def run(extra):
        recs = full_records(parse_fail_task="gsm8k_tr")
        for r in recs:
            if not r["parse_ok"]:
                r["extra"] = json.dumps(extra)
        return aggregate(recs, B=10)
    cut = run({"truncated": True, "looped": True})
    e = cut["tasks"]["gsm8k_tr"]
    assert cut["valid"] and cut["tr_eval_score"] == run({})["tr_eval_score_raw"]      # still scored as wrong
    assert e["parse_rate"] == pytest.approx(0.5, abs=1e-3) and e["format_rate"] == 1.0 and e["truncated_unparsed"] == 659
    assert e["loop_rate"] == pytest.approx(0.5, abs=1e-3) and e["cut_rate"] == 0 and "TOKEN-LIMIT" not in format_table(cut)
    assert not run({"truncated": False})["valid"] and not run({})["valid"]


@pytest.mark.parametrize("cut,looped,gate", [
    (659, False, "ok"), (660, False, "token-limit"),       # 1319 items: 50% is the limit
    (1187, True, "ok"), (1188, True, "loop-limit"),        # loops are scored up to 90%
])
def test_mostly_cut_off_task_is_withheld(cut, looped, gate):
    recs = full_records()
    for r in recs:
        if r["task"] == "gsm8k_tr" and r["doc_id"] < cut:
            r.update(parse_ok=False, score=0.0, extra=json.dumps({"truncated": True, "looped": looped}))
    s = aggregate(recs, B=10)
    assert s["tasks"]["gsm8k_tr"]["parse_gate"] == gate and s["valid"] is (gate == "ok")
    assert s["limit_failures"] == ([] if gate == "ok" else ["gsm8k_tr"])
    assert (s["tr_eval_score"] is None) is (gate != "ok") and s["flagged_domains"] == ([] if gate == "ok" else ["matematik"])
    assert ("TOKEN-LIMIT" in format_table(s)) is (gate != "ok")


def test_truncated_flag_needs_limit_and_tokenizer():
    def extra(text, limit, count=lambda t: len(t.split())):
        row = {"doc_id": 0, "doc": {"answer": "#### 1"}, "filtered_resps": [text],
               "arguments": {"gen_args_0": {"arg_0": "p", "arg_1": {"max_gen_toks": limit} if limit else {}}}}
        return json.loads(score_samples({"tr_eval_gsm8k_tr": [row]}, count_tokens=count)[0]["extra"])
    text = " ".join(str(i * 7919 % 10007) for i in range(400))             # does not repeat
    assert extra(text, 400) == extra(text, 404) == {"truncated": True, "looped": False}
    assert extra("aynı satır\n" * 200, 400) == {"truncated": True, "looped": True}
    block = " ".join(str(i * 7919 % 10007) for i in range(350)) + "\n"     # a loop longer than 1500 characters
    assert extra(block * 2, 700)["looped"] is False and extra(block * 3, 1050)["looped"] is True
    assert extra("aynı satır\n" * 200, 900) == {"truncated": False, "looped": False}
    assert extra("a " * 100, None) == extra("a " * 100, 100, None) == {}
    assert extra("aynı satır\n" * 200 + "Cevap: 1", 400)["looped"]        # readable answers count as loops too


def test_prompts_over_the_context_are_counted():
    meta = {"command": ["lm-eval", "--model_args", "pretrained=m,max_model_len=100,seed=1234"]}
    assert max_model_len(meta) == 100 and max_model_len({}) is max_model_len(None) is None
    assert max_model_len({"command": meta["command"] + ["max_model_len=200"]}) == 200      # --extra-model-args

    def gen(i, words):
        return {"doc_id": i, "doc": {"answer": "#### 1"}, "filtered_resps": ["Cevap: 1"],
                "arguments": {"gen_args_0": {"arg_0": "kelime " * words, "arg_1": {"max_gen_toks": 40}}}}

    def mcq(i, words):
        doc = {"answer_letter": "A", "choice_values": "A) 1\nB) 2", "has_choices": "true", "has_answer": "true",
               "has_figure": "false"}
        return {"doc_id": i, "doc": doc, "arguments": [["kelime " * words, " A"], ["kelime " * words, " B"]],
                "filtered_resps": [["-1", "False"], ["-2", "False"]]}

    samples = {"tr_eval_gsm8k_tr": [gen(0, 60), gen(1, 61), gen(2, 5)], "tr_eval_olympiad_tr_fizik": [mcq(0, 98), mcq(1, 99)]}
    s = aggregate(score_samples(samples, count_tokens=lambda t: len(t.split()), context_len=100), B=10)
    assert s["tasks"]["gsm8k_tr"]["context_truncated"] == s["tasks"]["olympiad_tr"]["context_truncated"] == 1
    assert s["context_truncated"] == 2 and "lost their beginning (over the context length): 2" in format_table(s)
    for kwargs in ({}, {"count_tokens": len}, {"context_len": 100}):                        # not measured is not 0
        s = aggregate(score_samples(samples, **kwargs), B=10)
        assert s["context_truncated"] is s["tasks"]["gsm8k_tr"]["context_truncated"] is None


def test_unmeasured_cut_offs_are_not_reported_as_zero():
    s = aggregate(full_records(), B=10)
    assert s["tasks"]["gsm8k_tr"]["loop_rate"] is s["tasks"]["gsm8k_tr"]["cut_rate"] is None
    assert "0.0%" not in format_table(s)


def test_partial_or_failed_run_withholds_score():
    full = full_records()
    assert aggregate(full, B=10, meta={"return_code": 0})["complete"]
    crashed = aggregate(full, B=10, meta={"return_code": 1})
    assert crashed["run_failed"] and not crashed["complete"] and crashed["tr_eval_score"] is None
    s = aggregate(full[1:], B=10)
    assert s["incomplete_tasks"] == {"gsm8k_tr": {"n": 1318, "expected": 1319}}
    assert not s["complete"] and s["tr_eval_score"] is None and s["tr_eval_score_raw"] is not None
    assert "gsm8k_tr 1318/1319" in format_table(s)
    with pytest.raises(ValueError, match="duplicate"):
        aggregate(full[1:] + [full[1]], B=10)
    with pytest.raises(ValueError, match="duplicate"):
        aggregate(full + [full[0]], B=10)


def test_olympiad_split_mismatch_marks_incomplete():
    recs = full_records()
    for r in recs:
        if r["task"] == "olympiad_tr" and r["split"] == "fizik" and r["doc_id"] == 0:
            r["split"] = "matematik"
            r["doc_id"] = 999
            break
    s = aggregate(recs, B=10)
    assert not s["complete"] and "olympiad_tr" in s["incomplete_tasks"]


def test_unexecuted_code_marks_incomplete():
    recs = [r for r in full_records() if r["task"] != "humanevalplus_tr"]
    recs += [dict(rec("humanevalplus_tr", i, 0), score=float("nan"), correct=None) for i in range(5)]
    s = aggregate(recs, B=100)
    assert s["tasks"]["humanevalplus_tr"]["score"] is None
    assert not s["complete"] and s["tr_eval_score"] is None and s["tr_eval_score_raw"] is None
    assert s["ci95"] is None and s["domains"]["kod"]["score"] is None


def test_threshold_override_and_track_prompt_sha():
    full = full_records()
    base = aggregate(full, B=10, track="base")
    assert base["system_prompt_sha256"] is None
    inst = aggregate([dict(r, track="instruct") for r in full], B=10, track="instruct")
    assert inst["system_prompt_sha256"] == SYSTEM_PROMPT_SHA256
    custom = aggregate(full_records(parse_fail_task="gsm8k_tr"), B=10, parse_threshold=0.1)
    assert not custom["valid"] and custom["tr_eval_score"] is None


def _write_samples(d):
    os.makedirs(d / "Qwen__Qwen3-8B-Base", exist_ok=True)
    gsm = [{"doc_id": i, "doc": {"question translated": "q", "answer": "#### 2,125", "answer translated": "#### 2,125"},
            "arguments": {"gen_args_0": {"arg_0": "Soru: q\nCevap:", "arg_1": {}}},
            "resps": [["x"]], "filtered_resps": [out]} for i, out in enumerate([" 2.125 eder.\n#### 2.125", " bilmem"])]
    arc_doc = {"question translated": "q", "answerKey": "1",
               "choices translated": {"text": ["a", "bb", "ccc"], "label": ["1", "2", "3"]}}
    arc = [{"doc_id": 0, "doc": arc_doc,
            "arguments": {f"gen_args_{j}": {"arg_0": "Soru: q\nCevap:", "arg_1": " " + t} for j, t in enumerate(["a", "bb", "ccc"])},
            "resps": [[[-1.0, False]], [[-3.0, False]], [[-9.0, False]]],
            "filtered_resps": [[-1.0, False], [-3.0, False], [-9.0, False]]}]
    oly = [{"doc_id": 0, "doc": {"answer_letter": "A", "choice_values": "A) 1\nB) 2\nC) 3\nD) 4\nE) 5",
                                 "has_choices": "true", "has_answer": "true", "has_figure": "false"},
            "arguments": [["ctx", " A"], ["ctx", " B"], ["ctx", " C"], ["ctx", " D"], ["ctx", " E"]],
            "filtered_resps": [["-0.5", "False"], ["-2", "False"], ["-2", "False"], ["-2", "False"], ["-2", "False"]]}]
    for name, rows in (("tr_eval_gsm8k_tr", gsm), ("tr_eval_arc_tr", arc), ("tr_eval_olympiad_tr_fizik", oly)):
        with open(d / "Qwen__Qwen3-8B-Base" / f"samples_{name}_2026-12-13T01-02-03.456789.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_end_to_end_lm_eval_samples(tmp_path):
    _write_samples(tmp_path)
    samples = load_samples(str(tmp_path))
    assert set(samples) == {"tr_eval_gsm8k_tr", "tr_eval_arc_tr", "tr_eval_olympiad_tr_fizik"}
    recs = score_samples(samples)
    by = {(r["task"], r["doc_id"]): r for r in recs}
    assert by[("gsm8k_tr", 0)]["score"] == 1.0 and by[("gsm8k_tr", 1)]["parse_ok"] is False
    assert by[("arc_tr", 0)]["score"] == 1.0 and by[("arc_tr", 0)]["chance"] == pytest.approx(1 / 3)
    assert by[("olympiad_tr", 0)]["subgroup"] == "fizik" and by[("olympiad_tr", 0)]["score"] == 1.0
    assert by[("gsm8k_tr", 0)]["prompt_sha256"]
    assert score_main(["--samples-dir", str(tmp_path), "--model-id", "Qwen/Qwen3-8B-Base", "--track", "base",
                       "--bootstrap", "100"]) == 0
    summ = json.load(open(tmp_path / "scored" / "summary.json"))
    assert summ["model_id"] == "Qwen/Qwen3-8B-Base" and summ["format_failures"] == ["gsm8k_tr"]
    assert summ["complete"] is False
    df = pq.read_table(tmp_path / "scored" / "predictions.parquet")
    assert df.num_rows == 4
    for col in ("run_id", "task", "doc_id", "prompt_sha256", "raw_output", "extracted", "gold", "correct",
                "score", "parse_ok", "chance"):
        assert col in df.column_names
    assert score_main(["--samples-dir", str(tmp_path), "--track", "base", "--bootstrap", "10", "--strict"]) == 2


def _write_run(root, run, task="tr_eval_gsm8k_tr", return_code=0):
    d = root / run / "m1"
    d.mkdir(parents=True, exist_ok=True)
    row = {"doc_id": 0, "doc": {"answer": "#### 1"}, "filtered_resps": ["Cevap: 1"]}
    (d / f"samples_{task}_2026-12-13T01-02-03.456789.jsonl").write_text(json.dumps(row) + "\n")
    (root / run / "meta.json").write_text(json.dumps({"return_code": return_code, "model_id": "org/m1"}))


def test_mixed_tracks_or_runs_rejected(tmp_path, capsys):
    _write_run(tmp_path, "base")
    _write_run(tmp_path, "instruct", "tr_eval_gsm8k_tr_instruct")
    with pytest.raises(ValueError, match="several runs/tracks"):
        load_samples(str(tmp_path))
    assert score_main(["--samples-dir", str(tmp_path)]) == 1
    assert "--track" in capsys.readouterr().err
    assert set(load_samples(str(tmp_path), "base")) == {"tr_eval_gsm8k_tr"}
    _write_run(tmp_path, "base_rev2", "tr_eval_xquad_tr")      # same model, another run
    with pytest.raises(ValueError, match="several runs/tracks"):
        load_samples(str(tmp_path), "base")
    with pytest.raises(ValueError, match="several tracks"):
        aggregate([rec("gsm8k_tr", 0, 1), dict(rec("gsm8k_tr", 0, 1), track="instruct")], B=10)


@pytest.mark.parametrize("sub", ["", "base", "base/m1"])
def test_crash_seen_from_any_folder_level(tmp_path, sub):
    _write_run(tmp_path, "base", return_code=1)
    _write_run(tmp_path, "instruct", "tr_eval_gsm8k_tr_instruct")
    out = tmp_path / "scored"
    args = ["--samples-dir", str(tmp_path / sub), "--track", "base", "--out-dir", str(out), "--bootstrap", "10"]
    assert score_main(args) == 0
    assert score_main(args + ["--strict"]) == 2      # withheld score, although the format is fine
    s = json.load(open(out / "summary.json"))
    assert s["run_failed"] and s["model_id"] == "org/m1" and not s["format_failures"]


def test_version_is_consistent(root):
    import tr_eval
    from tr_eval.constants import VERSION
    assert tr_eval.__version__ == VERSION
    with open(os.path.join(root, "pyproject.toml"), encoding="utf-8") as fh:
        assert f'\nversion = "{VERSION}"\n' in fh.read()
