"""Network check against the pinned HF datasets (datasets-server /rows API; no GPU, no 'datasets' lib).

Verifies row counts, filters and gold parsing used by the task configs, and runs every HumanEval+-TR
canonical solution through the sandbox executor (base + plus). Run: python tools/verify_real_data.py
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from tr_eval import docs as D  # noqa: E402
from tr_eval.code_exec import extract_program, run_suite  # noqa: E402
from tr_eval.constants import DATASETS  # noqa: E402
from tr_eval.normalize import parse_number  # noqa: E402

API = "https://datasets-server.huggingface.co/rows"


def rows(path, config, split):
    out, off = [], 0
    while True:
        q = urllib.parse.urlencode({"dataset": path, "config": config, "split": split, "offset": off, "length": 100})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(API + "?" + q, timeout=60) as r:
                    j = json.load(r)
                break
            except Exception:
                time.sleep(2 + 3 * attempt)
        else:
            raise RuntimeError(f"fetch failed {path} {split} {off}")
        out += [x["row"] for x in j["rows"]]
        off += 100
        if off >= j["num_rows_total"]:
            return out


def check_pins():
    """The /rows API serves only the latest revision, so its rows are the pinned data only while
    every dataset's current commit equals its pin."""
    for d in DATASETS.values():
        with urllib.request.urlopen("https://huggingface.co/api/datasets/" + d["path"], timeout=60) as r:
            sha = json.load(r)["sha"]
        if sha != d["revision"]:
            raise SystemExit(f"{d['path']} moved: pinned {d['revision']}, now {sha}; cannot verify the pinned data")


def main():
    check_pins()
    res = {}
    g = rows("BILGEM-AI/GSM8K-TR", "default", "test")
    golds = [D.gsm8k_gold(d) for d in g]
    commas = [d for d in g if "," in str(d["gold_answer"])]
    mism = [d["gold_answer"] for d, v in zip(g, golds) if parse_number(str(d["gold_answer"])) != v]
    res["gsm8k"] = {"n": len(g), "english_comma_golds": len(commas), "gold_vs_gold_answer_mismatch": mism[:5]}

    a = rows("BILGEM-AI/ARC-Challenge-TR", "default", "test")
    idx = [D.arc_gold_index(d) for d in a]
    res["arc"] = {"n": len(a), "n_scored": len(a) - 5,
                  "numeric_keys": sum(str(d["answerKey"]).isdigit() for d in a),
                  "n_choices": dict(Counter(D.arc_n_choices(d) for d in a)),
                  "mean_chance": sum(1 / D.arc_n_choices(d) for d in a[5:]) / (len(a) - 5)}

    oly = {}
    ks = Counter()
    for s in DATASETS["olympiad_tr"]["splits"]:
        rs = [d for d in rows(DATASETS["olympiad_tr"]["path"], "default", s) if D.olympiad_keep(d)]
        oly[s] = len(rs)
        for d in rs:
            ks[len(D.olympiad_letters(d))] += 1
            D.olympiad_gold_index(d)
    res["olympiad"] = {"per_split": oly, "total": sum(oly.values()), "n_scored": sum(oly.values()) - 15,
                       "n_choices": dict(ks)}

    b = rows("facebook/belebele", "tur_Latn", "test")
    res["belebele"] = {"n": len(b), "gold_dist": dict(Counter(D.belebele_gold_index(d) for d in b))}
    x = rows("google/xquad", "xquad.tr", "validation")
    res["xquad"] = {"n": len(x), "n_scored": len(x) - 3}
    bl = rows("selimc/bilmecebench", "default", "train")
    res["bilmece"] = {"n": len(bl), "n_scored": len(bl) - 5, "with_slash": sum("/" in d["answer"] for d in bl)}

    he = rows("DogukanUrker/HumanEvalPlus-TR", "default", "test")

    def chk(d):
        prog, ok = extract_program(d["canonical_solution"], d["prompt"], d["entry_point"])
        b_ = run_suite(prog, d, "base", 20)
        p_ = run_suite(prog, d, "plus", 20)
        return d["task_id"], ok, b_.get("passed"), p_.get("passed"), b_.get("error") or p_.get("error")

    with ThreadPoolExecutor(8) as ex:
        hr = list(ex.map(chk, he))
    fails = [r for r in hr if not (r[1] and r[2] and r[3])]
    res["humanevalplus"] = {"n": len(he), "canonical_pass_base_and_plus": len(he) - len(fails), "fails": fails[:10]}
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
