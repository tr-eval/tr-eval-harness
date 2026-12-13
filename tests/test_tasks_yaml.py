import glob
import json
import os
import re

import pytest
import yaml

from tr_eval.constants import DATASETS, SYSTEM_PROMPT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK_DIR = os.path.join(ROOT, "tasks")


class Fn(str):
    pass


class Loader(yaml.SafeLoader):
    pass


Loader.add_constructor("!function", lambda l, n: Fn(l.construct_scalar(n)))


def load_all():
    out = {}
    for p in sorted(glob.glob(os.path.join(TASK_DIR, "*.yaml"))):
        with open(p, encoding="utf-8") as fh:
            out[os.path.basename(p)] = yaml.load(fh, Loader=Loader)
    return out


ALL = load_all()
TASKS = {v["task"]: v for v in ALL.values() if "group" not in v}
GROUPS = {v["group"]: v for v in ALL.values() if "group" in v}
SEVEN = ["gsm8k_tr", "arc_tr", "olympiad_tr", "belebele_tr", "xquad_tr", "humanevalplus_tr", "bilmecebench_tr"]


def test_counts():
    assert len(TASKS) == 2 * (6 + 5)      # 6 single tasks + 5 olympiad splits, x2 tracks
    assert set(GROUPS) == {"tr_eval_v0_1", "tr_eval_v0_1_instruct", "tr_eval_olympiad_tr", "tr_eval_olympiad_tr_instruct"}


def test_group_yaml_combines_all_seven():
    assert os.path.exists(os.path.join(TASK_DIR, "tr_eval_v0_1.yaml"))
    assert GROUPS["tr_eval_v0_1"]["task"] == [f"tr_eval_{k}" for k in SEVEN]
    assert GROUPS["tr_eval_v0_1_instruct"]["task"] == [f"tr_eval_{k}_instruct" for k in SEVEN]
    for g in GROUPS.values():
        for m in g["task"]:
            assert m in TASKS or m in GROUPS, m


@pytest.mark.parametrize("name", sorted(TASKS))
def test_task_schema(name, task_utils):
    t = TASKS[name]
    for k in ("task", "dataset_path", "dataset_kwargs", "test_split", "output_type", "doc_to_text",
              "doc_to_target", "metric_list", "num_fewshot", "metadata"):
        assert k in t, (name, k)
    key = "olympiad_tr" if "olympiad" in name else name[len("tr_eval_"):].replace("_instruct", "")
    d = DATASETS[key]
    assert t["dataset_path"] == d["path"] and t["dataset_name"] == d["name"]
    assert t["dataset_kwargs"]["revision"] == d["revision"]
    if key == "olympiad_tr":
        assert t["test_split"] in d["splits"]
    else:
        assert t["test_split"] == d["split"]
    assert t["output_type"] in ("generate_until", "multiple_choice")
    for v in list(t.values()) + list((t.get("fewshot_config") or {}).values()):
        if isinstance(v, Fn):
            assert v.startswith("utils.") and callable(getattr(task_utils, v.split(".", 1)[1])), v
    instruct = name.endswith("_instruct")
    assert t["metadata"]["tr_eval_track"] == ("instruct" if instruct else "base")
    if t["output_type"] == "generate_until":
        gk = t["generation_kwargs"]
        assert gk["do_sample"] is False and gk["temperature"] == 0.0 and gk["max_gen_toks"] > 0
        assert isinstance(gk["until"], list)
        if instruct:
            assert gk["until"] == []      # only model EOS/EOT on the instruct track
        else:
            assert gk["until"], "base track must pin explicit stop sequences"
        names = [m["metric"] for m in t["metric_list"]]
        assert "parse_rate" in names or key in ("arc_tr", "belebele_tr", "olympiad_tr")
    if instruct:
        assert t["num_fewshot"] == 0 and "fewshot_split" not in t


def test_dataset_pins_are_full_shas_and_match_lock_file():
    with open(os.path.join(ROOT, "datasets.lock.json"), encoding="utf-8") as fh:
        lock = json.load(fh)
    assert lock == {k: {"path": d["path"], "config": d["name"], "revision": d["revision"],
                        "license": d["license"], "n_scored": d["n_scored"]} for k, d in DATASETS.items()}
    assert all(re.fullmatch(r"[0-9a-f]{40}", d["revision"]) for d in DATASETS.values())


def test_belebele_zero_shot_no_leakage():
    for n in ("tr_eval_belebele_tr", "tr_eval_belebele_tr_instruct"):
        assert TASKS[n]["num_fewshot"] == 0 and "fewshot_split" not in TASKS[n] and "fewshot_config" not in TASKS[n]


def test_fewshot_settings_match_spec():
    assert TASKS["tr_eval_gsm8k_tr"]["num_fewshot"] == 8 and TASKS["tr_eval_gsm8k_tr"]["fewshot_split"] == "train"
    assert TASKS["tr_eval_arc_tr"]["num_fewshot"] == 5
    assert TASKS["tr_eval_xquad_tr"]["num_fewshot"] == 3
    assert TASKS["tr_eval_bilmecebench_tr"]["num_fewshot"] == 5
    assert TASKS["tr_eval_olympiad_tr_fizik"]["num_fewshot"] == 3
    assert TASKS["tr_eval_humanevalplus_tr"]["num_fewshot"] == 0
    gm = {n: TASKS[n]["generation_kwargs"]["max_gen_toks"] for n in TASKS if "generation_kwargs" in TASKS[n]}
    assert gm["tr_eval_gsm8k_tr"] == 512 and gm["tr_eval_gsm8k_tr_instruct"] == 1024
    assert gm["tr_eval_olympiad_tr_fizik_instruct"] == 3072 and gm["tr_eval_xquad_tr"] == 64
    assert gm["tr_eval_humanevalplus_tr"] == 768 and gm["tr_eval_bilmecebench_tr"] == 16
    assert gm["tr_eval_bilmecebench_tr_instruct"] == 32 and gm["tr_eval_arc_tr_instruct"] == gm["tr_eval_belebele_tr_instruct"] == 256
    assert TASKS["tr_eval_gsm8k_tr"]["generation_kwargs"]["until"] == ["\n\nSoru:", "Soru:"]
    assert TASKS["tr_eval_humanevalplus_tr"]["generation_kwargs"]["until"] == ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#"]


def test_prompts_render(task_utils):
    u = task_utils
    gsm = {"question translated": "Kaç?", "answer translated": "a <<1=1>>1\n#### 1", "answer": "#### 1"}
    assert u.gsm8k_base_text(gsm) == "Soru: Kaç?\nCevap:" and "<<" not in u.gsm8k_base_target(gsm)
    arc = {"question translated": "S", "answerKey": "2", "choices translated": {"text": ["x", "y", "z"], "label": ["1", "2", "3"]}}
    assert u.arc_target(arc) == 1 and u.arc_choices_text(arc) == ["x", "y", "z"]
    assert "C) z" in u.arc_instruct_text(arc)
    he = {"prompt": "def f():\n"}
    assert "\x60\x60\x60python" in u.he_instruct_text(he)
    assert u.gsm8k_process_results(gsm, ["Cevap: 1"]) == {"exact_match": 1.0, "parse_rate": 1.0}
    for s in DATASETS["olympiad_tr"]["splits"]:
        assert callable(getattr(u, "olympiad_process_docs_" + s)) and callable(getattr(u, "olympiad_fewshot_" + s))


def test_run_command_tracks(root):
    from tr_eval.run import build_command, make_parser
    p = make_parser()
    tasks_dir = os.path.join(root, "tasks")
    base = build_command(p.parse_args(["--model-id", "Qwen/Qwen3-8B-Base", "--track", "base", "--limit", "25",
                                       "--output-dir", "o"]), tasks_dir)
    assert "--apply_chat_template" not in base and "tr_eval_v0_1" in base and "--log_samples" in base
    assert base[base.index("--gen_kwargs") + 1] == "spaces_between_special_tokens=True"     # Gemma indentation
    hf = build_command(p.parse_args(["--model-id", "Qwen/Qwen3-8B", "--track", "base", "--backend", "hf",
                                     "--output-dir", "o"]), tasks_dir)
    assert "--gen_kwargs" not in hf                                       # a vLLM-only option
    assert base[base.index("--seed") + 1] == "0,1234,1234,1234" and base[base.index("--limit") + 1] == "25"
    inst = build_command(p.parse_args(["--model-id", "Qwen/Qwen3-8B", "--track", "instruct", "--output-dir", "o"]),
                         tasks_dir)
    assert "--apply_chat_template" in inst and inst[inst.index("--system_instruction") + 1] == SYSTEM_PROMPT
    assert "enable_thinking=False" in inst[inst.index("--model_args") + 1] and "tr_eval_v0_1_instruct" in inst
    inst_auto = build_command(p.parse_args(["--model-id", "Qwen/Qwen3-8B", "--track", "instruct",
                                            "--think", "auto", "--output-dir", "o"]), tasks_dir)
    assert "enable_thinking" not in inst_auto[inst_auto.index("--model_args") + 1]
    inst_on = build_command(p.parse_args(["--model-id", "org/model", "--track", "instruct",
                                          "--think", "on", "--output-dir", "o"]), tasks_dir)
    assert "enable_thinking=True,think_end_token=" in inst_on[inst_on.index("--model_args") + 1]
    extra = 'attention_config={"flash_attn_version":2}'
    nested = build_command(p.parse_args(["--model-id", "org/model", "--track", "base", "--extra-model-args", extra,
                                         "--output-dir", "o"]), tasks_dir)
    i = nested.index("--model_args")
    assert "{" not in nested[i + 1] and nested[i + 2:i + 4] == [extra, "--tasks"]
    for bad in (
        ["--model-id", "org/m,trust_remote_code=True", "--track", "base"],
        ["--model-id", "../../etc", "--track", "base"],
        ["--model-id", "Qwen/Qwen3-8B", "--track", "base", "--revision", "main,trust_remote_code=True"],
        ["--model-id", "Qwen/Qwen3-8B", "--track", "base", "--extra-model-args", "trust_remote_code=True"],
        ["--model-id", "Qwen/Qwen3-8B", "--track", "instruct", "--extra-model-args", "enable_thinking=True"],
    ):
        with pytest.raises(ValueError):
            build_command(p.parse_args(bad), tasks_dir)


@pytest.mark.parametrize("args,think", [
    (["--track", "instruct"], "off"), (["--track", "instruct", "--think", "on"], "on"),
    (["--track", "instruct", "--think", "auto"], "auto"), (["--track", "base", "--think", "on"], None),
])
def test_meta_records_think(root, tmp_path, monkeypatch, args, think):
    from tr_eval import run
    monkeypatch.setattr(run, "lm_eval_cmd", lambda: ["lm-eval"])
    monkeypatch.setattr(run.subprocess, "call", lambda cmd, env: 0)
    out = tmp_path / "o"
    assert run.main(["--model-id", "org/model", "--tasks-dir", os.path.join(root, "tasks"),
                     "--output-dir", str(out), *args]) == 0
    meta = json.loads((out / "meta.json").read_text())
    assert meta["think"] == think


def test_generated_yamls_match_gen_tasks(root):
    import importlib.util
    spec = importlib.util.spec_from_file_location("gen_tasks", os.path.join(root, "tools", "gen_tasks.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    expected = {name + ".yaml": text for name, text in mod.files}
    on_disk = {os.path.basename(p): open(p, encoding="utf-8").read()
               for p in glob.glob(os.path.join(TASK_DIR, "*.yaml"))}
    assert on_disk == expected
