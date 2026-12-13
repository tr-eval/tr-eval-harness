import json
import os

import nbformat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "notebooks", "colab_smoke_test.ipynb")


def test_notebook_valid_json_and_schema():
    with open(NB, encoding="utf-8") as fh:
        raw = json.load(fh)
    assert raw["nbformat"] == 4
    nb = nbformat.read(NB, as_version=4)
    nbformat.validate(nb)
    assert nb.metadata["accelerator"] == "GPU"


def test_notebook_parameters_and_steps():
    nb = nbformat.read(NB, as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    params = code[0]
    assert "parameters" in params.metadata.get("tags", [])
    ns = {}
    exec(params.source, ns)
    assert ns["MODEL_ID"] in ("Qwen/Qwen3-8B-Base", "BILGEM-AI/Bilge-9B-base")
    assert ns["TRACK"] in ("base", "instruct") and ns["LIMIT"] == 25 and ns["PUSH_TO_HF"] is False
    assert ns["THINK"] == "off"
    assert ns["HF_RESULTS_REPO"] == "tr-eval/results-v0.1"
    src = "\n".join(c.source for c in code)
    assert "REPO_URL.replace" not in src
    assert "http.https://github.com/.extraheader" in src
    for needle in ("tr-eval-run", "tr-eval-score", "parse_rate", "RUN_SECONDS", "upload_folder", "pip freeze",
                   "--allow-code-exec", ".[vllm,hf]"):
        assert needle in src, needle
    for c in code:
        compile(c.source, "cell", "exec")


def test_notebook_matches_builder():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_notebook", os.path.join(ROOT, "tools", "build_notebook.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    on_disk = nbformat.read(NB, as_version=4)
    assert [(c.cell_type, c.source, dict(c.metadata)) for c in on_disk.cells] == [
        (c.cell_type, c.source, dict(c.metadata)) for c in mod.nb.cells
    ]
    assert dict(on_disk.metadata) == dict(mod.nb.metadata)
