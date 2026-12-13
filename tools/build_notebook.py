"""Builds notebooks/colab_smoke_test.ipynb (run: python tools/build_notebook.py)."""
import os

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

cells = [
    new_markdown_cell(
        "# tr-eval v0.1 — Colab smoke test\n\n"
        "Google AI Ultra Colab · **A100 80GB** (önerilen) veya H100 80GB · Runtime → Change runtime type → GPU.\n\n"
        "1. Colab **Secrets**'a ekle: HF_TOKEN (gated modeller ve isteğe bağlı HF push için) ve GH_TOKEN "
        "(repo private olduğu için; fine-grained, tr-eval/tr-eval-harness'e read-only Contents yetkisi yeterli).\n"
        "2. Aşağıdaki parametreleri ayarla, **Runtime → Run all**.\n\n"
        "Smoke test (LIMIT=25) her (alt) görevden 25 item koşar; Olimpiyat 5 alt-görev olduğu için 125 item. "
        "Smoke sonuçları skor değildir, yalnızca pipeline sağlığını (parse_rate, süre) gösterir.\n\n"
        "https://tr-eval.org · contact@tr-eval.org"),
    new_code_cell(
        "# @title Parametreler / Parameters\n"
        "MODEL_ID = \"Qwen/Qwen3-8B-Base\"   # alternatif: \"BILGEM-AI/Bilge-9B-base\" (gated: auto, önce HF'de erişim iste)\n"
        "TRACK = \"base\"                    # \"base\" | \"instruct\"\n"
        "REVISION = None                    # yayınlanacak koşular için model commit SHA'sı\n"
        "LIMIT = 25                         # smoke test; tam koşu için None\n"
        "THINK = \"off\"                      # instruct varsayılanı: \"off\" (\"on\" düşünmeyi açar, \"auto\" şablon varsayılanını bırakır)\n"
        "PUSH_TO_HF = False                 # True -> tr-eval/results-v0.1 (private dataset olarak oluşturulur)\n"
        "HF_RESULTS_REPO = \"tr-eval/results-v0.1\"\n"
        "REPO_URL = \"https://github.com/tr-eval/tr-eval-harness.git\"\n"
        "REPO_REF = \"main\"\n"
        "GPU_MEMORY_UTILIZATION = 0.90\n"
        "MAX_MODEL_LEN = 8192\n"
        "BOOTSTRAP = 1000\n",
        metadata={"tags": ["parameters"]}),
    new_code_cell(
        "import json, os, subprocess, sys, time\n"
        "T0 = time.time()\n\n"
        "def sh(cmd, check=True):\n"
        "    print('$', ' '.join(cmd) if isinstance(cmd, list) else cmd, flush=True)\n"
        "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,\n"
        "                         shell=isinstance(cmd, str))\n"
        "    for line in p.stdout:\n"
        "        print(line, end='')\n"
        "    rc = p.wait()\n"
        "    if check and rc != 0:\n"
        "        raise RuntimeError(f'command failed with exit code {rc}')\n"
        "    return rc\n\n"
        "sh(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv'], check=False)\n"
        "try:\n"
        "    from google.colab import userdata\n"
        "    for k in ('HF_TOKEN', 'GH_TOKEN'):\n"
        "        try:\n"
        "            v = userdata.get(k)\n"
        "            if v:\n"
        "                os.environ[k] = v\n"
        "        except Exception:\n"
        "            pass\n"
        "except ImportError:\n"
        "    pass\n"
        "print('HF_TOKEN:', bool(os.environ.get('HF_TOKEN')), '| GH_TOKEN:', bool(os.environ.get('GH_TOKEN')))\n"),
    new_code_cell(
        "# Clone (private repo -> GH_TOKEN via extraheader so it is not persisted in .git/config)\n"
        "if not os.path.isdir('tr-eval-harness'):\n"
        "    import base64\n"
        "    git_cmd = ['git']\n"
        "    if os.environ.get('GH_TOKEN'):\n"
        "        basic = base64.b64encode(('x-access-token:' + os.environ['GH_TOKEN']).encode()).decode()\n"
        "        git_cmd += ['-c', 'http.https://github.com/.extraheader=AUTHORIZATION: basic ' + basic]\n"
        "    subprocess.run(git_cmd + ['clone', '--depth', '1', '--branch', REPO_REF, REPO_URL, 'tr-eval-harness'], check=True)\n"
        "os.environ.pop('GH_TOKEN', None)\n"
        "os.chdir('tr-eval-harness')\n"
        "sh([sys.executable, '-m', 'pip', 'install', '-q', '-e', '.[vllm,hf]'])\n"
        "sh(['tr-eval-run', '--help'], check=False)\n"),
    new_code_cell(
        "slug = MODEL_ID.replace('/', '__')\n"
        "RUN_DIR = f'out/{slug}/{TRACK}' + ('_smoke' if LIMIT else '')\n"
        "os.makedirs(RUN_DIR, exist_ok=True)\n"
        "sh(f'{sys.executable} -m pip freeze > {RUN_DIR}/requirements.lock.colab.txt')\n"
        "cmd = ['tr-eval-run', '--model-id', MODEL_ID, '--track', TRACK, '--output-dir', RUN_DIR,\n"
        "       '--gpu-memory-utilization', str(GPU_MEMORY_UTILIZATION), '--max-model-len', str(MAX_MODEL_LEN),\n"
        "       '--think', THINK]\n"
        "if REVISION:\n"
        "    cmd += ['--revision', REVISION]\n"
        "if LIMIT:\n"
        "    cmd += ['--limit', str(LIMIT)]\n"
        "t = time.time()\n"
        "sh(cmd)\n"
        "RUN_SECONDS = time.time() - t\n"
        "print(f'lm-eval wall-clock: {RUN_SECONDS/60:.1f} min')\n"),
    new_code_cell(
        "# Independent scorer: Turkish normalization, parse_rate gate, chance-normalized macro, bootstrap CI\n"
        "sh(['tr-eval-score', '--samples-dir', RUN_DIR, '--out-dir', RUN_DIR + '/scored', '--model-id', MODEL_ID,\n"
        "    '--track', TRACK, '--allow-code-exec', '--bootstrap', str(BOOTSTRAP), '--seed', '42'])\n"),
    new_code_cell(
        "import pandas as pd\n"
        "S = json.load(open(RUN_DIR + '/scored/summary.json'))\n"
        "df = pd.DataFrame([{'task': k, 'n': v['n'], 'metric': v['metric'], 'score': v.get('score'),\n"
        "                    'score_norm': v.get('score_norm'), 'ci95': v.get('ci95'), 'parse_rate': v['parse_rate'],\n"
        "                    'gate': v['parse_gate']} for k, v in S['tasks'].items()])\n"
        "display(df)\n"
        "print('TR-Eval:', S['tr_eval_score'], '| raw:', S['tr_eval_score_raw'], '| CI95:', S['ci95'])\n"
        "print('complete:', S['complete'], '| valid:', S['valid'], '| format failures:', S['format_failures'],\n"
        "      '| token/loop limit:', S['limit_failures'])\n"
        "print(f'wall-clock: lm-eval {RUN_SECONDS/60:.1f} min, notebook total {(time.time()-T0)/60:.1f} min')\n"
        "if S['format_failures'] or S['limit_failures']:\n"
        "    print('!! score withheld (see the gate column) -> inspect predictions.parquet raw_output before trusting any score')\n"),
    new_code_cell(
        "# Optional: upload to HF (smoke runs go under smoke/, full runs under runs/)\n"
        "if PUSH_TO_HF:\n"
        "    from huggingface_hub import HfApi\n"
        "    api = HfApi(token=os.environ.get('HF_TOKEN'))\n"
        "    api.create_repo(HF_RESULTS_REPO, repo_type='dataset', private=True, exist_ok=True)\n"
        "    prefix = 'smoke' if LIMIT else 'runs'\n"
        "    path = f\"{prefix}/{slug}/{TRACK}/{S['run_id']}\"\n"
        "    api.upload_folder(folder_path=RUN_DIR, repo_id=HF_RESULTS_REPO, repo_type='dataset', path_in_repo=path,\n"
        "                      commit_message=f'tr-eval v0.1 {MODEL_ID} {TRACK} {S[\"run_id\"]}')\n"
        "    print('uploaded ->', f'https://huggingface.co/datasets/{HF_RESULTS_REPO}/tree/main/{path}')\n"
        "else:\n"
        "    print('PUSH_TO_HF=False -> skipped')\n"),
]

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"},
})

if __name__ == "__main__":
    nbformat.validate(nb)
    os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
    path = os.path.join(ROOT, "notebooks", "colab_smoke_test.ipynb")
    with open(path, "w", encoding="utf-8") as fh:
        nbformat.write(nb, fh)
    print("wrote", path)
