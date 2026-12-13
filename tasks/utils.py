"""lm-eval hooks for tr-eval v0.1 (referenced from YAML via !function utils.<name>).

All parsing/scoring logic lives in the tr_eval package so lm-eval metrics and tr-eval-score agree.
"""
import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tr_eval import docs as D  # noqa: E402
from tr_eval.constants import DATASETS, LETTERS  # noqa: E402
from tr_eval.items import score_generation  # noqa: E402

FENCE = "\x60" * 3
IMAGE_COLS = ("question_image", "solution_image")


def _load(key, split=None):
    import datasets

    cfg = DATASETS[key]
    return datasets.load_dataset(cfg["path"], cfg["name"], split=split or cfg["split"], revision=cfg["revision"])


def _drop_head(dataset, n):
    return dataset.select(range(n, len(dataset)))


def _head(dataset, n):
    return [dict(dataset[i]) for i in range(n)]


def _gen_results(task, metric_name, secondary=()):
    def _pr(doc, results):
        it = score_generation(task, doc, results[0] if results else "")
        out = {metric_name: it.score, "parse_rate": float(it.parse_ok)}
        for k in secondary:
            out[k] = float(it.extra.get(k, 0.0))
        return out
    return _pr


# ----------------------------------------------------------------------------- GSM8K-TR
def gsm8k_base_text(doc):
    return "Soru: " + D.gsm8k_question(doc) + "\nCevap:"


def gsm8k_base_target(doc):
    return D.gsm8k_fewshot_answer(doc)


def gsm8k_instruct_text(doc):
    return ("Aşağıdaki matematik problemini adım adım çöz. Son satıra yalnızca 'Cevap: <sayı>' yaz.\n\n"
            "Soru: " + D.gsm8k_question(doc))


gsm8k_process_results = _gen_results("gsm8k_tr", "exact_match")


# ----------------------------------------------------------------------------- ARC-TR
ARC_POOL = DATASETS["arc_tr"]["fewshot_pool"]


def arc_process_docs(dataset):
    return _drop_head(dataset, ARC_POOL)


def arc_fewshot_samples():
    return _head(_load("arc_tr"), ARC_POOL)


def arc_base_text(doc):
    return "Soru: " + str(doc["question translated"]).strip() + "\nCevap:"


def arc_choices_text(doc):
    return D.arc_choices(doc)[0]


def arc_target(doc):
    return D.arc_gold_index(doc)


def _mcq_instruct_text(task, preamble, question):
    def _f(doc):
        texts, letters, _ = D.mcq_view(task, doc)
        return (preamble(doc) + "Soru: " + question(doc) + "\n" + D.format_options(texts, letters)
                + "\n\nYalnızca doğru şıkkın harfini yaz.\nCevap:")
    return _f


arc_instruct_text = _mcq_instruct_text("arc_tr", lambda d: "", lambda d: str(d["question translated"]).strip())
arc_instruct_process_results = _gen_results("arc_tr", "acc")


# ----------------------------------------------------------------------------- Belebele (0-shot)
def _belebele_block(doc):
    return ("Metin: " + str(doc["flores_passage"]).strip() + "\nSoru: " + str(doc["question"]).strip() + "\n"
            + D.format_options(D.belebele_choices(doc), list(LETTERS[:4])))


def belebele_base_text(doc):
    return _belebele_block(doc) + "\nCevap:"


def belebele_target(doc):
    return D.belebele_gold_index(doc)


def belebele_instruct_text(doc):
    return ("Metni oku ve soruyu yanıtla.\n\n" + _belebele_block(doc)
            + "\n\nYalnızca doğru şıkkın harfini yaz.\nCevap:")


belebele_instruct_process_results = _gen_results("belebele_tr", "acc")


# ----------------------------------------------------------------------------- Olympiad (text-only MCQ)
OLY_POOL = DATASETS["olympiad_tr"]["fewshot_per_split"]


def _oly_filtered(dataset):
    drop = [c for c in IMAGE_COLS if c in dataset.column_names]
    if drop:
        dataset = dataset.remove_columns(drop)
    return dataset.filter(D.olympiad_keep)


def _oly_block(doc):
    return "Soru: " + D.olympiad_question(doc) + "\n" + str(doc.get("choice_values") or "").strip()


def olympiad_base_text(doc):
    return _oly_block(doc) + "\nCevap:"


def olympiad_choices(doc):
    return D.olympiad_letters(doc)


def olympiad_target(doc):
    return D.olympiad_gold_index(doc)


def olympiad_instruct_text(doc):
    return ("Aşağıdaki bilim olimpiyatı sorusunu adım adım çöz. Son satıra yalnızca 'Cevap: X' yaz "
            "(X şıklardan biri).\n\n" + _oly_block(doc))


olympiad_instruct_process_results = _gen_results("olympiad_tr", "acc")


def _make_oly(split):
    def process_docs(dataset):
        return _drop_head(_oly_filtered(dataset), OLY_POOL)

    def fewshot():
        return _head(_oly_filtered(_load("olympiad_tr", split)), OLY_POOL)
    return process_docs, fewshot


for _s in DATASETS["olympiad_tr"]["splits"]:
    globals()["olympiad_process_docs_" + _s], globals()["olympiad_fewshot_" + _s] = _make_oly(_s)


# ----------------------------------------------------------------------------- XQuAD-TR
XQ_POOL = DATASETS["xquad_tr"]["fewshot_pool"]


def xquad_process_docs(dataset):
    return _drop_head(dataset, XQ_POOL)


def xquad_fewshot_samples():
    return _head(_load("xquad_tr"), XQ_POOL)


def xquad_base_text(doc):
    return "Bağlam: " + D.xquad_context(doc) + "\nSoru: " + str(doc["question"]).strip() + "\nCevap:"


def xquad_target(doc):
    return D.xquad_golds(doc)[0]


def xquad_instruct_text(doc):
    return ("Aşağıdaki bağlamı oku ve soruyu yalnızca bağlamdan alınmış kısa bir ifadeyle yanıtla.\n\n"
            + xquad_base_text(doc))


xquad_process_results = _gen_results("xquad_tr", "f1", ("exact_match",))


# ----------------------------------------------------------------------------- HumanEval+-TR
def he_base_text(doc):
    return str(doc["prompt"])


def he_instruct_text(doc):
    return ("Aşağıdaki Python fonksiyonunu tamamla. Fonksiyonun tamamını tek bir " + FENCE
            + "python kod bloğu içinde ver.\n\n" + FENCE + "python\n" + str(doc["prompt"]).rstrip() + "\n" + FENCE)


def he_process_results(doc, results):
    # Code is executed by tr-eval-score (--allow-code-exec), not inside lm-eval.
    it = score_generation("humanevalplus_tr", doc, results[0] if results else "", exec_code=False)
    return {"parse_rate": float(it.parse_ok)}


# ----------------------------------------------------------------------------- BilmeceBench
BIL_POOL = DATASETS["bilmecebench_tr"]["fewshot_pool"]


def bilmece_process_docs(dataset):
    return _drop_head(dataset, BIL_POOL)


def bilmece_fewshot_samples():
    return _head(_load("bilmecebench_tr"), BIL_POOL)


def bilmece_base_text(doc):
    return "Bilmece: " + str(doc["riddle"]).strip() + "\nCevap:"


def bilmece_target(doc):
    return str(doc["answer"]).strip()


def bilmece_instruct_text(doc):
    return "Aşağıdaki Türkçe bilmecenin cevabını tek kelimeyle ver.\n\n" + bilmece_base_text(doc)


bilmece_process_results = _gen_results("bilmecebench_tr", "exact_match", ("ascii_exact_match",))
