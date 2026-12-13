"""Pure-python document helpers shared by lm-eval task configs (tasks/utils.py) and the scorer."""
from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, List, Tuple

from .constants import LETTERS
from .normalize import parse_gsm8k_gold, parse_number

Doc = Dict[str, Any]


def as_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    return str(v).strip().lower() in {"true", "1", "yes"}


def maybe_json(v: Any) -> Any:
    if isinstance(v, str):
        s = v.strip()
        if s[:1] in ("[", "{"):
            try:
                return json.loads(s)
            except Exception:
                try:
                    return ast.literal_eval(s)
                except Exception:
                    return v
    return v


_CALC = re.compile(r"<<[^>]*>>")


def gsm8k_question(doc: Doc) -> str:
    return str(doc["question translated"]).strip()


def gsm8k_fewshot_answer(doc: Doc) -> str:
    """Turkish CoT answer with calculator annotations removed; ends with '#### N'."""
    return _CALC.sub("", str(doc["answer translated"])).strip()


def gsm8k_gold(doc: Doc) -> float:
    try:
        return parse_gsm8k_gold(doc["answer"])
    except Exception:
        v = parse_number(str(doc.get("gold_answer", "")).replace(",", ""))
        if v is None:
            raise ValueError("unparseable GSM8K gold")
        return v


def arc_choices(doc: Doc) -> Tuple[List[str], List[str]]:
    ch = maybe_json(doc.get("choices translated") or doc["choices"])
    return [str(t).strip() for t in ch["text"]], [str(l).strip() for l in ch["label"]]


def arc_gold_index(doc: Doc) -> int:
    """Maps answerKey via choices.label. Handles the 22 numeric keys ('1'-'4')."""
    texts, labels = arc_choices(doc)
    key = str(doc["answerKey"]).strip()
    if key in labels:
        return labels.index(key)
    if key.isdigit() and 1 <= int(key) <= len(texts):
        return int(key) - 1
    if key.upper() in LETTERS[: len(texts)]:
        return LETTERS.index(key.upper())
    raise ValueError(f"ARC answerKey {key!r} not in labels {labels}")


def arc_n_choices(doc: Doc) -> int:
    return len(arc_choices(doc)[0])


def belebele_choices(doc: Doc) -> List[str]:
    return [str(doc[f"mc_answer{i}"]).strip() for i in range(1, 5)]


def belebele_gold_index(doc: Doc) -> int:
    return int(str(doc["correct_answer_num"]).strip()) - 1


_BARE_MARK = re.compile(r"(?:^|(?<=\s))([A-E])\)")
_PAREN_MARK = re.compile(r"(?:^|(?<=\s))\(([A-E])\)")


def olympiad_keep(doc: Doc) -> bool:
    """has_choices ∧ has_answer ∧ ¬has_figure ∧ answer_letter ∈ {A..E} (spec §1)."""
    return (as_bool(doc.get("has_choices")) and as_bool(doc.get("has_answer"))
            and not as_bool(doc.get("has_figure"))
            and str(doc.get("answer_letter", "")).strip() in set(LETTERS))


def olympiad_letters(doc: Doc) -> List[str]:
    """Letters offered in choice_values ('A) ..\nB) ..'); falls back to A-E when unparseable."""
    raw = str(doc.get("choice_values") or "")
    gold = str(doc.get("answer_letter", "")).strip()
    for pat in (_BARE_MARK, _PAREN_MARK):
        seq: List[str] = []
        for m in pat.finditer(raw):
            if m.group(1) == LETTERS[len(seq)]:
                seq.append(m.group(1))
                if len(seq) == len(LETTERS):
                    break
        if len(seq) >= 2 and (not gold or gold in seq):
            return seq
    return list(LETTERS)


def olympiad_gold_index(doc: Doc) -> int:
    return olympiad_letters(doc).index(str(doc["answer_letter"]).strip())


def olympiad_question(doc: Doc) -> str:
    return str(doc.get("question_latex") or "").strip()


def xquad_context(doc: Doc) -> str:
    return str(doc["context"]).replace("\ufeff", "").strip()


def xquad_golds(doc: Doc) -> List[str]:
    ans = maybe_json(doc["answers"])
    return [str(t) for t in ans["text"]]


def bilmece_golds(doc: Doc) -> List[str]:
    """Primary gold is the full answer; '/'-separated alternatives are also accepted."""
    ans = str(doc["answer"]).strip()
    if ans == "RÜZG":                # cut off at 'Â' in the pinned dataset (2 riddles)
        ans = "RÜZGAR/RÜZGÂR"
    alts = [a.strip() for a in ans.split("/") if a.strip()]
    return [ans] + [a for a in alts if a != ans]


def mcq_view(task: str, doc: Doc) -> Tuple[List[str], List[str], int]:
    """Returns (display_texts, letters, gold_index) for MCQ tasks."""
    if task == "arc_tr":
        texts, _ = arc_choices(doc)
        return texts, list(LETTERS[: len(texts)]), arc_gold_index(doc)
    if task == "belebele_tr":
        texts = belebele_choices(doc)
        return texts, list(LETTERS[:4]), belebele_gold_index(doc)
    if task == "olympiad_tr":
        letters = olympiad_letters(doc)
        return letters, letters, olympiad_gold_index(doc)
    raise KeyError(task)


def format_options(texts: List[str], letters: List[str]) -> str:
    return "\n".join(f"{l}) {t}" for l, t in zip(letters, texts))
