"""Item-level scoring for every tr-eval v0.1 task (shared by lm-eval process_results and tr-eval-score)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

from . import docs as D
from .code_exec import extract_program, run_suite
from .constants import MCQ_TASKS
from .normalize import (ascii_exact_match, exact_match, extract_answer_number, extract_choice_letter,
                        extract_short_answer, has_explicit_number, max_f1, number_words_to_digits, numbers_equal)


@dataclass
class ItemScore:
    score: float            # primary metric in [0,1]; NaN = not scored (e.g. code not executed)
    parse_ok: bool
    extracted: Any
    gold: Any
    chance: float = 0.0     # 1/k_i for MCQ, 0 for generative tasks
    n_choices: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def correct(self) -> Optional[bool]:
        return None if math.isnan(self.score) else self.score >= 1.0


def score_generation(task: str, doc: Dict[str, Any], text: str, *, exec_code: bool = False,
                     timeout: float = 10.0, cut: bool = False) -> ItemScore:
    """cut: the answer was stopped by the token limit."""
    text = text or ""
    if task == "gsm8k_tr":
        pred = extract_answer_number(text)
        gold = D.gsm8k_gold(doc)
        return ItemScore(float(numbers_equal(pred, gold)),
                         pred is not None and has_explicit_number(text), pred, gold)
    if task in MCQ_TASKS:
        _, letters, gidx = D.mcq_view(task, doc)
        pred = extract_choice_letter(text, len(letters), cut)
        gold = letters[gidx]
        return ItemScore(float(pred == gold), pred is not None, pred, gold,
                         chance=1.0 / len(letters), n_choices=len(letters))
    if task == "xquad_tr":
        pred = extract_short_answer(text)
        golds = D.xquad_golds(doc)
        p, gs = number_words_to_digits(pred), [number_words_to_digits(g) for g in golds]
        # The better of the plain and the number-converted match, so converting never costs an answer points.
        return ItemScore(max(max_f1(pred, golds), max_f1(p, gs)), bool(pred), pred, golds,
                         extra={"exact_match": max(exact_match(pred, golds), exact_match(p, gs))})
    if task == "bilmecebench_tr":
        pred = extract_short_answer(text)
        golds = D.bilmece_golds(doc)
        return ItemScore(exact_match(pred, golds), bool(pred), pred, golds,
                         extra={"ascii_exact_match": ascii_exact_match(pred, golds)})
    if task == "humanevalplus_tr":
        program, ok = extract_program(text, str(doc["prompt"]), str(doc["entry_point"]))
        if not exec_code:
            return ItemScore(float("nan"), ok, program, None, extra={"executed": False})
        base = run_suite(program, doc, "base", timeout) if ok else {"passed": False, "error": "syntax"}
        plus = run_suite(program, doc, "plus", timeout) if ok and base.get("passed") else \
            {"passed": False, "error": "skipped (base failed)"}
        return ItemScore(float(bool(base.get("passed")) and bool(plus.get("passed"))), ok, program, None,
                         extra={"executed": True, "pass_base": float(bool(base.get("passed"))),
                                "base_error": base.get("error"), "plus_error": plus.get("error")})
    raise KeyError(f"unknown task {task!r}")


def score_loglik(task: str, doc: Dict[str, Any], lls: Sequence[float],
                 choice_strings: Optional[Sequence[str]] = None) -> ItemScore:
    """Base-track MCQ: argmax loglikelihood. ARC headline = acc_norm (char-length normalized,
    as in lm-eval). Belebele / Olympiad score letters, so acc == acc_norm."""
    texts, letters, gidx = D.mcq_view(task, doc)
    k = len(letters)
    lls = [float(x) for x in lls][:k]
    if len(lls) < k:
        return ItemScore(0.0, False, None, letters[gidx], chance=1.0 / k, n_choices=k,
                         extra={"acc": 0.0} if task == "arc_tr" else {})
    if task == "arc_tr":
        strings = list(choice_strings) if choice_strings and len(choice_strings) >= k else texts
        normed = [ll / max(1, len(s)) for ll, s in zip(lls, strings)]
        pred_norm = max(range(len(normed)), key=normed.__getitem__)
        pred_raw = max(range(len(lls)), key=lls.__getitem__)
        return ItemScore(float(pred_norm == gidx), True, letters[pred_norm], letters[gidx],
                         chance=1.0 / k, n_choices=k, extra={"acc": float(pred_raw == gidx)})
    pred = max(range(len(lls)), key=lls.__getitem__)
    return ItemScore(float(pred == gidx), True, letters[pred], letters[gidx], chance=1.0 / k, n_choices=k)
