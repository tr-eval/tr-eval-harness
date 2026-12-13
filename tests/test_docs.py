import pytest

from tr_eval import docs as D
from tr_eval.items import score_generation, score_loglik


def arc_doc(labels, key, n=None):
    texts = [f"şık{i}" for i in range(len(labels))]
    return {"question translated": "Soru?", "answerKey": key,
            "choices translated": {"text": texts, "label": labels}}


def test_arc_letter_and_numeric_keys():
    assert D.arc_gold_index(arc_doc(list("ABCD"), "C")) == 2
    assert D.arc_gold_index(arc_doc(["1", "2", "3", "4"], "3")) == 2      # numeric answerKey items (22)
    assert D.arc_gold_index(arc_doc(list("ABCD"), "2")) == 1              # numeric key, letter labels


def test_arc_choices_json_string():
    doc = {"answerKey": "B", "choices translated": '{"text":["a","b","c"],"label":["A","B","C"]}'}
    assert D.arc_choices(doc) == (["a", "b", "c"], ["A", "B", "C"])
    assert D.arc_gold_index(doc) == 1


@pytest.mark.parametrize("n", [3, 4, 5])
def test_arc_variable_choice_counts_chance(n):
    labels = list("ABCDE"[:n])
    doc = arc_doc(labels, labels[-1])
    it = score_generation("arc_tr", doc, "Cevap: " + labels[-1])
    assert it.score == 1.0 and it.n_choices == n and it.chance == pytest.approx(1 / n)
    it = score_loglik("arc_tr", doc, [-5.0] * (n - 1) + [-1.0])
    assert it.score == 1.0 and it.chance == pytest.approx(1 / n)


def test_arc_acc_norm_uses_char_length():
    doc = {"answerKey": "A", "choices translated": {"text": ["uzun bir doğru cevap", "kısa"], "label": ["A", "B"]}}
    it = score_loglik("arc_tr", doc, [-10.0, -4.0])
    assert it.score == 1.0            # acc_norm: -10/20 > -4/4
    assert it.extra["acc"] == 0.0     # raw acc picks B


def test_belebele():
    doc = {"flores_passage": "p", "question": "q", "mc_answer1": "a", "mc_answer2": "b",
           "mc_answer3": "c", "mc_answer4": "d", "correct_answer_num": "3"}
    assert D.belebele_gold_index(doc) == 2
    assert score_generation("belebele_tr", doc, "C").score == 1.0
    assert score_loglik("belebele_tr", doc, [-3, -2, -1, -4]).score == 1.0


def oly(**kw):
    base = {"has_choices": "true", "has_answer": "true", "has_figure": "false", "answer_letter": "B",
            "choice_values": "A) 1\nB) 2\nC) 3\nD) 4\nE) 5", "question_latex": "Soru"}
    base.update(kw)
    return base


def test_olympiad_filter():
    assert D.olympiad_keep(oly())
    assert D.olympiad_keep(oly(has_choices=True, has_answer=True, has_figure=False))
    assert not D.olympiad_keep(oly(has_figure="true"))
    assert not D.olympiad_keep(oly(has_choices="false"))
    assert not D.olympiad_keep(oly(answer_letter=""))
    assert not D.olympiad_keep(oly(answer_letter="F"))


def test_olympiad_letters():
    assert D.olympiad_letters(oly()) == list("ABCDE")
    assert D.olympiad_letters(oly(choice_values="A) x B) y C) z D) w")) == list("ABCD")
    assert D.olympiad_letters(oly(choice_values="A) Elektrik alanı (E)\nB) 2\nC) 3\nD) 4")) == list("ABCD")
    assert D.olympiad_letters(oly(choice_values="A) 1\nB) 2\nC) 3\nD) Elektrik alanı (E)")) == list("ABCD")
    assert D.olympiad_letters(oly(choice_values="garbled")) == list("ABCDE")
    assert D.olympiad_gold_index(oly()) == 1


def test_score_loglik_guards_empty_or_truncated_lls():
    doc = arc_doc(list("ABCD"), "B")
    for lls in ([], [-1.0]):
        it = score_loglik("arc_tr", doc, lls)
        assert it.score == 0.0 and not it.parse_ok and it.extra["acc"] == 0.0


def test_gsm8k_item_with_english_comma_gold():
    doc = {"question translated": "?", "answer": "...\n#### 2,125", "gold_answer": "2,125",
           "answer translated": "x <<1+1=2>>2\n#### 2,125"}
    assert D.gsm8k_gold(doc) == 2125
    for out in ("Cevap: 2.125", "Cevap: 2125", "Cevap: 2,125", "#### 2125"):
        assert score_generation("gsm8k_tr", doc, out).score == 1.0
    assert "<<" not in D.gsm8k_fewshot_answer(doc)
    it = score_generation("gsm8k_tr", doc, "bilemem")
    assert it.score == 0.0 and not it.parse_ok
    assert not score_generation("gsm8k_tr", doc, "Önce 5 elma, sonra 12 elma alır ve").parse_ok


def test_xquad_and_bilmece():
    x = {"context": "\ufeffc", "question": "q", "answers": {"text": ["308"], "answer_start": [1]}}
    it = score_generation("xquad_tr", x, "308\n")
    assert it.score == 1.0 and it.extra["exact_match"] == 1.0
    assert D.xquad_context(x) == "c"
    b = {"riddle": "r", "answer": "KAŞIK"}
    assert score_generation("bilmecebench_tr", b, "Cevap: kaşık").score == 1.0
    assert score_generation("bilmecebench_tr", b, "kasik").extra["ascii_exact_match"] == 1.0
    assert D.bilmece_golds({"answer": "SOĞAN / SARIMSAK"}) == ["SOĞAN / SARIMSAK", "SOĞAN", "SARIMSAK"]
