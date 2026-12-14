import time

import pytest

from tr_eval.items import score_generation
from tr_eval.normalize import (ascii_exact_match, ascii_fold, exact_match, extract_answer_number,
                               extract_choice_letter, extract_short_answer, has_explicit_number, max_f1, normalize_text, number_words_to_digits,
                               parse_gsm8k_gold, parse_number, strip_thinking, tr_lower)


@pytest.mark.parametrize("src,exp", [
    ("İSTANBUL", "istanbul"), ("IŞIK", "ışık"), ("ISPARTA", "ısparta"), ("İzmir", "izmir"),
    ("ılık", "ılık"), ("KAŞIK", "kaşık"), ("I\u0307", "i"), ("ÇĞÖŞÜ", "çğöşü"),
])
def test_tr_lower(src, exp):
    assert tr_lower(src) == exp


def test_python_lower_is_wrong_for_turkish():
    assert "İ".lower() != "i" and tr_lower("İ") == "i"
    assert "\u0307" not in tr_lower("İSTANBUL")


def test_normalize_text_punct_ws():
    assert normalize_text("  “KAŞIK!”  ") == "kaşık"
    assert normalize_text("\ufeffİstanbul'da,   bugün...") == "istanbul da bugün"
    assert normalize_text("a+b=c") == "a b c"  # Unicode S* symbols removed too


def test_ascii_fold():
    assert ascii_fold("Işık Çiğ Ötüş") == "isik cig otus"


def test_exact_match_turkish_casefold():
    assert exact_match("kaşık", ["KAŞIK"]) == 1.0
    assert exact_match("ISIK", ["ışık"]) == 0.0           # strict: dotless mismatch
    assert ascii_exact_match("isik", ["IŞIK"]) == 1.0      # secondary ASCII-fold metric
    assert exact_match("", ["x"]) == 0.0


@pytest.mark.parametrize("tok,exp", [
    ("2,125", 2125), ("114,200", 114200), ("1,450,000", 1450000),       # English thousands (14 GSM8K golds)
    ("2.125", 2125), ("1.450.000", 1450000),                             # Turkish thousands
    ("3,5", 3.5), ("0,125", 0.125), ("70,0", 70.0), ("12,50", 12.5),     # Turkish decimals
    ("1.5", 1.5), ("1.234,56", 1234.56), ("1,234.56", 1234.56),
    ("1 000", 1000), ("1\u00a0250", 1250), ("-18", -18), ("42", 42),
])
def test_parse_number(tok, exp):
    assert parse_number(tok) == pytest.approx(exp)


@pytest.mark.parametrize("tok", ["", "abc", "1,2,3", ",5", "1.2.3,4.5"])
def test_parse_number_rejects(tok):
    assert parse_number(tok) is None


def test_gsm8k_gold_english_commas():
    assert parse_gsm8k_gold("... toplam\n#### 2,125") == 2125
    assert parse_gsm8k_gold("#### 70") == 70


@pytest.mark.parametrize("text,exp", [
    ("Toplam 40+30=70 altın.\n#### 70", 70),
    ("Adım adım... 2.125 TL eder.\nCevap: 2.125", 2125),
    ("Cevap: 2,125 dolar", 2125),
    ("Cevap: 3,5 saat", 3.5),
    ("Cevap: 70.", 70),
    ("<think>belki 12</think>Sonuç: 18", 18),
    ("Önce 5, sonra 3-4 elma; toplam 9", 9),
    ("\\boxed{1,450,000}", 1450000),
    ("Cevap: 70 TL (2 gün için)", 70),
    ("Cevap: 3 günde 70 TL", 70),
    ("Cevap: \\(70\\)", 70),
    ("Sonuç \\boxed{42} olup sağlaması 21*2 işlemdir.", 42),
    ("Ara kutu \\boxed{10}\nCevap: 42", 42),
    ("Cevap: \\boxed{42} (sağlaması 2*21)", 42),
])
def test_extract_answer_number(text, exp):
    assert extract_answer_number(text) == pytest.approx(exp)


def test_extract_answer_number_none():
    assert extract_answer_number("Bilmiyorum.") is None
    assert extract_answer_number("") is None
    assert extract_answer_number("<think>5 ile 6 toplanır") is None


@pytest.mark.parametrize("text,exp", [
    ("Cevap: 70 TL", True), ("#### 2,125", True), ("**70**", True), ("70.", True),
    ("Önce 5 elma, sonra 12 elma alır ve", False), ("<think>5 ile 6", False), ("bilemem", False),
])
def test_has_explicit_number(text, exp):
    assert has_explicit_number(text) is exp


@pytest.mark.parametrize("text,k,exp", [
    ("Cevap: B", 4, "B"), ("Doğru cevap: (C)", 4, "C"), ("**Cevap: D**", 5, "D"),
    ("B) Göz rengi", 4, "B"), ("A", 4, "A"), ("cevap: c", 4, "C"),
    ("Önce A'yı eledim... Cevap: E", 5, "E"),
    ("Cevap: E", 4, None),             # E invalid for a 4-choice item
    ("<think>A mı?</think>Cevap: B", 4, "B"),
    ("Bilmiyorum", 4, None),
    ("Bir A noktası alalım.\n\nCevap: $B$", 5, "B"),
    ("A noktasından başlayalım...\nCevap: \\boxed{C}", 5, "C"),
    ("A noktası...\n\\[\\boxed{\\text{D}}\\]", 5, "D"),
    ("Cevap: B\nÇünkü şık A yanlıştır.", 5, "B"),
    ("Doğru cevap B'dir.", 4, "B"), ("Doğru şık: C", 4, "C"), ("B şıkkı", 4, "B"), ("B Göz rengi", 4, "B"),
    ("A ve B cisimleri için enerji korunur, devam edersek", 5, None),   # cut-off reasoning
    ("A noktasını alalım.\nBuradan hız", 5, None),
    ("A) yanlış, çünkü\nB) doğru olabilir", 5, None),
    ("<think>A seçeneğine bakalım, sonra", 5, None),
    ("Cevap: D) \\boxed{b^2}", 5, "D"), ("Cevap: D\n$$\\boxed{a+b}$$", 5, "D"),   # boxed formulas
    ("Enerji \\boxed{E = mc^2} olur.\nBuradan", 5, None), ("\\boxed{B) 12}", 5, "B"),
    ("Hesaplayalım.\nDoğru cevap şudur: B", 5, "B"), ("Adımlar.\nCevap: 12 (C)", 5, "C"),
    ("Cevap: Göz rengi (B)\nAçıklama: kalıtsaldır", 4, "B"), ("B\n\nA) yanlış", 4, "B"),
    ("Soruyu cevaplayalım: A noktası\nBuradan", 5, None),
    ("C\n\n**Açıklama:** Şık A yanlıştır.", 4, "C"), ("**B**\n\nAçıklama: seçenek D metinde yok.", 4, "B"),
    ("D) Polimorfik\n\nAçıklama: Şık A yanlıştır.", 4, "D"), ("C\nÇünkü doğru cevap A olamaz.", 4, "C"),
    ("A) yanlış.\n\nB) yanlış.\n\nDoğru şık C", 4, "C"), ("A\nCevap: B", 4, "B"),
    ("A) seçeneği yanlıştır, metinde geçmiyor.\n\nDoğru cevap C'dir.", 4, "C"), ("A) yanlıştır.\n\nBu nedenle doğru şık C.", 4, "C"),
    ("D) Polimorfik\n\nDoğru cevap A olamaz.", 4, "D"),
    ("İlk bakışta cevap: A gibi görünse de yanlıştır.\nSonuç: \\boxed{C}", 5, "C"),
])
def test_extract_choice_letter(text, k, exp):
    assert extract_choice_letter(text, k) == exp


def test_extract_choice_letter_is_fast_on_blank_lines():
    start = time.perf_counter()
    assert extract_choice_letter("Cevap" + "\n" * 3000 + "son", 5) is None
    assert time.perf_counter() - start < 5      # used to take minutes (regex backtracking)


@pytest.mark.parametrize("text,exp", [
    ("Adımlar.\nCevap: E) 37\n\nNot: ancak", "E"), ("B", "B"), ("C) Su\n\nAçıklama: çünkü", "C"),
    ("Adımlar.\nBuna göre doğru cevap A) 10 olarak", "A"), ("Adımlar.\nDoğru seçenek E'dir:\nçünkü", "E"),
    ('Adımlar.\nDoğru cevap "A) Sonsuz"', "A"), ("Adımlar.\nDoğru cevap `E) Hiçbiri` değildir. Programın", None),
    ("Adımlar.\nHer harf için 4 seçenek (C, O, L, U)", None), ("Adımlar.\nSeçenek E: 11.6 kg", None),
])
def test_cut_off_answer_needs_a_stated_letter(text, exp):
    assert extract_choice_letter(text, 5, cut=True) == exp


def test_short_answer_and_f1():
    assert extract_short_answer("Cevap: Kaşık.\nAçıklama...") == "Kaşık"
    assert extract_short_answer("Doğru cevap: Kaşık.") == "Kaşık"
    assert extract_short_answer("\n\n**\"308\"**") == "308"
    # an explicit answer after an explanation wins over the first line
    assert extract_short_answer("Bağlama göre lider Kawann Short'tur.\n**Cevap:** Kawann Short") == "Kawann Short"
    assert extract_short_answer("Bağlamda 24 geçer.\nBu nedenle cevap: **24**.") == "24"
    assert extract_short_answer("Cevap: 5 mi?\nHayır.\nCevap:\n4") == "4"
    assert extract_short_answer("Kaşık\nCevap:") == "Kaşık"              # nothing after the marker
    assert extract_short_answer("Cevap: **") == extract_short_answer("Cevap:") == ""
    # a next question made up by the model is not the answer
    assert extract_short_answer("Ankara\n\nSoru: Fransa'nın başkenti?\nCevap: Paris") == "Ankara"
    assert extract_short_answer("Cevap: kar\n**Bilmece 2:** x\nCevap: buz") == "kar"
    assert extract_short_answer("Soru: Başkent?\nCevap: Ankara") == "Ankara"
    assert extract_short_answer("<think>Cevap: 3</think>Kaşık") == "Kaşık"
    # a line that only introduces the answer is skipped, unless nothing follows it
    assert extract_short_answer("Bağlamdaki bilgiye göre:\n**17.786.419**") == "17.786.419"
    assert extract_short_answer("**Bağlama göre:**\n\nŞunlardır:\n* Kaşık\n* Çatal") == "Kaşık"
    assert extract_short_answer("Cevap: Bağlama göre:\n4") == "4"
    assert extract_short_answer("Oran 3:") == extract_short_answer("Oran 3:\n**") == "Oran 3:"
    assert extract_short_answer("Oran 3:1\nAçıklama") == "Oran 3:1"
    assert max_f1("308 sayı", ["308"]) == pytest.approx(2 / 3)
    assert max_f1("İSTANBUL", ["istanbul", "x"]) == 1.0


def test_number_words_match_digits_in_xquad_only():
    assert number_words_to_digits("Dört kişi, ON gün") == "4 kişi 10 gün" and number_words_to_digits("onlar") == "onlar"
    for same in ("masanın altı", "on bir", "on bir kişi", "yüz dört kişi", "yirmi beş", "yemek yedi"):
        assert number_words_to_digits(same) == same
    assert number_words_to_digits("on milyon") == "10 milyon" and number_words_to_digits("beş ila on") == "5 ila 10"
    assert score_generation("xquad_tr", {"answers": {"text": ["üçte iki"]}}, "Üçte iki.").score == 1.0
    assert score_generation("xquad_tr", {"answers": {"text": ["yüz dört"]}}, "dört").score == pytest.approx(2 / 3)   # as plain F1
    xq = {"answers": {"text": ["dört"]}}
    for text in ("4", "dört", "Cevap: 4."):
        it = score_generation("xquad_tr", xq, text)
        assert it.score == it.extra["exact_match"] == 1.0
    assert score_generation("xquad_tr", xq, "5").score == 0.0
    assert score_generation("bilmecebench_tr", {"answer": "BİR"}, "1").score == 0.0


def test_truncated_bilmece_gold():
    for text in ("Rüzgar", "rüzgâr"):
        assert score_generation("bilmecebench_tr", {"answer": "RÜZG"}, text).score == 1.0
    assert score_generation("bilmecebench_tr", {"answer": "RÜZG"}, "rüzg").score == 0.0


def test_strip_thinking():
    assert strip_thinking("<think>uzun</think> Cevap: A") == "Cevap: A"
    assert strip_thinking("yarım düşünce</think>B") == "B"
    assert strip_thinking("<think>kesilmiş düşünce") == ""
