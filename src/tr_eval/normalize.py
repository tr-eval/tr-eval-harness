"""Turkish-aware normalization, independent of lm-eval (spec §7).

- Casefold: NFC -> 'İ'->'i', 'I'->'ı' -> .lower() -> drop residual U+0307.
- Punctuation: Unicode P* and S* categories removed (replaced by space).
- Numbers: English thousands commas ('2,125') vs Turkish decimals ('3,5') disambiguated.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Iterable, Optional, Sequence

_TR_UPPER = {ord("İ"): "i", ord("I"): "ı"}
_COMBINING_DOT = "\u0307"
_ASCII_FOLD = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u",
                             "â": "a", "î": "i", "û": "u"})
_WS = re.compile(r"\s+")
_TR_LETTER = "A-Za-zÇĞİÖŞÜçğıöşüÂÎÛâîû"
_STRIP_CHARS = "*\"'“”‘’«»\x60"


def tr_lower(text: Optional[str]) -> str:
    """Turkish-aware lowercase. Python's 'İ'.lower() yields 'i̇' (2 code points); we avoid that."""
    if text is None:
        return ""
    t = unicodedata.normalize("NFC", str(text))
    t = t.translate(_TR_UPPER).lower()
    return t.replace(_COMBINING_DOT, "")


def strip_punct(text: str) -> str:
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in "PS":
            out.append(" ")
        elif cat == "Cf":  # BOM, zero-width chars
            continue
        else:
            out.append(ch)
    return "".join(out)


def normalize_text(text: Optional[str]) -> str:
    """Casefold -> punctuation strip -> whitespace collapse."""
    return _WS.sub(" ", strip_punct(tr_lower(text))).strip()


def ascii_fold(text: Optional[str]) -> str:
    """Secondary metric normalization: ç→c, ğ→g, ı→i, ö→o, ş→s, ü→u (after normalize_text)."""
    return normalize_text(text).translate(_ASCII_FOLD)


_THINK_BLOCK = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.S | re.I)
_THINK_OPEN = re.compile(r"<think(?:ing)?>.*", re.S | re.I)


def strip_thinking(text: Optional[str]) -> str:
    """Remove reasoning blocks; if only a closing tag exists keep what follows it, and if a block
    never closes (output cut off while thinking) drop it: there is no answer in it."""
    if not text:
        return ""
    t = _THINK_BLOCK.sub("", str(text))
    m = list(re.finditer(r"</think(?:ing)?>", t, re.I))
    if m:
        t = t[m[-1].end():]
    return _THINK_OPEN.sub("", t).strip()


NUM_RE = re.compile(
    r"(?:(?<![0-9" + _TR_LETTER + r"])-)?"
    r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)*)"
)
_THOUSANDS = re.compile(r"[1-9]\d{0,2}(?:([.,])\d{3})(?:\1\d{3})*")


def parse_number(token: Optional[str]) -> Optional[float]:
    r"""Parse a numeric token with Turkish/English separator disambiguation (spec §7).

    Spaces/NBSP removed; if both '.' and ',' occur, the last one is the decimal separator;
    if only one kind occurs and the token matches ^[1-9]\d{0,2}([.,]\d{3})+$ it is a thousands
    separator ('2,125' -> 2125, '1.450.000' -> 1450000); otherwise a single separator is a decimal
    ('3,5' -> 3.5, '0,125' -> 0.125, '70,0' -> 70.0).
    """
    if token is None:
        return None
    t = re.sub(r"[ \u00a0\u202f]", "", str(token)).strip()
    neg = t.startswith("-")
    t = t.lstrip("-+")
    if not t or not re.fullmatch(r"[\d.,]+", t) or not t[0].isdigit() or not t[-1].isdigit():
        return None
    if "." in t and "," in t:
        dec = "." if t.rfind(".") > t.rfind(",") else ","
        th = "," if dec == "." else "."
        head, _, tail = t.rpartition(dec)
        if dec in head or not re.fullmatch(r"\d{1,3}(?:" + re.escape(th) + r"\d{3})*", head):
            return None
        t = head.replace(th, "") + "." + tail
    elif "." in t or "," in t:
        sep = "." if "." in t else ","
        if _THOUSANDS.fullmatch(t):
            t = t.replace(sep, "")
        elif t.count(sep) == 1:
            t = t.replace(sep, ".")
        else:
            return None
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if neg else v


_BOXED_NUM = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
_LINE_MARKERS = re.compile(
    r"####|(?:[Cc]evap|CEVAP|[Yy]an[ıi]t|YANIT|[Ss]onu[çc]|SONUÇ)\s*(?:\*\*)?\s*[:：=]"
)


def _marked_number(t: str) -> Optional[str]:
    """Last number inside/after the last answer marker. Parenthesized notes are ignored
    ('70 TL (2 gün için)' -> 70) unless they hold the only number."""
    cands = []
    for m in _BOXED_NUM.finditer(t):
        cands.append((m.start(), m.group(1)))
    for m in _LINE_MARKERS.finditer(t):
        head, _, rest = t[m.end():].partition("\n")
        region = head.strip()
        if not region and rest:
            for ln in rest.splitlines():
                if ln.strip():
                    region = ln.strip()
                    break
        cands.append((m.start(), region))
    for _, region in reversed(sorted(cands, key=lambda x: x[0])):
        nums = NUM_RE.findall(re.sub(r"\([^()]*\)", " ", region)) or NUM_RE.findall(region)
        if nums:
            return nums[-1]
    return None


def extract_answer_number(text: Optional[str]) -> Optional[float]:
    """GSM8K: the number after the last answer marker ('####', \\boxed{, 'Cevap:'); otherwise the
    last number in the whole output."""
    t = strip_thinking(text)
    marked = _marked_number(t)
    if marked is not None:
        return parse_number(marked)
    nums = NUM_RE.findall(t)
    return parse_number(nums[-1]) if nums else None


def has_explicit_number(text: Optional[str]) -> bool:
    """True if the output states its answer (marker + number, or nothing but a number). A number
    merely picked out of reasoning must not count as parsed, or cut-off output passes the gate."""
    t = strip_thinking(text)
    return _marked_number(t) is not None or NUM_RE.fullmatch(t.strip("*$. ")) is not None


def parse_gsm8k_gold(answer_field: str) -> float:
    """Gold from the source English 'answer' field ('#### 2,125'): commas are thousands."""
    tail = str(answer_field).split("####")[-1].strip()
    tail = tail.replace(",", "").replace(" ", "")
    return float(tail)


def numbers_equal(a: Optional[float], b: Optional[float], tol: float = 1e-6) -> bool:
    return a is not None and b is not None and abs(a - b) <= tol


_NOT_LETTER = r"(?![" + _TR_LETTER + r"0-9])"
_ANSWER_WORD = (r"(?:[Cc]evap|CEVAP|[Yy]an[ıi]t|YANIT|[Aa]nswer|[Dd]oğru\s+(?:şık|seçenek))"
                r"(?:[ \t]*(?:şıkkı|şık|seçeneği|is))?")
_LATEX_TEXT = r"\\(?:text|mathrm|textbf|mathbf)\{"
# One loop for all filler: adjacent \s* groups backtrack for minutes on runs of blank lines.
_LETTER = r"(?:" + _LATEX_TEXT + r"|\\\(|[*$({\s\"“\x60])*([A-Ea-e])" + _NOT_LETTER
# Strongest first; within a pattern the last match wins.
_STRONG_LETTER = [
    re.compile(_ANSWER_WORD + r"[\s*]*[:：=]" + _LETTER),                              # Cevap: B
    re.compile(r"\\boxed\{\s*(?:" + _LATEX_TEXT + r")?\s*\(?([A-E])\s*[)}]"),          # \boxed{B}, not \boxed{b^2}
]
_WEAK_LETTER = [
    re.compile(_ANSWER_WORD + _LETTER),                                                # Doğru cevap B'dir
    re.compile(r"(?:[Ss]eçenek|[Şş]ık(?:kı)?)\s*[:：=]?" + _LETTER),                    # şık B
]
_DENIED = re.compile(r"[^\n.,;]{0,30}(?:değil|olamaz|yanlış)")
_ANSWER_LINE = re.compile(_ANSWER_WORD + _NOT_LETTER + r"([^\n]*)")
_OPTION_LINE = re.compile(r"^\s*(?:\*\*)?\(?([A-E])(?:\)|\.|:|\*\*|\s*$)", re.M)
_STANDALONE = re.compile(r"(?<![" + _TR_LETTER + r"0-9])([A-E])" + _NOT_LETTER)


def letters_for(n: int) -> str:
    return "ABCDE"[: max(1, min(int(n), 5))]


def _stated_letter(t: str, valid: str) -> Optional[str]:
    """Letter of the last 'doğru cevap X' that is not denied ('cevap X değil')."""
    for m in reversed(list(_WEAK_LETTER[0].finditer(t))):
        if m.group(1).upper() in valid and not _DENIED.match(t, m.end()):
            return m.group(1).upper()
    return None


def extract_choice_letter(text: Optional[str], n_choices: int = 5, cut: bool = False) -> Optional[str]:
    """'Cevap: X' / '\\boxed{X}' (last in text) -> a first line that is just a letter, or a first paragraph
    'X) ...' when no other option starts a line and no other answer is stated later -> 'cevap X' -> 'şık X' ->
    the only letter on the last 'cevap' line -> the only option letter that starts a line -> the only letter in
    a one-line output. Ambiguous letters yield None. In an answer cut off at the token limit only the first four
    count: a letter in unfinished reasoning is not an answer."""
    t = strip_thinking(text)
    if not t:
        return None
    valid = letters_for(n_choices)
    strong = [(m.start(), m.group(1).upper()) for pat in _STRONG_LETTER for m in pat.finditer(t)
              if m.group(1).upper() in valid]
    if strong:
        return max(strong, key=lambda x: x[0])[1]
    # An answer given first wins over letters in the explanation after it ('C\n\nAçıklama: Şık A yanlış').
    head, _, rest = t.partition("\n")
    first = head.strip("*(). ")
    if len(first) == 1 and first in valid:
        return first
    found = set(_OPTION_LINE.findall(t))
    m = _OPTION_LINE.match(head)
    if m and m.group(1) in valid and len(found) == 1 and (not rest or not rest.split("\n", 1)[0].strip()):
        return _stated_letter(t, valid) or m.group(1)
    if cut:
        return _stated_letter(t, valid)
    for pat in _WEAK_LETTER:
        ms = [x.upper() for x in pat.findall(t) if x.upper() in valid]
        if ms:
            return ms[-1]
    for line in _ANSWER_LINE.findall(t)[-1:]:
        letters = set(_STANDALONE.findall(line))
        if len(letters) == 1 and letters <= set(valid):
            return letters.pop()
    if not found and "\n" not in t:
        found = set(_STANDALONE.findall(t))
    return found.pop() if len(found) == 1 and found <= set(valid) else None


_PREFIX = re.compile(
    r"^\s*(?:\*\*)?\s*(?:(?:[Dd]oğru|DOĞRU)\s+)?(?:[Cc]evap|CEVAP|[Yy]an[ıi]t|YANIT|[Aa]nswer)\s*(?:\*\*)?\s*[:：]\s*"
)
_SHORT_MARK = re.compile(r"(?<![" + _TR_LETTER + r"])(?:[Cc]evap|CEVAP|[Yy]an[ıi]t|YANIT|[Aa]nswer)[ \t*]*[:：]")

_NEXT_QUESTION = re.compile(r"^[ \t*#]*(?:Soru|Bilmece)[ \t*\d]*:", re.M)


def extract_short_answer(text: Optional[str]) -> str:
    """First non-empty line after the last 'Cevap:' that has text after it, or of the whole output if there is
    none; 'Cevap:' prefix and wrapping quotes/markdown removed. A line ending with ':' that has text below it
    ('Bağlamdaki bilgiye göre:') introduces the answer and is skipped. A next question the model made up is ignored."""
    t = strip_thinking(text)
    nxt = _NEXT_QUESTION.search(t)
    if nxt and t[:nxt.start()].strip(_STRIP_CHARS + " \t\r\n"):
        t = t[:nxt.start()]
    for m in reversed(list(_SHORT_MARK.finditer(t))):
        if t[m.end():].strip(_STRIP_CHARS + " \t\r\n"):
            t = t[m.end():]
            break
    intro = ""
    for line in t.split("\n"):
        line = line.strip()
        if not line:
            continue
        line = _PREFIX.sub("", line)
        line = line.strip().strip(_STRIP_CHARS).strip()
        line = re.sub(r"[.!。]+$", "", line).strip().strip(_STRIP_CHARS).strip()
        if line.endswith((":", "：")):
            intro = intro or line
        elif line:
            return line
    return intro


def exact_match(pred: str, golds: Iterable[str]) -> float:
    p = normalize_text(pred)
    return float(bool(p) and any(p == normalize_text(g) for g in golds))


def ascii_exact_match(pred: str, golds: Iterable[str]) -> float:
    p = ascii_fold(pred)
    return float(bool(p) and any(p == ascii_fold(g) for g in golds))


_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    ("sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz", "on"))}
_LARGER_NUMBERS = set("yirmi otuz kırk elli altmış yetmiş seksen doksan yüz bin milyon milyar trilyon".split())


def number_words_to_digits(text: Optional[str]) -> str:
    """normalize_text with sıfır..on written as digits, as the VQA metric does, so that '4' matches 'dört'. Parts
    of a larger number ('on bir') stay words, and so do a final 'altı'/'yedi', often 'under'/'ate' ('masanın altı')."""
    ws = normalize_text(text).split()
    out = list(ws)
    for i, w in enumerate(ws):
        part = (i > 0 and (ws[i - 1] in _NUMBER_WORDS or ws[i - 1] in _LARGER_NUMBERS)) or \
            (i + 1 < len(ws) and ws[i + 1] in _NUMBER_WORDS)
        if w in _NUMBER_WORDS and not part and not (w in ("altı", "yedi") and 0 < i == len(ws) - 1):
            out[i] = _NUMBER_WORDS[w]
    return " ".join(out)


def token_f1(pred: str, gold: str) -> float:
    pt, gt = normalize_text(pred).split(), normalize_text(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    p, r = same / len(pt), same / len(gt)
    return 2 * p * r / (p + r)


def max_f1(pred: str, golds: Sequence[str]) -> float:
    return max((token_f1(pred, g) for g in golds), default=0.0)
