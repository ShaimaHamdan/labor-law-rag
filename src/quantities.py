"""Conservative Arabic quantity matching. Keep legal text and citations verbatim."""

import re
from .retriever import clean


def _aliases(groups):
    return {word: key for key, words in groups.items() for word in words.split()}


SMALL = _aliases(
    {
        1: "واحد واحده واحدا احد احدي",
        2: "اثنان اثنين اثنا اثني اثنتان اثنتين اثنتا اثنتي",
        3: "ثلاث ثلاثه",
        4: "اربع اربعه",
        5: "خمس خمسه",
        6: "ست سته",
        7: "سبع سبعه",
        8: "ثمان ثماني ثمانيه",
        9: "تسع تسعه",
        10: "عشر عشره",
    }
)
TENS = _aliases(
    {
        20: "عشرون عشرين",
        30: "ثلاثون ثلاثين",
        40: "اربعون اربعين",
        50: "خمسون خمسين",
        60: "ستون ستين",
        70: "سبعون سبعين",
        80: "ثمانون ثمانين",
        90: "تسعون تسعين",
    }
)
UNITS = _aliases(
    {
        "day": "يوم يوما ايام",
        "week": "اسبوع اسبوعا اسابيع",
        "month": "شهر شهرا اشهر شهور",
        "year": "سنه سنوات عام عاما اعوام",
        "hour": "ساعه ساعات",
        "minute": "دقيقه دقائق",
        "currency": "ريال ريالا ريالات",
        "percent": "% ٪",
    }
)
DUAL = _aliases(
    {
        "day": "يومين يومان",
        "week": "اسبوعين اسبوعان",
        "month": "شهرين شهران",
        "year": "سنتين سنتان عامين عامان",
        "hour": "ساعتين ساعتان",
        "minute": "دقيقتين دقيقتان",
    }
)
TOKEN = re.compile(r"\d+(?:[.٫]\d+)?|[ء-ي]+|[%٪،,؛.]")


def _word(token):
    if token in {"الف", "الاف"}:
        return token
    return token.removeprefix("ال") or token


def _bound(words, start):
    # Match only explicit nearby qualifiers, and stop at clause boundaries.
    prefix = " ".join(words[max(0, start - 7) : start])
    prefix = re.split(r"[،,؛.]", prefix)[-1]
    if re.search(r"(?:^| )و?لا [يت](?:زيد|تجاوز)\b", prefix):
        return "maximum"
    if re.search(r"(?:^| )و?لا [يت]قل\b", prefix):
        return "minimum"
    return None


def quantities(text):
    # Parentheses around a count are common. Punctuation still separates phrases.
    words = [_word(t) for t in TOKEN.findall(clean(text))]
    words += ["", ""]
    i = 0
    while i < len(words) - 2:
        start = i
        before = words[i - 1] if i else ""
        w, nxt = words[i : i + 2]
        i += 1
        if w in DUAL:
            yield "2", DUAL[w], _bound(words, start)
            continue
        if w in {"ساعه", "يوم", "شهر", "سنه", "اسبوع", "دقيقه"} and before in {
            "علي",
            "عن",
        }:
            bound = _bound(words, start)
            if bound:
                yield "1", UNITS[w], bound
        numeric = w[0].isdecimal()
        if numeric:
            # Convert Arabic digits without rounding decimals or splitting 1.5.
            value = "".join(str(int(c)) if c.isdecimal() else "." for c in w)
        else:
            if w.startswith("و") and w not in SMALL:
                w = w[1:]
            if w not in SMALL and w not in TENS:
                continue
            n = SMALL.get(w, TENS.get(w))
            if n < 10 and nxt in {"عشر", "عشره"}:
                n += 10
                i += 1
            elif n < 10 and nxt.startswith("و") and nxt[1:] in TENS:
                n += TENS[nxt[1:]]
                i += 1
            elif n < 10 and nxt == "و" and words[i + 1] in TENS:
                n += TENS[words[i + 1]]
                i += 2
            # Do not read the tail of a larger unsupported compound as a count.
            previous = words[start - 2] if before == "و" and start >= 2 else before
            if previous in {"ميه", "مائه", "الف", "الاف"} or previous.endswith("مائه"):
                continue
            value = str(n)
        unit = UNITS.get(words[i]) or UNITS.get(before)
        # Bare words such as أحد can refer to a person. Never infer a digit from them.
        if numeric or unit:
            yield value, unit, _bound(words, start) if unit else None


def numbers_supported(statement, quotes):
    observed = {pair for quote in quotes for pair in quantities(quote)}
    return all(pair in observed for pair in quantities(statement))
