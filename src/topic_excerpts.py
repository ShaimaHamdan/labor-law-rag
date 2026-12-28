"""Answer narrow, general Arabic questions with intact retrieved provisions."""

import re

from .arabic import question_words, words

# Match the entire request. Additional facts, negations, disputes, calculations
# and other questions must still go through normal drafting and verification.
_PERMISSION = r"(?:هل )?(?:(?:اقدر|يمكنني|يمكن|يحق لي|يجوز لي|ممكن|استطيع|ينفع|اقدر اني|ابغي|ابغا|ابي|ودي) )?"
_DURATION = r"(?:ما|كم|ايش|وش)(?: هي)? (?:اقصي )?(?:مده (?:فتره )?|فتره )(?:ال)?تجربه"
_REPEAT = r"(?:هل )?(?:(?:يجوز|يمكن|يحق لصاحب العمل) )?(?:تكرارها|تتكرر|تكرار (?:فتره )?التجربه)"
_LEAVE = (
    _PERMISSION
    + r"(?:(?:اخذ|اطلب|احصل علي|الحصول علي) )?(?:ال)?اجازه (?:بدون|دون|بلا) (?:اجر|راتب)"
)
_CERTIFICATE = (
    r"(?:كيف (?:اقدر )?(?:اطلب|احصل علي|استخرج|اطلع|اخذ)|ما (?:هي )?طريقه طلب) "
    r"شهاده (?:ال)?خدمه(?: (?:عند|بعد) (?:(?:نهايه|انتهاء) (?:ال)?عقد(?: العمل)?|(?:ما )?(?:خلص|انتهي) عقدي))?"
)
_JOB_SEARCH = (
    _PERMISSION + r"(?:التغيب|الغياب|اتغيب|اغيب) (?:عن (?:العمل|الدوام) )?"
    r"(?:للبحث عن|عشان ادور(?: علي)?) (?:وظيفه|عمل)(?: جديده?)? "
    r"(?:خلال|اثناء|في) (?:فتره|مهله) الاشعار"
)

# These are evidence requirements, not article identifiers. Never select a
# paragraph from its rank alone or use matching fragments as the answer.
_DURATION_TEXT = ("للتجربه", "تحديد مدتها", "مجموع المده")
_REPEAT_TEXT = ("تحت التجربه", "اكثر من مره", "باتفاق", "بشرط")
_CERTIFICATE_TEXT = ("شهاده خدمه", "بناء علي طلبه", "دون مقابل")


def _requirements(query):
    q = question_words(query)
    q = re.sub(r"^كم (?:يوم |شهر )?(?:ال)?تجربه$", "كم مده التجربه", q)
    if re.fullmatch(_DURATION + r" و ?" + _REPEAT, q):
        return [_DURATION_TEXT, _REPEAT_TEXT]
    if re.fullmatch(_DURATION, q):
        return [_DURATION_TEXT]
    if re.fullmatch(_REPEAT, q) and "تجربه" in q:
        return [_REPEAT_TEXT]
    if re.fullmatch(_LEAVE, q):
        return [("اجازه دون اجر", "بموافقه صاحب العمل", "ما لم يتفق الطرفان")]
    if re.fullmatch(_CERTIFICATE, q):
        return [_CERTIFICATE_TEXT]
    if re.fullmatch(_JOB_SEARCH, q):
        return [("الاشعار من جانب صاحب العمل", "يتغيب", "للبحث عن عمل", "بشرط")]
    if re.fullmatch(r"كيف (?:تنحسب|تحسب|يحسبون|احسب) مكافاه نهايه الخدمه", q):
        return [("انتهت علاقه العمل", "مكافاه", "الاجر الاخير", "اجزاء السنه")]
    if re.fullmatch(
        r"(?:كم(?: يوم| مده)?|(?:وش|ايش|ما) (?:هي )?مده) (?:ال)?اجاز(?:تي|ه) (ال)?(سنويه|مرضيه)",
        q,
    ):
        if q.endswith("مرضيه"):
            return [("يثبت مرضه", "اجازه مرضيه", "السنه الواحده", "متقطعه")]
        return [("اجازه سنويه", "عام", "خمس سنوات متصله", "باجر")]
    if re.fullmatch(
        r"(?:كيف (?:احسب|ينحسب|يحسبون|يحسب)|كم (?:اجر|بدل|حساب)) (?:ال)?(?:اوفر ?تايم|ساعات العمل الاضافيه)",
        q,
    ):
        return [("اجرا اضافيا", "اجر الساعه", "بموافقه العامل", "تعويضيه")]
    return []


def topic_excerpt(query, rows, scores, min_relevance):
    """Require one unambiguous source per part and retain list introductions."""
    required = _requirements(query)
    if not required:
        return None
    sections, sources = [], []
    for citation, anchors in enumerate(required, 1):
        matches = []
        for row in rows:
            number = row["article_number"]
            if row["repealed"] or "context_lines" in row:
                continue
            if scores is not None and not (
                min_relevance <= scores.get(number, -1) <= 1
            ):
                continue
            lines = [p.strip() for p in row["text"].splitlines()[1:] if p.strip()]
            # List items cannot stand alone without the scope of the obligation.
            if anchors == _CERTIFICATE_TEXT and (
                not lines
                or not lines[0].endswith(":")
                or "يلتزم صاحب العمل عند انتهاء عقد العمل" not in words(lines[0])
            ):
                continue
            for line in lines:
                text = words(line)
                if line.endswith(".") and all(anchor in text for anchor in anchors):
                    evidence = [line]
                    if line != lines[0] and lines[0].endswith(":"):
                        evidence.insert(0, lines[0])
                    matches.append((row, evidence))
        if len(matches) != 1:
            return None
        row, evidence = matches[0]
        if any(s["article_number"] == row["article_number"] for s in sources):
            return None
        sources.append(
            dict(row, article=row["sequence"], citation=citation, evidence=evidence)
        )
        sections.append(
            f"المادة {row['article_number']} [المصدر {citation}]\n"
            + "\n".join(evidence)
        )
    return "\n\n".join(sections), sources
