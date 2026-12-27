"""Compose reviewed article overviews only from matching local revisions."""

from dataclasses import dataclass
from hashlib import sha256

from .arabic import words
from .context import is_comparison
from .retriever import references


@dataclass(frozen=True)
class Brief:
    fingerprint: str
    heading: str
    summary: str
    items: tuple[str, ...] = ()


# The fingerprint covers the title, introductory text and every numbered item.
# Recheck all conditions against the new text before updating a fingerprint.
BRIEFS = {
    "77": Brief(
        "33c839d585237f2c903761e476b2378b334086a816d681c62a74aba5301e3e85",
        "التعويض عن الإنهاء غير المشروع",
        "إذا أنهى أحد الطرفين العقد لسبب غير مشروع، يُنظر أولًا إلى التعويض المحدد في العقد لهذا الإنهاء. "
        "إذا لم يُحدَّد، يستحق الطرف المتضرر أجر 15 يومًا عن كل سنة خدمة للعقد غير محدد المدة، أو أجر المدة المتبقية للعقد محدد المدة. "
        "وفي الحالتين لا يقل التعويض المحسوب بهذه الطريقة عن أجر شهرين.",
    ),
    "80": Brief(
        "093f7681c5383a73e6afd0dc739c24a9be415d6ee2e9028392f1baba18cf6234",
        "حالات فسخ العقد من صاحب العمل",
        "يجوز لصاحب العمل فسخ العقد دون مكافأة أو إشعار أو تعويض في الحالات المحددة في هذه المادة، "
        "بشرط إتاحة الفرصة للعامل لبيان أسباب اعتراضه على الفسخ.",
        (
            "اعتداء العامل على صاحب العمل أو المدير المسؤول أو أحد رؤسائه أو مرؤوسيه أثناء العمل أو بسببه.",
            "إخلال العامل بالتزاماته الجوهرية، أو عصيان الأوامر المشروعة، أو تعمّد مخالفة تعليمات السلامة المعلنة في مكان ظاهر رغم إنذاره كتابةً.",
            "ثبوت سوء السلوك أو ارتكاب عمل يخل بالشرف أو الأمانة.",
            "تعمّد فعل أو تقصير بقصد إلحاق خسارة مادية بصاحب العمل، بشرط أن يُبلّغ صاحب العمل الجهة المختصة خلال 24 ساعة من علمه بالحادث.",
            "ثبوت لجوء العامل للتزوير للحصول على العمل.",
            "أن يكون العامل معيّنًا تحت الاختبار.",
            "الغياب بلا سبب مشروع أكثر من 30 يومًا في السنة العقدية الواحدة أو أكثر من 15 يومًا متتالية، مع إنذار كتابي قبل الفصل بعد 20 يومًا في الحالة الأولى و10 أيام في الثانية.",
            "ثبوت استغلال العامل منصبه بطرق غير مشروعة لتحقيق نتائج ومكاسب شخصية.",
            "ثبوت إفشاء العامل أسرار العمل الصناعية أو التجارية.",
        ),
    ),
}

# Only overview prompts are eligible. Specific disputes, calculations, extra
# questions or facts must stay on the normal retrieval and verification path.
OVERVIEW = set(
    "ايش وش ما ماذا هي هو عن بينها بين وبين عنها الفرق الفروقات الاختلاف يفرق قارن لي "
    "مقارنه ماده الماده المادتين المادتان رقم مبررات اسباب حالات الفسخ الفصل اذكر "
    "عدد وضح اشرح باختصار في و".split()
)
LIST = {"مبررات", "اسباب", "حالات"}


def article_overview(query, rows):
    ids = references(query)
    if not ids or [row.get("article_number") for row in rows] != ids:
        return None
    if any(row.get("repealed") or n not in BRIEFS for n, row in zip(ids, rows)):
        return None
    tokens = set()
    for word in words(query).split():
        if word.startswith("و") and word not in OVERVIEW:
            word = word[1:]
        if word.isdecimal() and str(int(word)) in ids:
            continue
        if word not in OVERVIEW:
            return None
        tokens.add(word)
    listing = bool(tokens & LIST)
    comparing = is_comparison(query)
    if comparing:
        if len(ids) != 2:
            return None
    elif len(ids) != 1 or not listing or not BRIEFS[ids[0]].items:
        return None

    sections, details, sources = [], [], []
    for citation, row in enumerate(rows, 1):
        n = row["article_number"]
        brief = BRIEFS[n]
        lines = [p.strip() for p in row["text"].splitlines()]
        if sha256("\n".join(lines).encode("utf8")).hexdigest() != brief.fingerprint:
            return None
        marker = f"[المصدر {citation}]"
        sections.append(f"المادة {n} — {brief.heading}\n{brief.summary} {marker}")
        if listing and brief.items:
            if len(brief.items) != len(lines) - 2:
                return None
            items = "\n".join(f"{i}. {s}" for i, s in enumerate(brief.items, 1))
            details.append(f"حالات الفسخ في المادة {n} {marker}\n{items}")
        sources.append(
            dict(row, article=row["sequence"], citation=citation, evidence=lines[1:])
        )
    return "\n\n".join(sections + details), sources
