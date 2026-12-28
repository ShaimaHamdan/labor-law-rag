"""Clarify incomplete separation statements before searching the law."""

import re
from dataclasses import dataclass

from .arabic import question_words


@dataclass(frozen=True)
class Clarification:
    stage: str
    question: str
    options: tuple[str, ...] = ()

    def answer(self, metrics):
        metrics.update(
            route="clarification", outcome="clarification", retrieved=[], attempts=[]
        )
        return self.question, []


_CHOICES = ("فصلني صاحب العمل", "انتهت مدة عقدي", "استقلت")
SEPARATION = Clarification(
    "separation",
    "هل تقصد انتهاء علاقة العمل؟ إذا كان هذا قصدك، كيف انتهت؟",
    (*_CHOICES, "ما أقصد العمل"),
)
WORK = Clarification("separation", "كيف انتهت علاقة العمل؟", _CHOICES)
DISMISSAL = Clarification(
    "dismissal",
    "ما الذي تريد معرفته عن الفصل من العمل؟",
    ("مستحقاتي عند انتهاء العمل", "التعويض عن الفصل", "كيف أعترض على الفصل؟"),
)
OUTSIDE = Clarification(
    "", "هذا التطبيق يختص بنظام العمل السعودي. يمكنك طرح سؤال جديد عن العمل."
)
COMPENSATION = "ما شروط التعويض عن الفصل من العمل؟"

# Match the entire normalized statement. Never discard a condition, denial,
# explicit article number or a separate question by matching a substring.
_JOB = r"من (?:العمل|عملي|الشغل|شغلي|الدوام|دوامي|الشركه|الوظيفه|وظيفتي)"
_BARE = r"(?:انفصلت|فصلت|تم فصلي|الفصل|فصل)"
_FIRED = (
    r"(?:فصلوني|طردوني|فصلني (?:صاحب العمل|المدير|مديري)|الشركه فصلتني|انهوا خدماتي)"
)


def clarify(query):
    q = re.sub(r"^(?:طيب )?(?:انا |تراني )?", "", question_words(query))
    q = re.sub(r"^(?:اليوم|امس) | (?:اليوم|امس)$", "", q)
    if re.fullmatch(r"انفصلت (?:عن|من) (?:زوجي|زوجتي|خطيبي|خطيبتي)", q):
        return OUTSIDE
    if re.fullmatch(rf"{_BARE}(?: (?:وش|ايش) (?:اسوي|حقوقي))?", q):
        return SEPARATION
    if re.fullmatch(rf"(?:انفصلت|فصلت) {_JOB}(?: (?:وش|ايش) حقوقي)?", q):
        return WORK
    if re.fullmatch(
        rf"(?:{_FIRED}(?: {_JOB})?|تم فصلي {_JOB}|(?:{_FIRED}|{_BARE}) (?:ال)?تعسفيا?)",
        q,
    ):
        return DISMISSAL
    return None


def follow_up(stage, query):
    """Expand only standalone replies to this pending clarification."""
    q = re.sub(r"^طيب ", "", question_words(query))
    if q in {"ما اقصد العمل", "مو من العمل", "مو عن العمل", "عن زوجي", "عن زوجتي"}:
        return OUTSIDE
    if q in {"ما فصلوني", "ما انفصلت", "لا ما فصلوني", "ما تم فصلي"}:
        return SEPARATION
    if stage == "separation":
        if q in {"اي", "ايه", "نعم", "ايوه", "من العمل", "من الدوام", "العمل"}:
            return WORK
        if q == "لا":
            return OUTSIDE
        if q in {"فصل", "تعسفي", "فصل تعسفي من العمل"}:
            return DISMISSAL
        if q in {"وش اسوي", "ايش اسوي", "كيف اعترض", "ما ادري", "مادري"}:
            return SEPARATION
    if q in {"استقلت", "استقاله", "انا استقلت"}:
        return "وش حقوقي إذا استقلت؟"
    if q in {"انتهت مده عقدي", "خلص عقدي", "انتهي عقدي", "انتهاء العقد"}:
        return "وش حقوقي إذا خلص عقدي؟"
    if stage == "dismissal":
        if q in {"تعسفي", "ما ادري", "مادري"}:
            return DISMISSAL
        if q in {"حقوقي", "مستحقاتي", "ايش حقوقي", "وش حقوقي"}:
            return "وش حقوقي عند انتهاء العمل؟"
        if q in {"تعويض", "التعويض", "التعويض عن الفصل", "كم التعويض"}:
            return COMPENSATION
        if q in {"وش اسوي", "ايش اسوي", "كيف اعترض", "ابغي اشتكي"}:
            return "كيف أعترض على الفصل من العمل؟"
    return query
