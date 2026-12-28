"""Conservative Arabic query analysis. Never use a rewrite as evidence."""

import re
from dataclasses import dataclass
from unicodedata import normalize


def fold(text):
    text = normalize("NFKC", text)
    return re.sub(r"[\u064b-\u065fـٰ\u200b-\u200f]", "", text).translate(
        str.maketrans("أإآىة", "ااايه")
    )


def words(text):
    return " ".join(re.findall(r"\w+", fold(text)))


def question_words(query):
    """Strip only conversational openings, never conditions or denials."""
    text = words(query)
    for prefix in (
        r"السلام عليكم(?: ورحمه الله(?: وبركاته)?)?|مرحبا|هلا",
        r"لو سمحت[ي]?|من فضلك|الله يعافيك|ممكن سؤال|بسال|عندي سؤال",
        r"(?:ابغي|ابغا|ابي|ودي|اريد|حابه?|ممكن) (?:اعرف|اسال عن|استفسر عن)",
    ):
        text = re.sub(rf"^(?:{prefix}) ", "", text)
    text = re.sub(r"^(?:وشو|وشهي|ايشهي|ايش هو|وش هو|وش هي|ايش هي)\b", "وش", text)
    return re.sub(r"^(?:وشلون|شلون)\b", "كيف", text)


@dataclass(frozen=True)
class Analysis:
    intent: str
    search: str
    actor: str = ""
    target: str = ""
    status: str = "ordinary"

    @property
    def incident(self):
        return self.intent == "physical_assault"


# Use explicit pronouns or both named parties. A mention of a manager alone
# does not establish who acted. Unvowelled ضرب المدير can be ambiguous.
BOSS = r"(?:(?:ال)?(?:مدير|رئيس)(?:ي|ه|تي|نا)?(?: العام| المباشر| المس[ؤئ]ول)?|صاحب (?:العمل|الشركه|المنشاه)|رب العمل)"
WORKER = r"(?:ال)?(?:عامل|موظف)(?:ه)?"
HIT = r"(?:ضرب|صفع|لكم|ركل)"
EVENT = re.compile(
    rf"\b(?:و|ف|ب|ال|بال|لل|ل|ما|ا|ي|ت|ان|بانه|باني)?(?:{HIT}(?:ت|ني|تني|ه|ها|ته|وني|وه|نا|ك|تها)?|اعتد(?:اء|ائي|ي|يت|ت|وا)|تعد(?:ي|يت|ت)|مضاربه|تعنيف|عنف جسدي)\b"
)
ACTIVE = rf"(?:{HIT}ت|اعتديت علي|تعديت علي|اعتدائي علي)"
PASSIVE = rf"(?:{HIT}(?:ت)?ني|(?:اعتد[يت]|تعدي) علي(?:ا)?(?=$| (?:في|امس|اليوم|اثناء|وقت|وش|ايش|ما|هل|وانا|وراح|بالدوام)\b)|اعتداؤه علي)"
NEGATED = re.compile(
    r"\b(?:ما (?=ضرب|اعتدي|صفع|لكم|ركل|تعدي)|لم|لن|مو|ماني|مش|ماقد|ليس|نفي|انكر|اتهمني|اتهموني|اتهمت|زعم|يدعي|ادعي|كذب|افتراء|لا (?=اضرب|يضرب|يعتدي)|اتهم|يزعم|انفي|يتهمني|يتهمونني|ينكر|ادعاء)\b"
)
OUTSIDE = re.compile(
    r"خارج (?:وقت |مكان )?(?:العمل|الدوام)|لا علاقه|ليس بسبب|بعيد[ا]? عن العمل|"
    r"ما ?(?:كان )?لها? علاقه|لا يرتبط بالعمل|دون صله بالعمل|لسبب شخصي"
)
FIGURE = re.compile(
    r"\b(?:ضرب(?:ت)? (?:(?:ال)?مدير(?:ي|ه)? (?:العام )?)?(?:لي |لنا )?(?:مثالا?|مثلا|موعد|رقم|الرقم)|جدول الضرب|حاصل ضرب|ضربه شمس|اضرب عن العمل|لكم الحق|يحق لكم)\b"
)

TOPICS = (
    ("leave", r"اجاز|رضاع"),
    ("termination", r"فسخ|طردوني|فصل|استقال|انهاء|انتهاء|نهايه الخدمه|انتهي عقد"),
    ("wages", r"اجر|راتب|رواتب|الاجور"),
    ("discipline", r"جزاء|مخالف|تاديب|انذار"),
    ("working_time", r"دوام|ساعات العمل|راحه"),
    ("contract", r"عقد|تجربه|منافسه"),
)
# Only substitute terms for search. Keep the user's original conditions,
# including negation, for the answer and its independent checks.
DIALECT = (
    (r"\b(?:وش|ايش)\b", "ما"),
    (r"\bعن (?=انتهاء (?:علاقه |عقد )?(?:العمل|الخدمه|العقد)\b)", "عند "),
    (r"\b(?:خلص|انتهي) (?:عقدي|العقد)\b", "انتهى عقد العمل"),
    (r"\b(?:يخلص|ينتهي) (?:عقدي|العقد)\b", "ينتهي عقد العمل"),
    (r"\b(?:خلصت|انتهت) خدمتي\b", "انتهت خدمة العامل"),
    (r"\bحقوقي\b", "الحقوق"),
    (r"\bمستحقاتي\b", "المستحقات"),
    (r"\b(?:ال)?اوفر ?تايم\b", "أجر ساعات العمل الإضافية"),
    (r"\bعشان ادور (?:علي )?(?:وظيفه|عمل)\b", "للبحث عن عمل"),
    (r"\b(?:فتره|مده) الاشعار\b", "مهلة الإشعار"),
    (
        r"\bكيف (?:تنحسب|يحسبون|احسب) مكافاه نهايه الخدمه\b",
        "كيف تحسب مكافأة نهاية الخدمة",
    ),
    (r"\bبدون (?:راتب|اجر)\b", "دون أجر"),
    (r"\b(?:راتبي|الراتب)\b", "الأجر"),
    (r"\b(?:فصلوني|طردوني)\b", "فصل العامل"),
    (r"\bدوامي\b", "وقت العمل"),
    (r"\b(?:اجازتي)\b", "الإجازة"),
    (r"\b(?:ابغي|ابغا)\b", "أريد"),
)


def _directions(text):
    def match(pattern):
        return re.search(rf"\b(?:و|ف)?(?:{pattern})\b", text)

    def named(a, b):
        return (
            match(rf"{a} (?:قام ب)?(?:{HIT}|اعتدي علي) {b}")
            or match(rf"(?:{HIT}|اعتدي) {a} (?:علي )?{b}")
            or match(rf"اعتداء (?:من )?{a} علي {b}")
        )

    worker = (
        match(rf"{ACTIVE} {BOSS}")
        or named(WORKER, BOSS)
        or match(rf"{BOSS} (?:انا )?{HIT}ته")
        or match(rf"انا {WORKER} (?:و)?{ACTIVE} {BOSS}")
    )
    manager = (
        match(rf"{BOSS} (?:هو )?(?:اللي |الذي )?{PASSIVE}")
        or match(rf"{HIT}(?:ت)?ني {BOSS}|(?:اعتدي|تعدي) علي {BOSS}|اعتدي {BOSS} علي$")
        or match(rf"(?:تعرضت (?:للضرب|لاعتداء)|انضربت) من (?:قبل )?{BOSS}")
        or named(BOSS, WORKER)
    )
    return bool(worker), bool(manager)


def analyze(query):
    text = words(query)
    events = EVENT.findall(text)
    # إضراب (strike) and ضرب مثال (give an example) are not assaults.
    if events and not (len(events) == 1 and FIGURE.search(text)):
        worker, manager = _directions(text)

        def unresolved(status):
            return Analysis("physical_assault", query, status=status)

        # Do not turn accusations, conflicting roles or negations into facts.
        if NEGATED.search(text) or re.search(
            r"\b(?:ماضربت|ماضربني|مااعتديت|ماكان|ماصار|مانيب)\b", text
        ):
            return unresolved("unconfirmed")
        if (
            worker == manager
            or len(events) != 1
            or re.search(
                r"متبادل|مضاربه|تشاجر|دفاعا? عن|انا (?:ال)?مدير|انا صاحب العمل|(?:بالخطا|عن طريق الخطا)|(?:ابن|اخو|ولد|ابنه) المدير|مدير (?:مدرسه|النادي|المدرسه)|(?:مديري|المدير) (?:السياره|سيارتي)|تهديد|هدد|راح اضرب",
                text,
            )
        ):
            return unresolved("ambiguous")
        if re.search(r"\b(?:سجن|السجن|جنائيه?|عقوبه جنائيه|الشرطه)\b", text):
            return unresolved("outside_scope")
        # Preserve a clear direction so a follow-up can supply the missing link.
        # Retrieval still abstains until the user clarifies it.
        if OUTSIDE.search(text):
            actor, target = ("worker", "manager") if worker else ("manager", "worker")
            return Analysis("physical_assault", query, actor, target, "work_link")
        if worker:
            return Analysis(
                "physical_assault",
                "اعتداء العامل على المدير المسؤول وحالات فسخ عقد العمل",
                "worker",
                "manager",
                "resolved",
            )
        return Analysis(
            "physical_assault",
            "اعتداء المدير المسؤول على العامل وحقوق العامل عند ترك العمل",
            "manager",
            "worker",
            "resolved",
        )
    rewritten = question_words(query)
    for pattern, replacement in DIALECT:
        rewritten = re.sub(pattern, replacement, rewritten)
    lookup = text + " " + fold(rewritten)
    intent = next(
        (name for name, pattern in TOPICS if re.search(pattern, lookup)), "general"
    )
    return Analysis(intent, query if rewritten == text else rewritten)


def incident_direction(clause):
    """Read direction from the provision itself, independent of article numbers."""
    t = words(clause)
    if "اعتداء" not in t or "لم يقع" in t:
        return ""
    if re.search(r"من العامل اعتداء علي صاحب العمل او المدير", t):
        return "worker"
    if re.search(r"من (?:صاحب العمل|المدير).*اعتداء.*نحو العامل", t):
        return "manager"
    return ""


def incident_evidence(row, actor):
    lines = [s.strip() for s in row["text"].splitlines()[1:] if s.strip()]
    if not lines or row.get("repealed"):
        return []
    header = words(lines[0])
    if actor == "worker":
        if not all(
            s in header for s in ("لا يجوز لصاحب العمل فسخ العقد", "فرصه", "معارضته")
        ):
            return []
        condition = "اثناء العمل او بسببه"
    elif actor == "manager":
        if not all(s in header for s in ("يحق للعامل", "يترك العمل", "حقوقه")):
            return []
        condition = "يتسم بالعنف"
    else:
        return []
    return next(
        (
            [lines[0], line]
            for line in lines[1:]
            if incident_direction(line) == actor and condition in words(line)
        ),
        [],
    )


CLARIFY = {
    "ambiguous": "من اعتدى على من؟ حدّد صفة الطرفين وهل وقع ذلك أثناء العمل أو بسببه.",
    "unconfirmed": "لا يمكن افتراض وقوع الاعتداء من صيغة نفي أو اتهام. هل تسأل عن الاعتراض على اتهام أم عن حكم واقعة محددة؟",
    "work_link": "هل كان للواقعة ارتباط بالعمل؟ لا تكفي هذه المعلومات لتحديد انطباق الحكم.",
    "outside_scope": "السؤال يتناول جانبًا جنائيًا خارج نطاق مواد نظام العمل المتاحة.",
    "conflict": "المادة المحددة لا تؤيد هذا الوصف. راجع رقم المادة وحدّد من قام بالاعتداء.",
}


def incident_answer(query, info, rows, metrics):
    """Only display the source introduction together with its full condition."""
    status = metrics.get("incident_status", info.status)
    if status in CLARIFY:
        metrics["outcome"] = "clarification"
        return CLARIFY[status], []
    if len(rows) != 1 or info.status != "resolved":
        return None
    evidence = incident_evidence(rows[0], info.actor)
    if not evidence:
        return None
    row = rows[0]
    source = dict(row, article=row["sequence"], citation=1, evidence=evidence)
    if info.actor == "worker":
        intro = "إذا كنت العامل، فراجع شروط فسخ العقد وحقك في بيان أسباب اعتراضك في النص الآتي."
        if not re.search(
            r"اثناء العمل|اثناء الدوام|بسبب العمل|بسبب الدوام", words(query)
        ):
            intro = "هل وقع الاعتداء أثناء العمل أو بسببه؟ تطبيق النص يتوقف على هذه الصلة بالعمل."
    else:
        intro = (
            "إذا كنت العامل وتعرّضت لاعتداء من المدير، فراجع شرط العنف الوارد في النص."
        )
    metrics["outcome"] = "verified_excerpt"
    return f"{intro}\n{row['sequence']}\n{evidence[0]}\n{evidence[1]} [المصدر 1]", [
        source
    ]
