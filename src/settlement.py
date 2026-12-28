"""Match general end-of-employment questions, then verify each source separately."""

from dataclasses import dataclass
from hashlib import sha256
import re

from .arabic import question_words


@dataclass(frozen=True)
class Part:
    heading: str
    search: str
    revision: str
    summary: str

    def matches(self, row):
        # Bind the reviewed summary to the number, title and complete article.
        # Re-review amended text before changing a digest.
        if row["repealed"] or "context_lines" in row:
            return False
        lines = [row["article_number"], *(s.strip() for s in row["text"].splitlines())]
        return sha256("\n".join(lines).encode("utf8")).hexdigest() == self.revision


PAY = Part(
    "الأجر وتصفية الحقوق",
    "متى يجب دفع أجر العامل وتصفية حقوقه بعد انتهاء الخدمة؟",
    "6ad6a13d1f90c251146e0e0a3d2b12db1303553491ebe6b2e5dda32b0f89337e",
    "يدفع صاحب العمل الأجر ويصفّي الحقوق خلال أسبوع على الأكثر من انتهاء العلاقة العقدية. "
    "إذا كان العامل هو من أنهى العقد، فالمهلة أسبوعان على الأكثر. "
    "ويجوز لصاحب العمل حسم أي دين مستحق له بسبب العمل.",
)
BENEFIT = Part(
    "مكافأة نهاية الخدمة",
    "كيف تحسب مكافأة العامل عن مدة خدمته عند انتهاء علاقة العمل؟",
    "ea1ad197b564919b0fabbf2ae94f379b3065c1d71120be8c213ddbb9a16cff08",
    "تُحسب المكافأة في القاعدة العامة على أساس الأجر الأخير، بنصف أجر شهر عن كل سنة "
    "من السنوات الخمس الأولى وأجر شهر عن كل سنة تالية، وتُحسب أجزاء السنة بنسبة مدتها.",
)
UNUSED = Part(
    "رصيد الإجازات",
    "هل يستحق العامل أجرة أيام الإجازة المستحقة عند ترك العمل قبل استعمالها؟",
    "f31e3b6102d22233ab192071b3eee675c55e690a3426371157e3833100129dfd",
    "للعامل أجر أيام الإجازة المستحقة التي لم يستخدمها قبل ترك العمل، "
    "ويشمل ذلك أجزاء السنة بنسبة ما عمله منها.",
)
DOCUMENTS = Part(
    "شهادة الخدمة والوثائق",
    "شهادة خدمة وإعادة شهادات أو وثائق العامل عند انتهاء عقد العمل",
    "7c9457a36dc111fcc9f313a2c47578188bc911a05299d32d2f6a847b42de6083",
    "يعيد صاحب العمل الشهادات والوثائق التي أودعها العامل لديه، "
    "ويعطيه شهادة خدمة مجانًا إذا طلبها.",
)
RESIGNATION = Part(
    "المكافأة عند الاستقالة",
    "ما نصيب العامل من مكافأة نهاية الخدمة عند الاستقالة؟",
    "62960beec7d7708d98aafbb2cafb5a220dcc3edb6065ff7c95b43808d94294a7",
    "عند الاستقالة يستحق العامل ثلث المكافأة إذا كانت خدمته من سنتين متتاليتين إلى خمس سنوات، "
    "وثلثيها إذا تجاوزت خمس سنوات متتالية ولم تبلغ عشرًا، وكاملها إذا بلغت عشر سنوات فأكثر.",
)
EXCEPTIONS = Part(
    "استثناءات استحقاق المكافأة كاملة",
    "متى تستحق المكافأة كاملة استثناء عند ترك العمل نتيجة لقوة قاهرة أو الزواج أو الوضع؟",
    "03b838ba6c7e75f5af6d9d6a58c9e3240d5c4a5e81a11f79ab1777cb8ca8cb55",
    "تُستحق المكافأة كاملة إذا ترك العامل العمل لقوة قاهرة خارجة عن إرادته، "
    "أو أنهت العاملة العقد خلال ستة أشهر من تاريخ عقد زواجها أو ثلاثة أشهر من تاريخ وضعها.",
)

OVERVIEW = (PAY, BENEFIT, UNUSED, DOCUMENTS)
RESIGNED = (PAY, RESIGNATION, EXCEPTIONS, UNUSED, DOCUMENTS)

# Full matches only. Don't silently turn a dismissal, a dispute, a denial,
# a request for a personal calculation or an explicit citation into an overview.
_RIGHTS = r"(?:(?:حقوق|مستحقات)(?:ي|نا| (?:ال|لل)(?:عامل|موظف)ه?)|(?:الحقوق|المستحقات)(?: لل(?:عامل|موظف)ه?)?|حقي)"
_ASK = (
    rf"(?:(?:(?:ما|وش|ايش)(?: هي)? |اذكر |وضح لي )?{_RIGHTS}"
    r"|(?:وش|ايش) (?:اللي )?(?:لي|استحقه?|يحق لي|يطلع لي)|ماذا (?:استحق|يحق لي))"
)
_CONTRACT = r"(?:عقدي|عقده|العقد|عقد العمل|عقدي مع الشركه)"
_END = (
    rf"(?:(?:(?:عند|عن|بعد|مع|في|في حاله?|وقت) )?ب?(?:انتهاء|نهايه|انهاء) (?:علاقه العمل|الخدمه|العمل|خدمتي|خدمته|{_CONTRACT})"
    rf"|(?:(?:اذا|لو|لما|لمن|يوم|بعد ما|بعدما|وقت|عندما) )?(?:(?:خلص|يخلص|انتهي|ينتهي) {_CONTRACT}"
    r"|(?:انتهي|ينتهي) العمل|(?:خلصت|انتهت|تنتهي) (?:خدمتي|الخدمه|علاقه العمل)))"
)
_RESIGN = r"(?:(?:(?:اذا|لو|لما|لمن|بعد ما) )?استقلت|(?:بعد|عند|في حاله?) (?:استقالتي|الاستقاله|استقاله العامل))"
_PAY = (
    rf"(?:متي (?:تنزل|تنصرف|استلم|احصل علي|يعطوني|تصفي|يصفون) {_RIGHTS}"
    rf"|(?:متي|كم (?:مده|مهله)) (?:صرف|تصفيه) {_RIGHTS})"
)
_BONUS = r"(?:وش|ايش|كم) (?:لي من )?(?:مكافاتي|المكافاه|مكافاه نهايه الخدمه)"


def plan(query):
    q = question_words(query)
    q = re.sub(r" (?:حسب|في) نظام العمل(?: السعودي)?$", "", q)
    for event, parts in ((_END, OVERVIEW), (_RESIGN, RESIGNED)):
        if re.fullmatch(rf"{_ASK} {event}|{event} (?:و ?)?{_ASK}", q):
            return parts
        if re.fullmatch(rf"{_PAY} {event}|{event} {_PAY}", q):
            return (PAY,)
    if re.fullmatch(rf"{_BONUS} {_RESIGN}|{_RESIGN} {_BONUS}", q):
        return (RESIGNATION, EXCEPTIONS, BENEFIT)
    if re.fullmatch(
        rf"(?:وش|ايش) (?:يصير (?:في |علي |ب)|وضع )?رصيد (?:الاجازات|اجازاتي|اجازتي) {_END}",
        q,
    ):
        return (UNUSED,)
    return ()


def broad_rights(query):
    """Ask which situation applies before supplying an end-of-service context."""
    q = question_words(query)
    return bool(re.fullmatch(_ASK, q) and re.search(r"حقوق|مستحقات", q))


def follow_up(stage, query):
    """Expand only a complete short reply. Never discard new facts."""
    q = re.sub(r"^طيب ", "", question_words(query))
    if re.fullmatch(rf"{_END}|{_RESIGN}", q):
        return f"ما حقوق العامل {q}"
    if q in {"الاستقاله", "استقاله"}:
        return "ما حقوق العامل عند الاستقالة"
    if stage == "settlement":
        if re.fullmatch(r"متي (?:تنزل|تنصرف|استلمها)(?: مستحقاتي| حقوقي)?", q):
            return "متى تنزل مستحقاتي بعد انتهاء الخدمة"
        if re.fullmatch(r"و?رصيد (?:الاجازات|اجازاتي|اجازتي)", q):
            return "وش وضع رصيد الإجازات بعد انتهاء العمل"
    return query


def answer(query, rows, quotes_only):
    parts = plan(query)
    if not parts or len(rows) != len(parts):
        return None
    sections, sources = [], []
    if not quotes_only and parts == OVERVIEW:
        sections.append(
            "هذه أبرز الحقوق عند انتهاء علاقة العمل. لتحديد ما ينطبق عليك، يلزم معرفة سبب انتهاء العقد ومدة الخدمة."
        )
    for i, (part, row) in enumerate(zip(parts, rows), 1):
        if not part.matches(row):
            return None
        lines = [s.strip() for s in row["text"].splitlines()[1:] if s.strip()]
        if part == DOCUMENTS:
            lines = lines[:3]  # The next line is the following section heading.
        body = "\n".join(lines) if quotes_only or len(parts) == 1 else part.summary
        sections.append(
            f"{part.heading} (المادة {row['article_number']}) [المصدر {i}]\n{body}"
        )
        sources.append(dict(row, article=row["sequence"], citation=i, evidence=lines))
    return "\n\n".join(sections), sources
