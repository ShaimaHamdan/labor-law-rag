"""Bounded follow-ups and source-checked presentation for the web app.

Context contains only a pending question, a role, an intent flag and/or an
article number. Never use a previous answer as legal evidence.
"""

import re
from hashlib import sha256

from .arabic import analyze, incident_evidence, words
from . import separation, settlement
from .llm import INSUFFICIENT_ANSWER
from .retriever import references

# Each reviewed summary is bound to the exact introduction and list item, in
# order, joined by LF. Changed wording needs a fresh review before reuse.
PROVISIONS = {
    "worker": (
        "80",
        1,
        "426a12817143bc28140727cb49e440009e12ea01348f73118ecb800e6859e154",
        "إذا اعتدى العامل على صاحب العمل أو المدير المسؤول أو أحد رؤسائه أو مرؤوسيه أثناء العمل أو بسببه، فقد يحق لصاحب العمل فسخ العقد دون مكافأة أو إشعار أو تعويض. ويجب أن يُتاح للعامل توضيح أسباب اعتراضه على الفسخ.",
    ),
    "manager": (
        "81",
        4,
        "b4a812edd7fd66613f7b6852531cabe3384a9f172a9483d0758e244ce39d5a42",
        "إذا وقع من المدير المسؤول أو صاحب العمل اعتداء يتسم بالعنف على العامل، فيحق للعامل ترك العمل دون إشعار مع الاحتفاظ بحقوقه النظامية كاملة.",
    ),
}
STEPS = [
    "دوّن ما حدث ووقت الواقعة وصلتها بالعمل، واحتفظ بالمستندات ذات الصلة.",
    "إذا طُلبت منك إفادة، اشرح ما حدث من وجهة نظرك بدقة.",
    "استشر مختصًا في نظام العمل لتقييم ظروف حالتك قبل اتخاذ قرار.",
]
ACTION = re.compile(
    r"\b(?:و?(?:ايش|وش|ماذا|كيف) (?:اسوي|اعمل|افعل|اتصرف|الحل|الخطوه التاليه|الاجراءات)|شسوي)\b"
)
TEXT = re.compile(
    r"(?:و)?(?:(?:اعرض|هات|اعطني|ابغي) )?(?:نص (?:الماده|المصدر)|نصها|الماده كامله|النص)(?: كاملا?| بالكامل)?"
)
EXPLAIN = re.compile(
    r"(?:اشرحها|اشرح الماده|لخصها|وضحها|وش معناها|ما معناها)(?: لي| باختصار)?"
)
LINK = re.compile(
    r"\b(?:(?:اثناء|وقت|خلال|في|بسبب) (?:العمل|الدوام)|بالدوام|بسبب (?:خلاف|مشكله) (?:في العمل|في الدوام|بالعمل))\b"
)
UNRELATED = re.compile(
    r"(?:(?:لا علاقه (?:له|لها)|ما ?(?:كان )?لها? علاقه) ب(?:العمل|الدوام)|لا يرتبط بالعمل|دون صله بالعمل|لسبب شخصي|ليس بسبب العمل|مو بسبب العمل)"
)
YES = {"نعم", "اي", "ايه", "اجل", "ايوه", "ايوا", "صحيح"}
NO = {"لا", "كلا", "ابدا"}
UNSURE = {"لا ادري", "ما ادري", "مادري", "غير متاكد", "غير متاكده", "لست متاكدا"}
PROMPTS = {
    "link": (
        "هل وقع الاعتداء أثناء العمل أو بسببه؟",
        ["أثناء الدوام", "خارج الدوام", "لا أدري"],
    ),
    "cause": (
        "هل كان سبب الواقعة مرتبطًا بالعمل؟",
        ["نعم، بسبب العمل", "لا، لسبب شخصي", "لا أدري"],
    ),
}
# Use explicit role descriptions only for a recognized continuation.
QUERIES = {"worker": "اعتداء العامل على المدير", "manager": "اعتداء المدير على العامل"}
ROLE_REPLIES = {
    "انا ضربته": "worker",
    "انا اللي ضربته": "worker",
    "ضربته": "worker",
    "هو ضربني": "manager",
    "هو اللي ضربني": "manager",
    "ضربني": "manager",
}

# A failed evidence check is not a finding that the worker has no rights.
RETRY_HINTS = {
    "termination": "اذكر سبب انتهاء العقد إن كان معروفًا وحدّد النقطة المطلوبة، مثل موعد التصفية أو طريقة حساب المكافأة.",
    "leave": "حدّد نوع الإجازة وما تريد معرفته عنها، مثل مدتها أو أجرها أو رصيدها.",
    "contract": "حدّد نوع العقد والبند الذي تسأل عنه، مثل مدة التجربة أو التجديد.",
    "wages": "حدّد هل السؤال عن موعد الأجر أو الحسم منه أو حسابه.",
    "working_time": "حدّد هل تسأل عن عدد ساعات العمل أو وقت الراحة أو أجر الساعات الإضافية.",
}


def _result(answer, sources=None, **fields):
    return dict(answer=answer, sources=sources or [], **fields)


def _ask_cause(actions):
    prompt, options = PROMPTS["cause"]
    return _result(
        "وقوع الحادثة خارج الدوام وحده لا يوضّح علاقتها بالعمل.",
        prompt=prompt,
        options=options,
        context=dict(stage="cause", actor="worker", actions=actions),
    )


def _link_reply(text):
    """Match a whole reply. Never discard a correction, denial or new question."""
    if text in UNSURE:
        return "unknown"
    if text in YES:
        return "linked"
    if text in NO:
        return "unrelated"
    detail = re.sub(r"^(?:نعم|ايوه|ايه|اي|لا) ", "", text)
    if re.fullmatch(
        r"(?:(?:كان|كانت|صار|صارت|حصل|حصلت) )?خارج (?:وقت )?(?:الدوام|العمل)", detail
    ):
        return "outside"
    detail = re.sub(
        r"^خارج (?:وقت )?(?:الدوام|العمل) (?:ولكن |لكن |بس |و)?", "", detail
    )
    if UNRELATED.fullmatch(detail):
        return "unrelated"
    if not text.startswith("لا ") and re.fullmatch(
        rf"(?:(?:كان|كانت|صار|صارت|حصل|حصلت) )?{LINK.pattern}", detail
    ):
        return "linked"
    return ""


def _without_link(uncertain=False):
    if uncertain:
        return _result(
            "لا تتوفر معلومات كافية لتحديد صلة الواقعة بالعمل. يمكنك إعادة السؤال عند اتضاحها."
        )
    return _result(
        "بحسب توضيحك، لا تظهر صلة بالعمل. لا أستطيع استنتاج انطباق بند الاعتداء الوظيفي أو تحديد تبعات أخرى من هذه المعلومات."
    )


def _summarize(source, actor):
    number, item, expected, summary = PROVISIONS[actor]
    evidence = incident_evidence(source, actor)
    if (
        not evidence
        or evidence != source.get("evidence")
        or source["article_number"] != number
    ):
        return None
    lines = [line.strip() for line in source["text"].splitlines()[2:] if line.strip()]
    if lines.index(evidence[1]) + 1 != item:
        return None
    if sha256("\n".join(evidence).encode("utf8")).hexdigest() != expected:
        return None
    return summary, dict(source, clause_number=item)


def answer_turn(ask, question, context=None, *, quotes_only=False):
    """Run a fresh retrieval or clarify. The web layer signs returned context."""
    ctx = context or {}
    text = words(question)
    actor = ctx.get("actor")
    stage = ctx.get("stage")
    number = ctx.get("article")
    actions = bool(ACTION.search(text))
    query = question
    clarified = False
    if stage in {"separation", "dismissal"}:
        query = separation.follow_up(stage, question)
    pending = (
        query if isinstance(query, separation.Clarification) else separation.clarify(query)
    )
    if pending:
        if not pending.options:
            return _result(pending.question)
        return _result(
            pending.question,
            prompt="اختر الأقرب أو وضّح سؤالك دون بيانات شخصية.",
            options=list(pending.options),
            context=dict(stage=pending.stage),
        )
    if settlement.broad_rights(query):
        return _result(
            "تختلف حقوق العامل حسب الحالة. حدّد متى أو في أي ظرف تسأل عنها.",
            prompt="أي حالة تقصد؟",
            options=["عند انتهاء العقد", "عند الاستقالة"],
            context=dict(stage="rights"),
        )
    if stage in {"rights", "settlement"}:
        query = settlement.follow_up(stage, question)
    if text in {"ضرب المدير", "ضرب المدير العام", "ضرب مديري"}:
        return _result(
            "أحتاج إلى تحديد دور كل طرف قبل اختيار المادة.",
            prompt="من اعتدى على من؟",
            options=["العامل ضرب المدير", "المدير ضرب العامل"],
            context=dict(stage="roles"),
        )
    if number and TEXT.fullmatch(text):
        query = f"نص المادة {number}"
    elif stage == "roles" and text in ROLE_REPLIES:
        query = QUERIES[ROLE_REPLIES[text]]
    elif actor and (ACTION.fullmatch(text) or EXPLAIN.fullmatch(text)):
        if stage == "cause":
            return _ask_cause(actions or ctx["actions"])
        query = QUERIES[actor]
        clarified = stage == "done" and actor == "worker"
    elif number and EXPLAIN.fullmatch(text):
        query = f"اشرح المادة {number} باختصار"
    elif stage in PROMPTS and (reply := _link_reply(text)):
        if reply == "outside":
            return _ask_cause(ctx["actions"])
        if reply != "linked":
            return _without_link(reply == "unknown")
        # A yes to "during OR because of work" doesn't establish which one.
        query = QUERIES[actor]
        clarified = True
        actions = ctx["actions"]
    elif text in YES | NO | UNSURE:
        return _result(
            "لم يتضح المقصود من الرد وحده. اكتب سؤالًا كاملًا مع وصف الحالة."
        )

    info = analyze(query)
    if info.status == "work_link" and info.actor == "worker" and not references(query):
        if UNRELATED.search(text):
            return _without_link()
        if not re.search(
            r"خارج (?:وقت )?(?:الدوام|العمل) (?:ولكن |لكن |بس |و)?بسبب (?:العمل|الدوام)$",
            text,
        ):
            return _ask_cause(actions)
        query = QUERIES["worker"]
        info = analyze(query)
        clarified = True

    answer, sources = ask(query)
    if (
        sources
        and sources[0].get("article_number") == "77"
        and any(s.get("source_type") == "procedure" for s in sources)
    ):
        return _result(
            answer,
            sources,
            prompt="إذا كان القرار جزاءً تأديبيًا، راجع مهل التظلّم في المادة 72.",
            options=["نص المادة 72", "نص المادة 77"],
            context=dict(stage="article", article="77"),
        )
    if (
        not sources
        and answer == INSUFFICIENT_ANSWER
        and info.intent in RETRY_HINTS
        and not references(query)
    ):
        return _result(
            "لم أتمكن من توثيق إجابة من النصوص المتاحة. "
            "يمكنك إعادة السؤال بلهجتك. " + RETRY_HINTS[info.intent]
        )
    parts = settlement.plan(query) if len(sources) > 1 else ()
    if parts in (settlement.OVERVIEW, settlement.RESIGNED):
        options = ["متى تنزل مستحقاتي؟", "رصيد الإجازات"]
        if parts == settlement.OVERVIEW:
            options.append("لو استقلت؟")
        return _result(
            answer,
            sources,
            prompt="ما الذي تريد معرفة تفاصيله؟",
            options=options,
            context=dict(stage="settlement"),
        )
    if len(sources) != 1:
        return _result(answer, sources)
    source = sources[0]
    if not info.incident:
        fields = {}
        if not source.get("repealed"):
            fields["context"] = dict(stage="article", article=source["article_number"])
        return _result(answer, sources, **fields)

    if info.status != "resolved" or quotes_only:
        return _result(answer, sources)
    checked = _summarize(source, info.actor)
    if not checked:
        # Never improvise a summary or steps on weak or changed evidence.
        return _result(answer, sources)
    summary, cited = checked
    pending = info.actor == "worker" and not clarified and not LINK.search(words(query))
    if clarified:
        summary = "بحسب توضيحك، هناك صلة بالعمل. " + summary
    stage = "link" if pending else "done"
    prompt, options = PROMPTS[stage] if pending else ("", [])
    return _result(
        f"{summary} [المصدر {cited['citation']}]",
        [cited],
        guidance=STEPS if actions else [],
        prompt=prompt,
        options=options,
        context=dict(
            stage=stage,
            actor=info.actor,
            article=cited["article_number"],
            actions=actions,
        ),
    )
