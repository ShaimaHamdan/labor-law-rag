"""Bind claims to retrieved text. Only local records may supply evidence."""

import re
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from .retriever import clean


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Claim(Strict):
    text: str = Field(min_length=3, max_length=700)
    paragraphs: list[int] = Field(min_length=1, max_length=12)


class Draft(Strict):
    claims: list[Claim] = Field(max_length=12)


class Verdict(Strict):
    supported: list[bool]
    on_topic: list[bool]
    complete: bool


class Reject(ValueError):
    pass


def parse(schema, raw):
    try:
        return schema.model_validate_json(raw)
    except ValidationError as exc:
        raise Reject("invalid_" + schema.__name__.lower()) from exc


def passages(chunks):
    return {
        i: pair
        for i, pair in enumerate(
            (
                (n, p.strip())
                for n, x in enumerate(chunks, 1)
                for p in x.get("context_lines", x["text"].splitlines()[1:])
                if p.strip()
            ),
            1,
        )
    }


def normalize(s):
    return " ".join(re.findall(r"\w+", clean(s).lower()))


def check_text(query, text):
    t = normalize(text)
    q = normalize(query)
    if not t or any(
        normalize(s) in t
        for s in (
            "شرح مختصر ودقيق",
            "فقرة حرفية كاملة",
            "رقم المصدر",
            "نص الإجابة",
            "لا توجد معلومات كافية",
        )
    ):
        raise Reject("placeholder")
    if q and (
        t == q
        or (len(q.split()) >= 4 and (t.startswith(q + " ") or t.endswith(" " + q)))
    ):
        raise Reject("question_echo")
    # A leave question about one event should not combine different events.
    if "اجاز" in q:

        def occasions(value):
            patterns = {
                "marriage": r"زواج",
                "death": r"وفاه|وفات",
                "birth": r"ولاد|مولود",
            }
            return {
                label
                for label, pattern in patterns.items()
                if re.search(pattern, value)
            }

        asked = occasions(q)
        if len(asked) == 1 and occasions(t) - asked:
            raise Reject("different_occasion")
    if any(c in text for c in "[]؟?"):
        raise Reject("unexpected_format")


def bind(query, draft, chunks, quotes_only=False):
    if not draft.claims:
        raise Reject("model_abstention")
    catalog = passages(chunks)
    sources = {}
    lines = []
    audit = []
    for claim in draft.claims:
        check_text(query, claim.text)
        refs = []
        quotes = []
        for pid in dict.fromkeys(claim.paragraphs):
            if pid not in catalog:
                raise Reject("unknown_paragraph")
            n, quote = catalog[pid]
            row = chunks[n - 1]
            source = sources.setdefault(
                n, dict(row, article=row["sequence"], citation=n, evidence=[])
            )
            if quote not in source["evidence"]:
                source["evidence"].append(quote)
            quotes.append(quote)
            if n not in refs:
                refs.append(n)
        digits = lambda s: {int(x) for x in re.findall(r"\d+", s)}
        if not digits(claim.text) <= digits(" ".join(quotes)):
            raise Reject("unsupported_number")
        statement = " ".join(quotes) if quotes_only else claim.text
        audit.append(dict(statement=statement, evidence=quotes))
        lines.append(statement + " " + " ".join(f"[المصدر {n}]" for n in refs))
    return ("\n".join(lines), list(sources.values())), audit


def signature(draft):
    # Ignore JSON formatting, presentation, paragraph order and claim order.
    # Changing citation IDs alone cannot rehabilitate a rejected statement.
    return frozenset(normalize(c.text) for c in draft.claims)


def assess(raw, audit, record):
    verdict = parse(Verdict, raw)
    if len(verdict.supported) != len(audit) or len(verdict.on_topic) != len(audit):
        raise Reject("verdict_count")
    keep = [
        i
        for i, (support, related) in enumerate(zip(verdict.supported, verdict.on_topic))
        if support and related
    ]
    record.update(
        faithfulness=sum(verdict.supported) / len(audit),
        answer_relevancy=sum(verdict.on_topic) / len(audit),
        complete=verdict.complete,
        supported=verdict.supported,
        on_topic=verdict.on_topic,
        dropped=[i + 1 for i in range(len(audit)) if i not in keep],
    )
    if not keep:
        raise Reject(
            "unsupported_claim" if not any(verdict.supported) else "irrelevant"
        )
    if not verdict.complete:
        raise Reject("incomplete")
    return keep
