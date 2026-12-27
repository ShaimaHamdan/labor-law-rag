"""Bind claims to retrieved text. Only local records may supply evidence."""

import json
import re
from functools import lru_cache
from pydantic import BaseModel, ConfigDict, Field, create_model
from .retriever import article_matches, clean
from .arabic import analyze, incident_direction
from .quantities import numbers_supported, quantities


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Claim(Strict):
    text: str = Field(min_length=3, max_length=700)
    paragraphs: list[int] = Field(min_length=1, max_length=12)


class Draft(Strict):
    claims: list[Claim] = Field(max_length=12)


class Decision(Strict):
    supported: bool
    on_topic: bool


@lru_cache(maxsize=12)
def verdict_schema(count):
    """The generated grammar requires one decision per claim, keyed by ID."""
    if not 1 <= count <= 12:
        raise ValueError("Expected 1 to 12 claims")
    fields = {f"claim_{i}": (Decision, ...) for i in range(1, count + 1)}
    return create_model("Verdict", __base__=Strict, **fields, complete=(bool, ...))


def unique_fields(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Repeated JSON key")
    return data


class Reject(ValueError):
    pass


def parse(schema, raw):
    try:
        return schema.model_validate(json.loads(raw, object_pairs_hook=unique_fields))
    except (ValueError, TypeError) as exc:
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


def check_numbers(statement, quotes, cited_numbers):
    # Article labels belong to the cited metadata. Do not make their digits
    # available as evidence for an amount, duration or unrelated article.
    text = clean(statement)
    labels = list(article_matches(text))
    if labels:
        # A number after a conjunction could be a duration, even if it
        # happens to equal the number of another article in the question.
        observed = {item for quote in quotes for item in quantities(quote)}
        if any(item[1] and item not in observed for item in quantities(text)):
            raise Reject("unsupported_number")
    for number, (start, end) in reversed(labels):
        if number not in cited_numbers and statement not in quotes:
            raise Reject("unsupported_number")
        text = text[:start] + " " + text[end:]
    if not numbers_supported(text, quotes):
        raise Reject("unsupported_number")


def bind(query, draft, chunks, quotes_only=False):
    if not draft.claims:
        raise Reject("model_abstention")
    catalog = passages(chunks)
    # A list item's legal effect often lives in the introductory paragraph.
    first = {}
    for n, text in catalog.values():
        first.setdefault(n, text)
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
            linked = [quote]
            if first[n].endswith(":") and quote != first[n]:
                linked.insert(0, first[n])
            for line in linked:
                if line not in source["evidence"]:
                    source["evidence"].append(line)
                if line not in quotes:
                    quotes.append(line)
            if n not in refs:
                refs.append(n)
        event = analyze(claim.text)
        if event.incident:
            directions = {incident_direction(quote) for quote in quotes} - {""}
            if not directions or (
                claim.text not in quotes
                and (event.status != "resolved" or directions != {event.actor})
            ):
                raise Reject("unsupported_event")
        check_numbers(
            claim.text, quotes, {chunks[n - 1].get("article_number") for n in refs}
        )
        statement = " ".join(quotes) if quotes_only else claim.text
        audit.append(dict(statement=statement, evidence=quotes))
        lines.append(statement + " " + " ".join(f"[المصدر {n}]" for n in refs))
    return ("\n".join(lines), list(sources.values())), audit


def unique_claims(claims):
    """Keep the first binding for each statement. Never union unverified citations."""
    seen = set()
    result = []
    for claim in claims:
        key = normalize(claim.text)
        if key not in seen:
            seen.add(key)
            result.append(claim)
    return result


def signature(draft):
    # Ignore JSON formatting, presentation, paragraph order and claim order.
    # Changing citation IDs alone cannot rehabilitate a rejected statement.
    return frozenset(normalize(c.text) for c in draft.claims)


def assess(raw, audit, record):
    verdict = parse(verdict_schema(len(audit)), raw)
    decisions = [getattr(verdict, f"claim_{i}") for i in range(1, len(audit) + 1)]
    keep = [i for i, d in enumerate(decisions) if d.supported and d.on_topic]
    supported = [d.supported for d in decisions]
    related = [d.on_topic for d in decisions]
    record.update(
        faithfulness=sum(supported) / len(audit),
        answer_relevancy=sum(related) / len(audit),
        complete=verdict.complete,
        supported=supported,
        on_topic=related,
        dropped=[i + 1 for i in range(len(audit)) if i not in keep],
    )
    if not keep:
        raise Reject("unsupported_claim" if not any(supported) else "irrelevant")
    if not verdict.complete:
        raise Reject("incomplete")
    return keep


def verify_entailment(model, audit, threshold, record):
    """Only cited paragraphs may support a retained claim. Never score the question."""
    from math import isfinite

    scores = []
    record["entailment_scores"] = scores
    for index, item in enumerate(audit, 1):
        premise = " ".join(item["evidence"])
        claim = item["statement"]
        if premise.strip() == claim.strip():
            scores.append(None)  # Complete verbatim evidence, no classifier call.
            continue
        score = model.entailment(premise, claim)
        if not isfinite(score) or not 0 <= score <= 1:
            raise Reject("invalid_entailment_score")
        scores.append(round(score, 6))
        if score == 0.0 or score < threshold:
            record["low_entailment_claim"] = index
            raise Reject("not_entailed")
