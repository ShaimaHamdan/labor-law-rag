"""Combine independent statute and service searches without mixing their evidence."""

from hashlib import sha256

import httpx
from ollama import ResponseError

from .arabic import analyze
from .article_briefs import BRIEFS
from .procedures import search_guides
from .retriever import references, timed

LAW_SEARCH = {
    "77": "التعويض عن إنهاء عقد العمل لسبب غير مشروع",
    "72": "التظلم من قرار توقيع الجزاء التأديبي والاعتراض أمام المحاكم العمالية",
}
REVISIONS = {
    "77": BRIEFS["77"].fingerprint,
    "72": "605e3dbb731d24ca189422d64f69177699f3afb178f98c3146c6dfe97d454963",
}


def source_id(row):
    return row["article_number"] or row["id"]


def _rank(retriever, query, metrics):
    """Rank each rewrite separately. Never log free-form searches or prompts."""
    stage = {}
    try:
        rows = retriever.retrieve(
            query, retriever.candidate_k, mode="hybrid", metrics=stage
        )
    except (httpx.HTTPError, ConnectionError, TimeoutError, ResponseError):
        if retriever.max_distance is not None:
            return []
        rows = [retriever.rows[i].copy() for i in retriever.lexical(query)]
        stage["route"] = "bm25"
    ranked = retriever.rerank_context(query, rows, stage)
    metrics.setdefault("search_routes", []).append(stage["route"])
    for name in ("embedding_ms", "bm25_ms", "faiss_ms", "cross_encoder_ms"):
        if name in stage:
            metrics[name] = round(metrics.get(name, 0) + stage[name], 3)
    return [
        row
        for row in ranked
        if stage.get("relevance_scores", {}).get(row["article_number"], 1)
        >= retriever.min_relevance
    ]


def general_context(retriever, query, plan, metrics, k):
    """Reserve a place for each subquestion and the original search."""
    searches = list(dict.fromkeys([*plan.searches, analyze(query).search]))
    groups = [_rank(retriever, phrase, metrics) for phrase in searches]
    chosen = {}
    for depth in range(max(map(len, groups), default=0)):
        for group in groups:
            if depth < len(group):
                row = group[depth]
                chosen.setdefault(row["article_number"], row)
                if len(chosen) == k:
                    return list(chosen.values())
    return list(chosen.values())


def _provision(retriever, query, plan, metrics):
    n = plan.article
    if references(query):
        # An explicit reference cannot be outvoted by similar articles.
        if references(query) != [n]:
            return None
        rows = retriever.retrieve(query, 1, mode="adaptive")
        metrics["search_routes"] = ["number"]
    else:
        rows = _rank(retriever, LAW_SEARCH[n], metrics)
    for row in rows:
        if row["article_number"] != n or row["repealed"] or "context_lines" in row:
            continue
        lines = [line.strip() for line in row["text"].splitlines()]
        if (
            sha256("\n".join(lines).encode()).hexdigest() != REVISIONS[n]
            or row["source_url"] != "https://www.hrsd.gov.sa/node/5576001"
        ):
            return None
        return dict(row, article=row["sequence"], citation=1, evidence=lines[1:])
    return None


def dispute_answer(retriever, query, plan, metrics, quotes_only):
    """Never use the model's proposed phrasing as the user's answer."""
    metrics.update(route="dispute", retrieved=[], attempts=[])
    if plan.clarify:
        metrics["outcome"] = "clarification"
        return (
            "هل تسأل عن إنهاء عقد العمل أم الاعتراض على جزاء تأديبي؟ اذكر ما ورد في القرار دون بيانات شخصية.",
            [],
        )
    sections, sources = [], []
    if plan.article:
        law = _provision(retriever, query, plan, metrics)
        if law is None:
            metrics["outcome"] = "insufficient_evidence"
            return (
                "تعذّر التحقق من نص المادة المطلوبة في النسخة المحلية. راجع النص الرسمي قبل تطبيقها.",
                [],
            )
        sources.append(law)
        if quotes_only or plan.article == "72":
            sections.append(f"{law['text']} [المصدر 1]")
        else:
            brief = BRIEFS[plan.article]
            sections.append(
                f"المادة {plan.article} — {brief.heading} [المصدر 1]\n{brief.summary}\n"
                "لا يكفي وصف الفصل بالتعسفي للجزم باستحقاق التعويض. راجع سبب الإنهاء المكتوب ونوع العقد وبند التعويض إن وجد."
            )
    if plan.procedures and not quotes_only:
        with timed(metrics, "procedure_ms"):
            guides = search_guides(plan.searches, retriever, metrics)
        for doc in guides:
            i = len(sources) + 1
            lines = doc["text"].splitlines()[1:]
            sources.append(
                dict(doc, article=doc["sequence"], citation=i, evidence=lines)
            )
            sections.append(f"{doc['sequence']} [المصدر {i}]\n" + "\n".join(lines))
    metrics["retrieved"] = [source_id(row) for row in sources]
    if plan.procedures and not any(
        s.get("source_type") == "procedure" for s in sources
    ):
        metrics["outcome"] = "partial" if sources else "insufficient_evidence"
        sections.append(
            "وضع الاقتباس الحرفي لا يعرض ملخصات أدلة الخدمات."
            if quotes_only
            else "تعذّر توثيق خطوات المطالبة من أدلة الخدمات المحلية. راجع الدليل الرسمي."
        )
    else:
        metrics["outcome"] = "verified_dispute"
    return "\n\n".join(sections), sources
