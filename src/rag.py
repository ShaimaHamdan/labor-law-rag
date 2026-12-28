import re
import logging
from collections import OrderedDict
from threading import Lock
from hashlib import sha256
from time import perf_counter
from .config import Settings
from .arabic import analyze, incident_answer
from .article_briefs import article_overview
from .topic_excerpts import topic_excerpt
from . import separation, settlement, query_plan, planned_retrieval, procedures
from .pair_models import load_model
from .ollama_client import check_models, pooled_client
from .data_loader import JsonlDataLoader
from .embedding import OllamaEmbedding
from .llm import INSUFFICIENT_ANSWER, OllamaLLM, track_calls
from .retriever import Retriever, references, timed
from .vector_store import FaissVectorStore


from .context import ContextPlanner, CLAIM_LIMITS, intent, is_comparison
from .evidence import (
    Draft,
    Reject,
    parse,
    bind,
    assess,
    signature,
    unique_claims,
    verify_entailment,
)


class RAG:
    def __init__(self, settings=None):
        self.settings = s = settings or Settings.from_root()
        client = pooled_client(s.ollama_host, s.pool_idle_seconds)
        self.llm = OllamaLLM(
            s.llm_model, s.ollama_host, s.max_output_tokens, client=client
        )
        self.reviewer = self.llm
        self.review_digest = None
        if s.review_model:
            self.review_digest = check_models(
                s.llm_model, s.review_model, client.list().models
            )
            self.reviewer = OllamaLLM(s.review_model, s.ollama_host, client=client)
        self.embedder = OllamaEmbedding(s.embedding_model, s.ollama_host, client=client)
        self.retriever = r = Retriever(
            FaissVectorStore(s.index_file),
            JsonlDataLoader(s.metadata_file),
            self.embedder,
            self.llm,
            self.llm,
            s.candidate_k,
        )
        self.planner = ContextPlanner(r.rows)
        self.nli = None
        r.min_relevance = s.min_relevance
        if s.models_dir is not None:
            r.cross_encoder = load_model(s.models_dir, "ce")
            self.nli = load_model(s.models_dir, "nli")
        r.rewrite = s.rewrite
        r.max_distance = s.max_distance
        if s.reranker_path:
            from sentence_transformers import CrossEncoder

            r.reranker = CrossEncoder(s.reranker_path, local_files_only=True)
        self.cache = OrderedDict()
        self.lock = Lock()
        self.version = self.signature()

    def signature(self):
        return tuple(
            (f.stat().st_mtime_ns, f.stat().st_size)
            for f in (self.settings.metadata_file, self.settings.index_file)
        )

    def prepare_context(self, query, candidates, metrics):
        route = metrics.get("route")
        if route in {"incident", "settlement"}:
            return candidates
        search = analyze(query).search
        chunks = self.planner.prepare(
            search if metrics.get("query_rewritten") else query,
            candidates,
            metrics,
            allow_supplement=route not in {"hybrid", "hybrid_fallback"}
            and self.settings.max_distance is None,
        )
        metrics["pre_rank_articles"] = metrics["context_articles"]
        ranked = self.retriever.rerank_context(search, chunks, metrics)
        metrics["context_articles"] = [x["article_number"] for x in ranked]
        if not ranked:
            metrics["context_chars"] = 0
        return ranked

    def _answer(self, query, progress_callback, raw_trace):
        m = {}
        if pending := separation.clarify(query):
            return pending.answer(m), m
        if self.settings.retrieval_mode in {"adaptive", "hybrid"}:
            plan = query_plan.route(query, self.llm, m)
            if plan:
                if progress_callback:
                    progress_callback(35)
                with timed(m, "retrieval_ms"):
                    if plan.clarify or plan.article or plan.procedures:
                        result = planned_retrieval.dispute_answer(
                            self.retriever, query, plan, m, self.settings.quotes_only
                        )
                        return result, m
                    chunks = planned_retrieval.general_context(
                        self.retriever, query, plan, m, self.settings.top_k
                    )
                m.update(
                    route="planned", retrieved=[row["article_number"] for row in chunks]
                )
                if progress_callback:
                    progress_callback(75)
                return self.compose(query, chunks, m, raw_trace), m
        with timed(m, "retrieval_ms"):
            chunks = self.retriever.retrieve(
                query,
                self.settings.top_k,
                metrics=m,
                mode=self.settings.retrieval_mode,
                progress_callback=progress_callback,
            )
        with timed(m, "context_ms"):
            chunks = self.prepare_context(query, chunks, m)
        m["retrieved"] = [x["article_number"] for x in chunks]
        if chunks and (
            any(x["repealed"] for x in chunks)
            or (
                m["route"] == "number"
                and re.fullmatch(
                    r"(?:اعرض|أعرض|هات|نص|أعطني|اعطني|\s|المادة|المادتين|المادتان|و|،|,|رقم|[()\d؟]|مكرر)+",
                    query.rstrip(".؟?"),
                )
            )
        ):
            m["outcome"] = "direct"
            sources = [
                dict(x, article=x["sequence"], citation=i)
                for i, x in enumerate(chunks, 1)
            ]
            return (
                "\n".join(f"{x['text']} [المصدر {x['citation']}]" for x in sources),
                sources,
            ), m
        if progress_callback:
            progress_callback(75)
        return self.compose(query, chunks, m, raw_trace), m

    def _review(self, query, audit, chunks, record, raw):
        """Retry only the reviewer when the schema fails. Never vote twice on a valid rejection."""
        for repair in ((False, True) if record["attempt"] == 1 else (False,)):
            key = "verdict_repair" if repair else "verdict"
            raw[key] = self.reviewer.verify(query, audit, chunks, repair=repair)
            try:
                return assess(raw[key], audit, record)
            except Reject as exc:
                if str(exc) != "invalid_verdict" or repair:
                    raise
                record["verification_retry"] = "invalid_verdict"

    def compose(self, query, chunks, m, raw_trace=None):
        # The public generate_answer helper can be given preselected articles.
        if pending := separation.clarify(query):
            return pending.answer(m)
        m["reviewer"] = self.reviewer.model
        m["independent_review"] = self.review_digest is not None
        m["attempts"] = []
        info = analyze(query)
        if info.incident:
            answer = incident_answer(query, info, chunks, m)
            if answer is not None:
                return answer
            m["outcome"] = "insufficient_evidence"
            return INSUFFICIENT_ANSWER, []
        if not chunks:
            m["outcome"] = "low_confidence" if "low_confidence" in m else "no_results"
            return INSUFFICIENT_ANSWER, []
        if m.get("route") == "settlement":
            reply = settlement.answer(query, chunks, self.settings.quotes_only)
            if reply is None:
                m["outcome"] = "insufficient_evidence"
                return INSUFFICIENT_ANSWER, []
            m["outcome"] = "settlement"
            return reply
        if m.get("route") in {"dense", "hybrid", "hybrid_fallback"}:
            excerpt = topic_excerpt(
                query, chunks, m.get("relevance_scores"), self.settings.min_relevance
            )
            if excerpt is not None:
                m["outcome"] = "topic_excerpt"
                return excerpt
        if m.get("route") == "number" and not self.settings.quotes_only:
            overview = article_overview(query, chunks)
            if overview is not None:
                m["outcome"] = "article_overview"
                return overview
        required = set(references(query)) if is_comparison(query) else set()
        feedback = None
        previous = None
        preserved = []
        limit = CLAIM_LIMITS[intent(query)]
        for number in (1, 2):
            record = {"attempt": number}
            m["attempts"].append(record)
            draft = None
            raw = {}
            if raw_trace is not None:
                raw_trace.append(raw)
            try:
                with timed(record, "generation_ms"), track_calls(record):
                    raw["draft"] = self.llm.generate_answer(query, chunks, feedback)
                with timed(record, "validation_ms"):
                    if any(
                        c.get("done_reason") == "length"
                        for c in record.get("calls", [])
                    ):
                        raise Reject("truncated_draft")
                    draft = parse(Draft, raw["draft"])
                    if not draft.claims:
                        raise Reject("model_abstention")
                    # A repair may return a whole corrected answer instead of a patch.
                    # A clean subset must still pass an explicit completeness check.
                    combined = preserved + draft.claims
                    unique = unique_claims(combined)
                    record["deduplicated"] = len(combined) - len(unique)
                    if len(unique) > limit:
                        raise Reject("excess_claims")
                    draft = Draft(claims=unique)
                    if previous and signature(draft) == previous:
                        raise Reject("duplicate_retry")
                    if preserved:
                        record["preserved_count"] = len(preserved)
                    result, audit = bind(
                        query, draft, chunks, self.settings.quotes_only
                    )
                with timed(record, "verification_ms"), track_calls(record):
                    keep = self._review(query, audit, chunks, record, raw)
                    if record["dropped"]:
                        filtered = Draft(claims=[draft.claims[i] for i in keep])
                        if previous and signature(filtered) == previous:
                            raise Reject("duplicate_retry")
                        result, _ = bind(
                            query, filtered, chunks, self.settings.quotes_only
                        )
                    if len(required) > 1 and not required.issubset(
                        source.get("article_number") for source in result[1]
                    ):
                        raise Reject("incomplete")
                    if self.nli is not None:
                        with timed(record, "entailment_ms"):
                            verify_entailment(
                                self.nli,
                                [audit[i] for i in keep],
                                self.settings.min_entailment,
                                record,
                            )
                    record["returned_claims"] = len(keep)
                    if preserved:
                        record["recovered"] = sum(i < len(preserved) for i in keep)
                record["outcome"] = m["outcome"] = "accepted"
                return result
            except Reject as exc:
                reason = str(exc)
                record["outcome"] = m["outcome"] = reason
                feedback = {"reason": reason, "claim_limit": limit}
                if len(required) > 1:
                    feedback["required_articles"] = sorted(required)
                if draft is not None:
                    previous = signature(draft)
                    if reason == "incomplete" and record.get("dropped"):
                        preserved = [
                            c
                            for i, c in enumerate(draft.claims, 1)
                            if i not in record["dropped"]
                        ]
                    feedback["preserved"] = [c.model_dump() for c in preserved]
                    feedback["prior_claims"] = draft.model_dump()["claims"]
                    feedback["remove_or_repair"] = record.get("dropped", [])
                    feedback["unsupported"] = [
                        i + 1
                        for i, ok in enumerate(record.get("supported", []))
                        if not ok
                    ]
                    feedback["off_topic"] = [
                        i + 1
                        for i, ok in enumerate(record.get("on_topic", []))
                        if not ok
                    ]
                logging.getLogger(__name__).info(
                    "Rejected attempt %s: %s", number, reason
                )
                if (
                    reason in {"model_abstention", "invalid_verdict"}
                    or "verification_retry" in record
                ):
                    break
            except Exception:
                logging.getLogger(__name__).error(
                    "Inference failure at attempt %s", number
                )
                raise
            finally:
                for key in ("generation_ms", "validation_ms", "verification_ms"):
                    m[key] = round(m.get(key, 0) + record.get(key, 0), 3)
        return INSUFFICIENT_ANSWER, []

    def query(
        self,
        query,
        progress_callback=None,
        metrics=None,
        *,
        raw_trace=None,
        use_cache=True,
    ):
        start = perf_counter()
        key = " ".join(query.split())
        if progress_callback:
            progress_callback(10)
        if self.signature() != self.version:
            raise RuntimeError("Restart the application after replacing data or index")
        # Changing the service summaries must invalidate prior answers without
        # disabling ordinary article lookups if the guide file goes missing.
        try:
            revision = procedures.FILE.stat().st_mtime_ns
        except OSError:
            revision = None
        digest = (sha256(key.encode()).digest(), revision)
        with self.lock:
            hit = use_cache and digest in self.cache
            if hit:
                result = self.cache[digest]
                self.cache.move_to_end(digest)
        if not hit:
            result, stages = self._answer(key, progress_callback, raw_trace)
        if (
            not hit
            and use_cache
            and stages["outcome"]
            in (
                "direct",
                "accepted",
                "verified_excerpt",
                "article_overview",
                "topic_excerpt",
                "settlement",
                "verified_dispute",
            )
        ):
            with self.lock:
                self.cache[digest] = result
                while len(self.cache) > self.settings.cache_size:
                    self.cache.popitem(last=False)
        m = dict(cache_hit=hit, total_ms=round((perf_counter() - start) * 1000, 3))
        if not hit:
            m.update(stages)
        if metrics is not None:
            metrics.update(m)
        logging.getLogger(__name__).info("RAG timings %s", m)
        if progress_callback:
            progress_callback(100)
        return result
