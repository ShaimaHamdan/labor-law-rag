import re
import logging
from collections import OrderedDict
from threading import Lock
from hashlib import sha256
from time import perf_counter
from .config import Settings
from .data_loader import JsonlDataLoader
from .embedding import OllamaEmbedding
from .llm import INSUFFICIENT_ANSWER, OllamaLLM
from .retriever import Retriever, timed
from .vector_store import FaissVectorStore


def validate(answer, chunks, quotes_only=False):
    used = {}
    lines = []
    for line in answer.strip().splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"(.+?)\s*\[المصدر\s+(\d+)\]\s*\|\s*(.+)", line.strip())
        if not match:
            return INSUFFICIENT_ANSWER, []
        claim, n, quote = match[1].strip(), int(match[2]), match[3].strip()
        if not claim or "[" in claim or "]" in claim:
            return INSUFFICIENT_ANSWER, []
        if not 1 <= n <= len(chunks):
            return INSUFFICIENT_ANSWER, []
        row = chunks[n - 1]
        norm = lambda x: " ".join(x.split())
        if not quote or norm(quote) not in {
            norm(p) for p in row["text"].splitlines()[1:] if p.strip()
        }:
            return INSUFFICIENT_ANSWER, []
        # A quoted paragraph must exist, and generated numbers must appear there.
        digits = lambda s: {int(x) for x in re.findall(r"\d+", s)}
        if not digits(claim) <= digits(quote):
            return INSUFFICIENT_ANSWER, []
        used.setdefault(n, dict(row, citation=n, article=row["sequence"], evidence=[]))[
            "evidence"
        ].append(quote)
        lines.append(f"{quote if quotes_only else claim} [المصدر {n}]")
    if not used:
        return INSUFFICIENT_ANSWER, []
    return "\n".join(lines), list(used.values())


class RAG:
    def __init__(self, settings=None):
        self.settings = s = settings or Settings.from_root()
        self.llm = OllamaLLM(s.llm_model, s.ollama_host, s.max_output_tokens)
        self.retriever = r = Retriever(
            FaissVectorStore(s.index_file),
            JsonlDataLoader(s.metadata_file),
            OllamaEmbedding(s.embedding_model, s.ollama_host),
            self.llm,
            self.llm,
            s.candidate_k,
        )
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

    def _answer(self, query, progress_callback):
        m = {}
        with timed(m, "retrieval_ms"):
            chunks = self.retriever.retrieve(
                query,
                self.settings.top_k,
                metrics=m,
                progress_callback=progress_callback,
            )
        if chunks and (
            any(x["repealed"] for x in chunks)
            or (
                m["route"] == "number"
                and re.fullmatch(
                    r"(?:اعرض|أعرض|هات|نص|أعطني|اعطني|\s|المادة|المادتين|المادتان|و|،|,|رقم|[()\d؟]|مكرر)+",
                    query,
                )
            )
        ):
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
        with timed(m, "generation_ms"):
            answer = self.llm.generate_answer(query, chunks)
        with timed(m, "validation_ms"):
            result = validate(answer, chunks, self.settings.quotes_only)
        return result, m

    def query(self, query, progress_callback=None, metrics=None):
        start = perf_counter()
        key = " ".join(query.split())
        if progress_callback:
            progress_callback(10)
        if self.signature() != self.version:
            raise RuntimeError("Restart the application after replacing data or index")
        digest = sha256(key.encode()).digest()
        with self.lock:
            hit = digest in self.cache
            if hit:
                result = self.cache[digest]
                self.cache.move_to_end(digest)
        if not hit:
            result, stages = self._answer(key, progress_callback)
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
