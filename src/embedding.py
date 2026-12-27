from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
import numpy as np
from .ollama_client import pooled_client

_profile = ContextVar("embedding_profile", default=None)


@contextmanager
def profile_embedding(metrics):
    # An LRU hit bypasses embed() entirely. Keep telemetry local to each request.
    details = {"cache_hit": True}
    token = _profile.set(details)
    try:
        yield
    finally:
        _profile.reset(token)
        metrics["embedding_profile"] = details


class OllamaEmbedding:
    def __init__(self, model: str, host: str, *, client=None):
        self.model = model
        self.client = client if client is not None else pooled_client(host)

    def embed(self, text: str):
        start = perf_counter()
        response = self.client.embed(
            model=self.model,
            input=text,
            keep_alive="24h",
        )
        details = _profile.get()
        if details is not None:
            wall = (perf_counter() - start) * 1000
            details.update(cache_hit=False, client_ms=round(wall, 3))
            for name in ("load_duration", "total_duration", "prompt_eval_duration"):
                value = response.get(name)
                if value is not None:
                    details[name.replace("_duration", "_ms")] = round(
                        value / 1_000_000, 3
                    )
            if "total_ms" in details:
                details["outside_server_ms"] = round(
                    max(0, wall - details["total_ms"]), 3
                )
            if response.get("prompt_eval_count") is not None:
                details["prompt_tokens"] = response.get("prompt_eval_count")
        embeddings = response.get("embeddings", [])
        if not embeddings or not embeddings[0]:
            raise RuntimeError(
                "Ollama returned no embedding. Check that the embedding model is available."
            )
        return embeddings[0]

    def embed_batch(self, texts):
        response = self.client.embed(
            model=self.model,
            input=texts,
            keep_alive="24h",
        )
        embeddings = response.get("embeddings", [])
        if not embeddings:
            raise RuntimeError(
                "Ollama returned no embeddings. Check that the embedding model is available."
            )
        return embeddings

    @staticmethod
    def as_vector(embedding):
        return np.array([embedding]).astype("float32")
