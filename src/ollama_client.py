"""One reusable HTTP connection pool per engine, independent of model residency."""

from urllib.parse import urlsplit

import httpx
from ollama import Client


def pooled_client(host, idle_seconds=60):
    if idle_seconds <= 0:
        raise ValueError("The connection lifetime must be positive.")
    local = urlsplit(host).hostname in {"127.0.0.1", "localhost", "::1"}
    return Client(
        host=host,
        timeout=120,
        trust_env=not local,
        limits=httpx.Limits(
            max_connections=8,
            max_keepalive_connections=4,
            keepalive_expiry=idle_seconds,
        ),
    )


def check_models(generator, judge, models):
    ids = {m.model: m.digest for m in models}
    if not ids.get(generator) or not ids.get(judge):
        raise ValueError(
            "Use exact model names from ollama list. Both models must be local."
        )
    if ids[generator] == ids[judge]:
        raise ValueError("A different model digest is required.")
    if any("cloud" in name.lower() for name in (generator, judge)):
        raise ValueError("Use local models.")
    return ids[judge]
