"""Alternate identical embedding calls over two local Ollama addresses."""

from pathlib import Path
import json
import numpy as np
from src.embedding import OllamaEmbedding, profile_embedding
from src.config import Settings


def compare(clients, questions):
    observations = []
    for client in clients.values():
        client.embed("تهيئة القياس")
    for i, q in enumerate(questions):
        pair = {}
        for key in list(clients)[:: (-1 if i % 2 else 1)]:
            m = {}
            with profile_embedding(m):
                vector = clients[key].embed(q)
            pair[key] = vector
            observations.append(dict(pair=i, host=key, **m["embedding_profile"]))
        if not np.allclose(*pair.values(), atol=1e-4):
            raise ValueError("The embedding results differ between hosts")
    summary = {}
    for name in clients:
        rows = [x for x in observations if x["host"] == name]
        stats = {"n": len(rows)}
        for k in ("client_ms", "total_ms", "load_ms", "outside_server_ms"):
            values = [r[k] for r in rows if k in r]
            if values:
                stats[k] = dict(
                    p50=round(float(np.median(values)), 3),
                    p95=round(float(np.percentile(values, 95)), 3),
                )
        summary[name] = stats
    return dict(summary=summary, observations=observations)


if __name__ == "__main__":
    from .benchmark import cases

    clients = {
        h: OllamaEmbedding(Settings.from_root().embedding_model, f"http://{h}:11434")
        for h in ("localhost", "127.0.0.1")
    }
    report = compare(clients, [q for group, q, _ in cases() if group == "topic"])
    dest = Path(__file__).with_name("connection_v7.json")
    dest.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report["summary"], dest)
