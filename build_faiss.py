# build_faiss.py
# Builds FAISS index using Qwen embeddings + your chunks.jsonl

from tqdm import tqdm
import json

from src.config import Settings
from src.data_loader import JsonlDataLoader
from src.embedding import OllamaEmbedding
from src.vector_store import FaissVectorStore

SETTINGS = Settings.from_root()
CHUNKS_FILE = SETTINGS.chunks_file
INDEX_FILE = SETTINGS.index_file
META_FILE = SETTINGS.metadata_file
embedder = OllamaEmbedding(SETTINGS.embedding_model, SETTINGS.ollama_host)


# ----------------------------
# Ollama client
# ----------------------------
def load_chunks():
    return JsonlDataLoader(CHUNKS_FILE).load()


# ----------------------------
# Get embeddings in batches
# ----------------------------
def embed_batch(batch_texts):
    return embedder.embed_batch(batch_texts)


# ----------------------------
# Main build
# ----------------------------
def main():
    import argparse
    from src.retriever import TITLES

    parser = argparse.ArgumentParser()
    parser.add_argument("--index", choices=["flat", "hnsw"], default="flat")
    args = parser.parse_args()
    chunks = load_chunks()
    titles = [x["sequence"].strip(" :") for x in chunks]
    if set(titles) - TITLES.keys() or len(set(titles)) != len(titles):
        raise ValueError("Review titles and article numbers before reindexing.")

    def batches():
        for start in tqdm(range(0, len(chunks), 50)):
            texts = [x["text"] for x in chunks[start : start + 50]]
            batch = embed_batch(texts)
            if len(batch) != len(texts):
                raise ValueError("Incomplete embedding batch")
            yield batch

    tmp = META_FILE.with_suffix(".jsonl.tmp")
    try:
        with tmp.open("w", encoding="utf8") as f:
            for x in chunks:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        FaissVectorStore(INDEX_FILE).build(batches(), args.index)
        tmp.replace(META_FILE)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
