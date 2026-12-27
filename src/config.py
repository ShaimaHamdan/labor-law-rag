from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    project_root: Path
    chunks_file: Path
    index_file: Path
    metadata_file: Path
    embedding_model: str = "qwen3-embedding:0.6b"
    llm_model: str = "qwen3:8b"
    ollama_host: str = "http://127.0.0.1:11434"
    top_k: int = 5
    candidate_k: int = 15
    max_output_tokens: int = 1280
    cache_size: int = 32
    quotes_only: bool = False
    retrieval_mode: str = "adaptive"
    rewrite: bool = False
    max_distance: float | None = None
    reranker_path: str | None = None

    pool_idle_seconds: float = 60
    review_model: str | None = None

    models_dir: Path | None = None
    min_relevance: float = 0.005
    min_entailment: float = 0.5

    def __post_init__(self):
        if not (0 <= self.min_relevance <= 1 and 0 <= self.min_entailment <= 1):
            raise ValueError("Confidence thresholds must be in [0,1].")

    @classmethod
    def for_app(cls):
        from .local_models import DIRECTORY

        settings = cls.from_root()
        return (
            replace(settings, models_dir=DIRECTORY)
            if (DIRECTORY / "READY").is_file()
            else settings
        )

    @classmethod
    def from_root(cls, project_root: Path | None = None):
        root = (project_root or Path(__file__).resolve().parent.parent).resolve()
        return cls(
            project_root=root,
            chunks_file=root / "chunks.jsonl",
            index_file=root / "faiss_index.bin",
            metadata_file=root / "metadata.jsonl",
        )
