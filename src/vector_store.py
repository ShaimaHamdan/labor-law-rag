import faiss
import numpy as np
from threading import Lock
from pathlib import Path
from tempfile import NamedTemporaryFile


class FaissVectorStore:
    def __init__(self, index_file):
        self.index_file = Path(index_file)
        self._index = None
        self.lock = Lock()

    def save(self, vectors, kind="flat"):
        self.build([vectors], kind)

    def build(self, batches, kind="flat"):
        if kind not in ("flat", "hnsw"):
            raise ValueError("Invalid index type")
        index = None
        for batch in batches:
            vectors = np.ascontiguousarray(batch, dtype=np.float32)
            if vectors.ndim != 2 or not vectors.size or not np.isfinite(vectors).all():
                raise ValueError("Invalid embedding batch")
            if index is None:
                d = vectors.shape[1]
                if kind == "hnsw":
                    index = faiss.IndexHNSWFlat(d, 32)
                    index.hnsw.efConstruction = 200
                    index.hnsw.efSearch = 64
                else:
                    index = faiss.IndexFlatL2(d)
            if vectors.shape[1] != index.d:
                raise ValueError("Dimension mismatch")
            index.add(vectors)
        if index is None:
            raise ValueError("Empty corpus")
        with NamedTemporaryFile(dir=self.index_file.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            with temp.open("wb") as output:
                writer = faiss.PyCallbackIOWriter(output.write)
                faiss.write_index(index, writer)
            with self.lock:
                temp.replace(self.index_file)
                self._index = index
        finally:
            temp.unlink(missing_ok=True)

    def search(self, vector, k, expected_count=None):
        with self.lock:
            if self._index is None:
                with self.index_file.open("rb") as f:
                    self._index = faiss.read_index(faiss.PyCallbackIOReader(f.read))
            index = self._index
        if expected_count is not None and expected_count != index.ntotal:
            raise ValueError("Metadata and FAISS counts differ")
        if (
            vector.ndim != 2
            or not vector.size
            or vector.shape[1] != index.d
            or not np.isfinite(vector).all()
        ):
            raise ValueError("Invalid query embedding")
        return index.search(vector, k)
