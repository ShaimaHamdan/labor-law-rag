"""Explicit, versioned installation of local CPU models. No downloads at query time."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import httpx

DIRECTORY = Path(__file__).resolve().parents[1] / ".models" / "v6"
# The revisions also fix tokenization, padding and the NLI label order.
ARTIFACTS = {
    "ce": (
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "1427fd652930e4ba29e8149678df786c240d8825",
        {
            "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
            "onnx/model_quint8_avx2.onnx": "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
        },
    ),
    "nli": (
        "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c",
        {
            "tokenizer.json": "3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810",
            "onnx/model_quantized.onnx": "27c39e884c14b03cf46cfc5485971b6db70ff330220d93dfe729c63fde43af0e",
        },
    ),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def install(root=DIRECTORY):
    for name, (repo, revision, files) in ARTIFACTS.items():
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        for remote, expected in files.items():
            dest = folder / Path(remote).name
            if dest.is_file() and digest(dest) == expected:
                continue
            print("Downloading", repo, remote, flush=True)
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{remote}"
            with NamedTemporaryFile(dir=folder, delete=False) as temp:
                staging = Path(temp.name)
            try:
                with httpx.stream(
                    "GET", url, follow_redirects=True, timeout=120
                ) as response:
                    response.raise_for_status()
                    with staging.open("wb") as out:
                        for block in response.iter_bytes(1024 * 1024):
                            out.write(block)
                if digest(staging) != expected:
                    raise ValueError(f"Unexpected file checksum for {remote}")
                os.replace(staging, dest)
            finally:
                staging.unlink(missing_ok=True)
    (root / "READY").write_text("v6\n", encoding="ascii")


if __name__ == "__main__":
    import onnxruntime, tokenizers

    install()
    print("Models verified", DIRECTORY)
