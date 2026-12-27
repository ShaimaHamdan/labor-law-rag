"""CPU-only inference for the two pinned Arabic-capable pair classifiers."""

from functools import lru_cache
import numpy as np

from .local_models import ARTIFACTS, digest


class PairModel:
    def __init__(self, root, name):
        from tokenizers import Tokenizer
        import onnxruntime as ort

        # V7 loads verified models locally, with runtime telemetry disabled.
        ort.disable_telemetry_events()
        self.name = name
        folder = root / name
        for remote, expected in ARTIFACTS[name][2].items():
            path = folder / remote.split("/")[-1]
            if digest(path) != expected:
                raise ValueError(
                    f"Invalid local model file {path.name}. Run python -m src.local_models."
                )
            if remote.endswith(".onnx"):
                weights = path
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.pad = 1 if name == "ce" else 0
        if name == "ce":
            self.tokenizer.enable_truncation(max_length=384)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(weights), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.inputs = {x.name for x in self.model.get_inputs()}

    def logits(self, pairs):
        encoded = [self.tokenizer.encode(a, b) for a, b in pairs]
        width = max(len(e.ids) for e in encoded)
        if width > 512:
            raise OverflowError("Evidence exceeds the NLI window")
        inputs = {}
        for key, attr, fill in (
            ("input_ids", "ids", self.pad),
            ("attention_mask", "attention_mask", 0),
            ("token_type_ids", "type_ids", 0),
        ):
            if key in self.inputs:
                inputs[key] = np.asarray(
                    [getattr(e, attr) + [fill] * (width - len(e.ids)) for e in encoded],
                    dtype=np.int64,
                )
        scores = self.model.run(None, inputs)[0]
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite pair model score")
        return scores

    def predict(self, pairs):
        if self.name != "ce":
            raise ValueError("Use a relevance model for reranking")
        scores = []
        for start in range(0, len(pairs), 4):
            logits = self.logits(pairs[start : start + 4])[:, 0]
            scores.extend((1 / (1 + np.exp(-np.clip(logits, -40, 40)))).tolist())
        return scores

    def entailment(self, premise, statement):
        if self.name != "nli":
            raise ValueError("Use an NLI model for evidence checks")
        try:
            logits = self.logits([(premise, statement)])[0]
        except OverflowError:
            # Never verify against a truncated clause, even with a zero cutoff.
            return 0.0
        p = np.exp(logits - logits.max())
        return float(p[0] / p.sum())


@lru_cache(maxsize=2)
def load_model(root, name):
    return PairModel(root, name)
