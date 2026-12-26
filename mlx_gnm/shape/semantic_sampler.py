"""Pure-NumPy/MLX semantic samplers for GNM expressions and facial identities.

Loads Google's CVAE decoder `.npz` weights directly without TensorFlow, JAX, or PyTorch.
"""

from __future__ import annotations

from collections.abc import Mapping
import enum
from pathlib import Path

import numpy as np

_DEFAULT_SAMPLER_DIR = (
    Path(__file__).resolve().parents[2]
    / "third_party"
    / "gnm"
    / "gnm"
    / "shape"
    / "data"
    / "semantic_sampler"
)


class Gender(enum.IntEnum):
    FEMALE = 0
    MALE = 1


class Ethnicity(enum.IntEnum):
    MIDDLE_EASTERN = 0
    ASIAN = 1
    WHITE = 2
    BLACK = 3


class Expression(enum.IntEnum):
    SURPRISE = 0
    DISGUST = 1
    SUCK = 2
    COMPRESS_FACE = 3
    STRETCH_FACE = 4
    HAPPY = 5
    SQUINT = 6
    PLATYSMA = 7
    BLOW = 8
    FUNNELER = 9
    SMILE_WIDE = 10
    CORNERS_DOWN = 11
    PUCKER = 12
    WINK_LEFT = 13
    WINK_RIGHT = 14
    MOUTH_LEFT = 15
    MOUTH_RIGHT = 16
    LIPS_ROLL_IN = 17
    SNARL = 18
    TONGUE_CENTER = 19


class _MlpDecoder:
    def __init__(self, model_path: str | Path) -> None:
        p = Path(model_path).expanduser()
        with np.load(p, allow_pickle=False) as data:
            self.latent_dim = int(data["latent_dim"])
            self.condition_dim = int(data["condition_dim"])
            acts = data["activations"]
            self.layers: list[tuple[np.ndarray, np.ndarray, str]] = []
            for i, raw_act in enumerate(acts):
                act = raw_act.decode("utf-8") if isinstance(raw_act, (bytes, np.bytes_)) else str(raw_act)
                w = np.asarray(data[f"kernel_{i}"], dtype=np.float32)
                b = np.asarray(data[f"bias_{i}"], dtype=np.float32)
                self.layers.append((w, b, act))

    def __call__(self, z: np.ndarray, cond: np.ndarray) -> np.ndarray:
        x = np.concatenate([np.asarray(z, dtype=np.float32), np.asarray(cond, dtype=np.float32)], axis=-1)
        for w, b, act in self.layers:
            x = x @ w + b
            if act == "relu":
                x = np.maximum(x, 0.0)
        return x.astype(np.float32)


class ExpressionSampler:
    """Semantic CVAE sampler producing GNM expression vectors from class labels or blends."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        path = Path(model_path) if model_path is not None else (_DEFAULT_SAMPLER_DIR / "expression_decoder_model.npz")
        self._decoder = _MlpDecoder(path)
        self.num_classes = len(Expression)

    def sample(
        self,
        expression: Expression | int | str,
        num_samples: int = 1,
        *,
        z: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        cls_id = Expression[expression.upper()] if isinstance(expression, str) else Expression(int(expression))
        cond = np.zeros((num_samples, self._decoder.condition_dim), dtype=np.float32)
        cond[:, int(cls_id)] = 1.0
        if z is None:
            gen = rng if rng is not None else np.random.default_rng()
            z = gen.normal(0.0, 1.0, size=(num_samples, self._decoder.latent_dim)).astype(np.float32)
        return self._decoder(z, cond)

    def blend(
        self,
        weights: Mapping[Expression | str | int, float],
        num_samples: int = 1,
        *,
        normalize: bool = True,
        z: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        if not weights:
            raise ValueError("weights mapping cannot be empty.")
        cond = np.zeros((num_samples, self._decoder.condition_dim), dtype=np.float32)
        total = float(sum(weights.values()))
        if normalize and total > 0.0:
            scale = 1.0 / total
        else:
            scale = 1.0
        for k, v in weights.items():
            cls_id = Expression[k.upper()] if isinstance(k, str) else Expression(int(k))
            cond[:, int(cls_id)] += float(v) * scale
        if z is None:
            z = np.zeros((num_samples, self._decoder.latent_dim), dtype=np.float32) if rng is None else rng.normal(
                0.0, 1.0, size=(num_samples, self._decoder.latent_dim)
            ).astype(np.float32)
        return self._decoder(z, cond)


class IdentitySampler:
    """Semantic CVAE sampler producing facial identity vectors by gender and ethnicity."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        path = Path(model_path) if model_path is not None else (_DEFAULT_SAMPLER_DIR / "identity_decoder_model.npz")
        self._decoder = _MlpDecoder(path)

    def sample(
        self,
        gender: Gender | int | str,
        ethnicity: Ethnicity | int | str,
        num_samples: int = 1,
        *,
        z: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        g_id = Gender[gender.upper()] if isinstance(gender, str) else Gender(int(gender))
        e_id = Ethnicity[ethnicity.upper()] if isinstance(ethnicity, str) else Ethnicity(int(ethnicity))
        cond = np.zeros((num_samples, self._decoder.condition_dim), dtype=np.float32)
        cond[:, int(g_id)] = 1.0
        cond[:, len(Gender) + int(e_id)] = 1.0
        if z is None:
            gen = rng if rng is not None else np.random.default_rng()
            z = gen.normal(0.0, 1.0, size=(num_samples, self._decoder.latent_dim)).astype(np.float32)
        return self._decoder(z, cond)
