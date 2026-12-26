"""Tests for pure-NumPy/MLX Semantic Samplers (ExpressionSampler & IdentitySampler)."""

from __future__ import annotations

import numpy as np
import pytest

from mlx_gnm.shape import (
    Ethnicity,
    Expression,
    ExpressionSampler,
    GNMShapeMLX,
    Gender,
    IdentitySampler,
)


def test_expression_sampler_shapes_and_determinism() -> None:
    sampler = ExpressionSampler()
    e1 = sampler.sample(Expression.HAPPY, num_samples=3, rng=np.random.default_rng(42))
    e2 = sampler.sample("happy", num_samples=3, rng=np.random.default_rng(42))
    assert e1.shape[0] == 3
    assert e1.ndim == 2 and e1.shape[1] > 0
    assert np.all(np.isfinite(e1))
    np.testing.assert_allclose(e1, e2, atol=1e-6)


def test_expression_sampler_blend_and_gnm_compatibility() -> None:
    sampler = ExpressionSampler()
    blended = sampler.blend({Expression.HAPPY: 0.7, "SQUINT": 0.3})
    assert blended.shape[0] == 1
    assert np.all(np.isfinite(blended))

    head = GNMShapeMLX.from_default_head()
    # Pad or slice safely if V3 decoder dim differs from V4 expression_dim
    expr = np.zeros((1, head.expression_dim), dtype=np.float32)
    n = min(head.expression_dim, blended.shape[-1])
    expr[:, :n] = blended[:, :n]
    verts = head(expression=expr)
    assert verts.shape == (1, head.num_vertices, 3)
    assert np.all(np.isfinite(np.asarray(verts)))


def test_identity_sampler_shapes_and_determinism() -> None:
    sampler = IdentitySampler()
    i1 = sampler.sample(Gender.FEMALE, Ethnicity.ASIAN, num_samples=2, rng=np.random.default_rng(7))
    i2 = sampler.sample("female", "asian", num_samples=2, rng=np.random.default_rng(7))
    assert i1.shape[0] == 2
    assert i1.ndim == 2 and i1.shape[1] > 0
    assert np.all(np.isfinite(i1))
    np.testing.assert_allclose(i1, i2, atol=1e-6)
    with pytest.raises(ValueError):
        ExpressionSampler().blend({})
