"""Head-to-head benchmark: Pure MLX (Metal GPU) vs LiteRT + JAX/NumPy (CPU).

Runs inside ``.venv-mlx`` and shells out to ``.venv-ref/bin/python`` for the
reference LiteRT / JAX / NumPy CPU timings. Writes measured numbers to
``benchmarks/results_m3max.json``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess
import time
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_gnm.fitter import (
    MLXFitter,
    StageConfig,
    build_face_loss,
    project_pinhole,
    warmup_cosine_schedule,
)
from mlx_gnm.models.glr_mlx import GLRMLX, compute_roi_from_box, extract_roi_image
from mlx_gnm.models.gmr_mlx import GMRMLX
from mlx_gnm.models.openxr_mlx import OpenXRMapperMLX
from mlx_gnm.shape import GNMShapeMLX

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
GOLDEN_DIR = REPO_ROOT / "golden"
REF_PYTHON = REPO_ROOT / ".venv-ref" / "bin" / "python"
GNM_HEAD_NPZ = Path.home() / ".cache" / "gnm" / "models" / "v4_0" / "gnm_head.npz"
OUT_JSON = REPO_ROOT / "benchmarks" / "results_m3max.json"


def _median_ms(fn, *, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(samples))


def _load_source_tflite(model_name: str) -> str:
    graph_path = ARTIFACTS_DIR / model_name / "graph.json"
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    return str(graph["source_tflite"])


def _load_landmark_indices() -> np.ndarray:
    meta_path = ARTIFACTS_DIR / "glr_vit_large" / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return np.asarray(
        meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"],
        dtype=np.int32,
    )


def _crop_for_model(image: np.ndarray, golden_glr: dict[str, np.ndarray], model_obj) -> np.ndarray:
    src_tl, src_sz = compute_roi_from_box(
        golden_glr["box_center"],
        golden_glr["box_size"],
        roi_size=model_obj.roi_size,
        expansion_factor=model_obj.expansion_factor,
    )
    crop, _ = extract_roi_image(
        image,
        src_tl,
        src_sz,
        dst_size=model_obj.roi_size,
        border_mode=model_obj.border_mode,
    )
    return crop


def _pixel_rmse(pred_2d: np.ndarray, target_2d: np.ndarray, weights: np.ndarray) -> float:
    diff = pred_2d - target_2d
    dist_sq = np.sum(diff * diff, axis=-1)
    valid = weights > 0
    return float(np.sqrt(np.mean(dist_sq[valid])))


def _run_ref_benchmarks(crops: dict[str, np.ndarray], cam_crop: np.ndarray, expr_in: np.ndarray) -> dict[str, Any]:
    """Run LiteRT CPU + NumPy CPU + JAX CPU benchmarks in ``.venv-ref``."""
    import tempfile

    tflites = {
        name: _load_source_tflite(name)
        for name in ("openxr_expression_mapper", "glr_edge_xxs", "glr_vit_large", "gmr_vit_large")
    }
    with tempfile.TemporaryDirectory() as tmp:
        in_npz = Path(tmp) / "inputs.npz"
        np.savez(
            in_npz,
            expr_in=expr_in.reshape(1, 383).astype(np.float32),
            glr_edge_crop=crops["glr_edge_xxs"][None, ...],
            glr_vit_crop=crops["glr_vit_large"][None, ...],
            gmr_vit_crop=crops["gmr_vit_large"][None, ...],
            cam_crop=cam_crop.reshape(1, 3, 3).astype(np.float32),
        )
        script = f"""
import json, time
import numpy as np
import jax, jax.numpy as jnp
from ai_edge_litert.interpreter import Interpreter
from gnm.shape import gnm_numpy, gnm_jax

def median_ms(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    vals = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        vals.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(vals))

d = np.load({str(in_npz)!r})
tflites = {json.dumps(tflites)}
res = {{}}

def bench_tflite(path, sig_name, inputs, warmup, iters):
    interp = Interpreter(model_path=path)
    sig_list = interp.get_signature_list()
    if sig_list:
        chosen = sig_name if sig_name is not None else next(iter(sig_list.keys()))
        runner = interp.get_signature_runner(chosen)
        return median_ms(lambda: runner(**inputs), warmup=warmup, iters=iters)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    arr = next(iter(inputs.values()))
    def _run():
        interp.set_tensor(in_det["index"], arr)
        interp.invoke()
    return median_ms(_run, warmup=warmup, iters=iters)

# OpenXR Mapper (LiteRT CPU)
interp_ox = Interpreter(model_path=tflites["openxr_expression_mapper"])
sig_list_ox = interp_ox.get_signature_list()
if sig_list_ox:
    sig_ox = next(iter(sig_list_ox.keys()))
    ox_in_name = sig_list_ox[sig_ox]["inputs"][0]
    ox_inputs = {{ox_in_name: d["expr_in"]}}
else:
    sig_ox = None
    ox_inputs = {{"input": d["expr_in"]}}
res["openxr_litert_cpu_ms"] = bench_tflite(
    tflites["openxr_expression_mapper"], sig_ox, ox_inputs, warmup=5, iters=30
)

# GLR edge_xxs (LiteRT CPU)
res["glr_edge_xxs_litert_cpu_ms"] = bench_tflite(
    tflites["glr_edge_xxs"], None, {{"image": d["glr_edge_crop"]}}, warmup=2, iters=10
)

# GLR vit_large (LiteRT CPU)
res["glr_vit_large_litert_cpu_ms"] = bench_tflite(
    tflites["glr_vit_large"], None, {{"image": d["glr_vit_crop"]}}, warmup=1, iters=3
)

# GMR vit_large (LiteRT CPU)
res["gmr_vit_large_litert_cpu_ms"] = bench_tflite(
    tflites["gmr_vit_large"],
    "inference_with_camera_to_image",
    {{"color_image": d["gmr_vit_crop"], "camera_to_image": d["cam_crop"]}},
    warmup=1,
    iters=3,
)

# GNMShape (NumPy CPU & JAX CPU jit)
gnm_path = {str(GNM_HEAD_NPZ)!r}
gn = gnm_numpy.GNM.from_custom_file(gnm_path)
gj = gnm_jax.GNM.from_custom_file(gnm_path)
rng = np.random.default_rng(0)
res["gnm_shape"] = {{}}
for bs in (1, 16):
    i_np = rng.normal(size=(bs, gn.identity_dim)).astype(np.float32)
    e_np = rng.normal(size=(bs, gn.expression_dim)).astype(np.float32)
    r_np = rng.uniform(-0.2, 0.2, size=(bs, gn.num_joints, 3)).astype(np.float32)
    t_np = rng.uniform(-0.1, 0.1, size=(bs, 3)).astype(np.float32)
    np_ms = median_ms(lambda: gn(i_np, e_np, r_np, t_np), warmup=2, iters=10)
    i_j, e_j, r_j, t_j = jnp.asarray(i_np), jnp.asarray(e_np), jnp.asarray(r_np), jnp.asarray(t_np)
    fj = jax.jit(lambda a, b, c, t: gj(a, b, c, t))
    jax_ms = median_ms(lambda: fj(i_j, e_j, r_j, t_j).block_until_ready(), warmup=5, iters=30)
    res["gnm_shape"][f"bs{{bs}}"] = {{
        "numpy_cpu_ms": np_ms,
        "jax_cpu_jit_ms": jax_ms,
    }}

print("BENCH_JSON:" + json.dumps(res))
"""
        env = os.environ.copy()
        env["JAX_PLATFORMS"] = "cpu"
        proc = subprocess.run(
            [str(REF_PYTHON), "-c", script],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Reference benchmark failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        for line in proc.stdout.splitlines():
            if line.startswith("BENCH_JSON:"):
                return json.loads(line[len("BENCH_JSON:") :])
        raise RuntimeError(f"BENCH_JSON marker not found in stdout:\n{proc.stdout}")


def main() -> None:
    sample = np.load(GOLDEN_DIR / "sample_input.npz")
    image = sample["image"]
    g_openxr = np.load(GOLDEN_DIR / "openxr_blendshapes.npz")
    g_glr_edge = np.load(GOLDEN_DIR / "glr_edge_xxs.npz")
    g_glr_vit = np.load(GOLDEN_DIR / "glr_vit_large.npz")
    g_gmr_vit = np.load(GOLDEN_DIR / "gmr_vit_large.npz")
    g_fitter = np.load(GOLDEN_DIR / "fitter_result.npz")

    results: dict[str, Any] = {
        "system": {
            "chip": subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip(),
            "memory_gb": round(
                int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
                / (1024**3)
            ),
            "macos": platform.mac_ver()[0],
            "mlx_version": mx.__version__,
            "mlx_device": str(mx.default_device()),
        },
        "stages": {},
    }

    # 1. OpenXR Mapper (MLX GPU)
    mx.reset_peak_memory()
    ox = OpenXRMapperMLX.from_path(ARTIFACTS_DIR / "openxr_expression_mapper")
    expr_in = g_openxr["expression_input"]
    ox_out = ox(expr_in)
    ox_ms = _median_ms(lambda: ox(expr_in), warmup=5, iters=50)
    ox_peak_mb = mx.get_peak_memory() / (1024**2)
    ox_max_diff = float(np.max(np.abs(ox_out - g_openxr["openxr_blendshapes"])))

    # 2. GLR edge_xxs (MLX GPU)
    mx.reset_peak_memory()
    glr_edge = GLRMLX.from_path(ARTIFACTS_DIR / "glr_edge_xxs")
    crop_glr_edge = _crop_for_model(image, g_glr_edge, glr_edge)
    edge_coords, _ = glr_edge.predict_from_box(
        image, g_glr_edge["box_center"], g_glr_edge["box_size"]
    )
    edge_ms = _median_ms(lambda: glr_edge.predict_crop(crop_glr_edge), warmup=3, iters=20)
    edge_peak_mb = mx.get_peak_memory() / (1024**2)
    edge_err = np.linalg.norm(edge_coords - g_glr_edge["image_coordinates"], axis=-1)
    del glr_edge
    mx.clear_cache()

    # 3. GLR vit_large (MLX GPU)
    mx.reset_peak_memory()
    glr_vit = GLRMLX.from_path(ARTIFACTS_DIR / "glr_vit_large")
    crop_glr_vit = _crop_for_model(image, g_glr_vit, glr_vit)
    vit_coords, _ = glr_vit.predict_from_box(
        image, g_glr_vit["box_center"], g_glr_vit["box_size"]
    )
    glr_vit_ms = _median_ms(lambda: glr_vit.predict_crop(crop_glr_vit), warmup=2, iters=10)
    glr_vit_peak_mb = mx.get_peak_memory() / (1024**2)
    glr_vit_err = np.linalg.norm(vit_coords - g_glr_vit["image_coordinates"], axis=-1)
    del glr_vit
    mx.clear_cache()

    # 4. GMR vit_large (MLX GPU)
    mx.reset_peak_memory()
    gmr_vit = GMRMLX.from_path(ARTIFACTS_DIR / "gmr_vit_large")
    crop_gmr_vit = _crop_for_model(image, g_glr_vit, gmr_vit)
    cam_crop = g_gmr_vit["camera_to_image_crop"]
    gmr_out = gmr_vit.predict_crop(crop_gmr_vit, camera_to_image=cam_crop)
    gmr_vit_ms = _median_ms(
        lambda: gmr_vit.predict_crop(crop_gmr_vit, camera_to_image=cam_crop),
        warmup=2,
        iters=10,
    )
    gmr_vit_peak_mb = mx.get_peak_memory() / (1024**2)
    gmr_acc: dict[str, dict[str, float]] = {}
    for k in ("identity", "expression", "rotations", "translation"):
        a = gmr_out[k].reshape(-1).astype(np.float64)
        b = g_gmr_vit[k].reshape(-1).astype(np.float64)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        gmr_acc[k] = {"cosine": cos, "max_abs_diff": float(np.max(np.abs(a - b)))}
    del gmr_vit
    mx.clear_cache()

    # 5. GNMShapeMLX (bs=1, bs=16)
    mx.reset_peak_memory()
    shape_model = GNMShapeMLX.from_npz(GNM_HEAD_NPZ)
    rng = np.random.default_rng(0)
    shape_res: dict[str, Any] = {}
    fn_compiled = mx.compile(shape_model.__call__)
    for bs in (1, 16):
        i = mx.array(rng.normal(size=(bs, shape_model.identity_dim)).astype(np.float32))
        e = mx.array(rng.normal(size=(bs, shape_model.expression_dim)).astype(np.float32))
        r = mx.array(rng.uniform(-0.2, 0.2, size=(bs, shape_model.num_joints, 3)).astype(np.float32))
        t = mx.array(rng.uniform(-0.1, 0.1, size=(bs, 3)).astype(np.float32))
        eager_ms = _median_ms(lambda: mx.eval(shape_model(i, e, r, t)), warmup=10, iters=100)
        comp_ms = _median_ms(lambda: mx.eval(fn_compiled(i, e, r, t)), warmup=10, iters=100)
        shape_res[f"bs{bs}"] = {
            "mlx_gpu_eager_ms": eager_ms,
            "mlx_gpu_compiled_ms": comp_ms,
        }
    shape_peak_mb = mx.get_peak_memory() / (1024**2)

    # 6. Fitter (400-step single-image using GNMShapeMLX)
    mx.reset_peak_memory()
    lm_idx = _load_landmark_indices()
    lm_idx_mx = mx.array(lm_idx, dtype=mx.int32)
    fl = mx.array(g_fitter["fitted_camera_focal_length"][0, 0, 0])
    pp = mx.array(g_fitter["fitted_camera_principal_point"][0, 0, 0])
    target_2d_np = g_glr_vit["image_coordinates"][0]
    lm_w_np = g_fitter["obs_landmarks_weights"][0, 0, 0]
    target_2d = mx.array(target_2d_np)
    lm_w = mx.array(lm_w_np)

    init_params = {
        "identity": mx.array(g_fitter["init_identity"][0, 0, 0]),
        "expression": mx.array(g_fitter["init_expression"][0, 0, 0]),
        "rotations": mx.array(g_fitter["init_rotations"][0, 0, 0]),
        "translation": mx.array(g_fitter["init_translation"][0, 0, 0]),
    }
    init_v = shape_model(**init_params)
    init_2d = np.asarray(project_pinhole(mx.take(init_v, lm_idx_mx, axis=0), fl, pp))
    init_rmse = _pixel_rmse(init_2d, target_2d_np, lm_w_np)

    gold_2d = np.asarray(
        project_pinhole(
            mx.take(mx.array(g_fitter["fitted_vertices"]), lm_idx_mx, axis=0), fl, pp
        )
    )
    gold_rmse = _pixel_rmse(gold_2d, target_2d_np, lm_w_np)

    terms = build_face_loss(GNM_HEAD_NPZ, include_anatomical_terms=True)
    fitter = MLXFitter(
        forward_fn=shape_model,
        landmark_indices=lm_idx_mx,
        losses=terms,
        stages=(
            StageConfig(
                name="full_fine_tuning",
                num_steps=400,
                learning_rate=warmup_cosine_schedule(400),
                b1=0.95,
                b2=0.99,
            ),
        ),
        compile_step=True,
    )
    t0 = time.perf_counter()
    fit_res = fitter.fit(
        identity=init_params["identity"],
        expression=init_params["expression"],
        rotations=init_params["rotations"],
        translation=init_params["translation"],
        target_landmarks_2d=target_2d,
        focal_length=fl,
        principal_point=pp,
        landmark_weights=lm_w,
    )
    fit_wall_s = time.perf_counter() - t0
    fit_peak_mb = mx.get_peak_memory() / (1024**2)
    fit_v = shape_model(
        fit_res.identity, fit_res.expression, fit_res.rotations, fit_res.translation
    )
    fit_2d = np.asarray(project_pinhole(mx.take(fit_v, lm_idx_mx, axis=0), fl, pp))
    fit_rmse = _pixel_rmse(fit_2d, target_2d_np, lm_w_np)

    # Run reference LiteRT CPU + NumPy/JAX CPU benchmarks
    ref = _run_ref_benchmarks(
        crops={
            "glr_edge_xxs": crop_glr_edge,
            "glr_vit_large": crop_glr_vit,
            "gmr_vit_large": crop_gmr_vit,
        },
        cam_crop=cam_crop,
        expr_in=expr_in,
    )

    # Merge results
    results["stages"]["openxr_expression_mapper"] = {
        "mlx_gpu_ms": ox_ms,
        "litert_cpu_ms": ref["openxr_litert_cpu_ms"],
        "speedup": ref["openxr_litert_cpu_ms"] / ox_ms,
        "mlx_peak_mb": ox_peak_mb,
        "max_abs_diff": ox_max_diff,
    }
    results["stages"]["glr_edge_xxs"] = {
        "mlx_gpu_ms": edge_ms,
        "litert_cpu_ms": ref["glr_edge_xxs_litert_cpu_ms"],
        "speedup": ref["glr_edge_xxs_litert_cpu_ms"] / edge_ms,
        "mlx_peak_mb": edge_peak_mb,
        "mean_px_err": float(np.mean(edge_err)),
        "max_px_err": float(np.max(edge_err)),
    }
    results["stages"]["glr_vit_large"] = {
        "mlx_gpu_ms": glr_vit_ms,
        "litert_cpu_ms": ref["glr_vit_large_litert_cpu_ms"],
        "speedup": ref["glr_vit_large_litert_cpu_ms"] / glr_vit_ms,
        "mlx_peak_mb": glr_vit_peak_mb,
        "mean_px_err": float(np.mean(glr_vit_err)),
        "max_px_err": float(np.max(glr_vit_err)),
    }
    results["stages"]["gmr_vit_large"] = {
        "mlx_gpu_ms": gmr_vit_ms,
        "litert_cpu_ms": ref["gmr_vit_large_litert_cpu_ms"],
        "speedup": ref["gmr_vit_large_litert_cpu_ms"] / gmr_vit_ms,
        "mlx_peak_mb": gmr_vit_peak_mb,
        "accuracy": gmr_acc,
    }
    for bs_key in ("bs1", "bs16"):
        shape_res[bs_key]["numpy_cpu_ms"] = ref["gnm_shape"][bs_key]["numpy_cpu_ms"]
        shape_res[bs_key]["jax_cpu_jit_ms"] = ref["gnm_shape"][bs_key]["jax_cpu_jit_ms"]
        shape_res[bs_key]["speedup_vs_numpy"] = (
            ref["gnm_shape"][bs_key]["numpy_cpu_ms"]
            / shape_res[bs_key]["mlx_gpu_compiled_ms"]
        )
        shape_res[bs_key]["speedup_vs_jax"] = (
            ref["gnm_shape"][bs_key]["jax_cpu_jit_ms"]
            / shape_res[bs_key]["mlx_gpu_compiled_ms"]
        )
    shape_res["mlx_peak_mb"] = shape_peak_mb
    results["stages"]["gnm_shape"] = shape_res
    results["stages"]["fitter"] = {
        "mlx_steps": 400,
        "mlx_wall_s": fit_wall_s,
        "mlx_ms_per_step": (fit_wall_s * 1000.0) / 400.0,
        "mlx_peak_mb": fit_peak_mb,
        "init_rmse_px": init_rmse,
        "mlx_rmse_px": fit_rmse,
        "golden_jax_cpu_steps": 2000,
        "golden_jax_cpu_rmse_px": gold_rmse,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
