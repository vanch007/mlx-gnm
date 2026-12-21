#!/usr/bin/env python3
"""Dump stage-by-stage numeric golden outputs from official GNM v4 pipeline.

Runs strictly numeric stages (no Mitsuba rendering required) using `.venv-ref`
and saves outputs to `/Users/vanch/mlx-gnm/golden/*.npz`:
  - sample_input.npz
  - glr_edge_xxs.npz
  - glr_vit_large.npz
  - gmr_vit_large.npz
  - fitter_result.npz
  - openxr_blendshapes.npz
  - manifest.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import first_order_fitter
from gnm.prediction.fitter import forward
from gnm.prediction.fitter import parameters as parameters_module
from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import box as box_processor
from gnm.prediction.fitter.processors import gmr as gmr_processor
from gnm.prediction.fitter.processors import intrinsics as intrinsics_processor
from gnm.prediction.fitter.processors import landmark_weights
from gnm.prediction.fitter.processors import landmarks as landmarks_processor
from gnm.prediction.fitter.processors import pipeline as pipeline_module
from gnm.prediction.fitter.processors import pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder
from gnm.prediction.fitter.scenarios import presets
from gnm.prediction.fitter.scenarios import scenario
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy
from gnm.shape.conversion.openxr import openxr_conversion


def _to_np(x: Any) -> np.ndarray | None:
  if x is None:
    return None
  try:
    return np.asarray(x)
  except Exception:
    return None


def _save_npz(path: Path, arrays: dict[str, Any]) -> dict[str, Any]:
  clean: dict[str, np.ndarray] = {}
  meta: dict[str, Any] = {}
  for k, v in arrays.items():
    if v is None:
      continue
    arr = np.asarray(v)
    clean[k] = arr
    entry: dict[str, Any] = {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
    }
    if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer):
      entry["finite"] = bool(np.all(np.isfinite(arr)))
      if arr.size > 0:
        entry["min"] = float(np.min(arr))
        entry["max"] = float(np.max(arr))
    meta[k] = entry
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(path, **clean)
  print(f"Saved {path.name} ({path.stat().st_size} bytes): {list(clean.keys())}")
  return {"file": path.name, "size_bytes": int(path.stat().st_size), "arrays": meta}


def _extract_roi_dict(roi: Any, prefix: str = "roi_") -> dict[str, Any]:
  out: dict[str, Any] = {}
  for attr in ("center", "size", "angle", "rotation", "width", "height"):
    if hasattr(roi, attr):
      val = getattr(roi, attr)
      if val is not None:
        arr = _to_np(val)
        if arr is not None and arr.dtype != object:
          out[f"{prefix}{attr}"] = arr
  if hasattr(roi, "to_matrix"):
    try:
      out[f"{prefix}matrix"] = np.asarray(roi.to_matrix())
    except Exception:
      pass
  return out


def _extract_box_dict(box: Any, prefix: str = "box_") -> dict[str, Any]:
  out: dict[str, Any] = {}
  for attr in ("x_min", "y_min", "x_max", "y_max", "score", "confidence", "center", "size", "angle"):
    if hasattr(box, attr):
      val = getattr(box, attr)
      if val is not None:
        arr = _to_np(val)
        if arr is not None and arr.dtype != object:
          out[f"{prefix}{attr}"] = arr
  return out


def _unwrap(val: Any) -> Any:
  if val is None:
    return None
  if hasattr(val, "value"):
    return val.value
  return val


def _extract_gnm_params(gnm_params: Any, prefix: str = "") -> dict[str, Any]:
  out: dict[str, Any] = {}
  for attr in ("identity", "expression", "rotations", "translation", "global_rotation", "scale"):
    if hasattr(gnm_params, attr):
      val = _unwrap(getattr(gnm_params, attr))
      if val is not None and not isinstance(val, bool):
        out[f"{prefix}{attr}"] = np.asarray(val, dtype=np.float32)
  return out


def main() -> None:
  parser = argparse.ArgumentParser(description="Dump GNM v4 golden numeric outputs.")
  parser.add_argument("--input", default="single_image/image_01.jpg")
  parser.add_argument("--out-dir", type=Path, default=Path("/Users/vanch/mlx-gnm/golden"))
  args = parser.parse_args()

  out_dir = args.out_dir
  out_dir.mkdir(parents=True, exist_ok=True)
  manifest: dict[str, Any] = {"input": args.input, "files": {}}

  # 1. Load sample image
  sample = sample_data_loader.load_sample(args.input)
  image = np.asarray(sample.images, dtype=np.uint8)
  height, width = image.shape[:2]
  print(f"Loaded sample {args.input}: shape={image.shape}, dtype={image.dtype}")
  manifest["files"]["sample_input"] = _save_npz(
      out_dir / "sample_input.npz",
      {
          "image": image,
          "height": np.int32(height),
          "width": np.int32(width),
      },
  )

  # 2. Load GNM shape model (NumPy + JAX)
  gnm_np = gnm_loader.load_gnm_from_remote(
      gnm_numpy.GNM,
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
  )
  gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)

  # 3. GLR edge_xxs
  print("Running GLR edge_xxs ...")
  glr_edge = landmarks.LandmarkModel.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
      preset=catalog.LandmarkModelPreset.EDGE_XXS,
  )
  det_edge = iterative_detector.IterativeDetector(model=glr_edge)
  boxes_edge = det_edge.predict_from_image(image)
  if not boxes_edge:
    raise RuntimeError("IterativeDetector (edge_xxs) detected no face.")
  roi_edge = glr_edge.roi_from_box(boxes_edge[0])
  pred_edge = glr_edge.predict_from_image(image, roi=roi_edge)
  edge_arrays: dict[str, Any] = {
      "image_coordinates": np.asarray(pred_edge.image_coordinates, dtype=np.float32),
      "image_sigmas": np.asarray(pred_edge.image_sigmas, dtype=np.float32),
  }
  for attr in ("roi_coordinates", "roi_sigmas", "crop_coordinates", "crop_sigmas", "scores"):
    if hasattr(pred_edge, attr) and getattr(pred_edge, attr) is not None:
      edge_arrays[attr] = np.asarray(getattr(pred_edge, attr), dtype=np.float32)
  edge_arrays.update(_extract_box_dict(boxes_edge[0]))
  edge_arrays.update(_extract_roi_dict(roi_edge))
  manifest["files"]["glr_edge_xxs"] = _save_npz(out_dir / "glr_edge_xxs.npz", edge_arrays)

  # 4. GLR vit_large
  print("Running GLR vit_large ...")
  glr_large = landmarks.LandmarkModel.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
      preset=catalog.LandmarkModelPreset.VIT_LARGE,
  )
  det_large = iterative_detector.IterativeDetector(model=glr_large)
  boxes_large = det_large.predict_from_image(image)
  if not boxes_large:
    raise RuntimeError("IterativeDetector (vit_large) detected no face.")
  roi_large = glr_large.roi_from_box(boxes_large[0])
  pred_large = glr_large.predict_from_image(image, roi=roi_large)
  large_arrays: dict[str, Any] = {
      "image_coordinates": np.asarray(pred_large.image_coordinates, dtype=np.float32),
      "image_sigmas": np.asarray(pred_large.image_sigmas, dtype=np.float32),
  }
  for attr in ("roi_coordinates", "roi_sigmas", "crop_coordinates", "crop_sigmas", "scores"):
    if hasattr(pred_large, attr) and getattr(pred_large, attr) is not None:
      large_arrays[attr] = np.asarray(getattr(pred_large, attr), dtype=np.float32)
  large_arrays.update(_extract_box_dict(boxes_large[0]))
  large_arrays.update(_extract_roi_dict(roi_large))
  manifest["files"]["glr_vit_large"] = _save_npz(out_dir / "glr_vit_large.npz", large_arrays)

  # 5. GMR vit_large (using vit_large detector box, matching run_gmr_on_image.py)
  print("Running GMR vit_large ...")
  gmr_model = gmr.GMRModel.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
      preset=catalog.GMRModelPreset.VIT_LARGE,
      signature="inference_with_camera_to_image",
  )
  gmr_roi = gmr_model.roi_from_box(boxes_large[0])
  intrinsics = camera.PinholeIntrinsics.from_image_sizes([(width, height)])
  cropped_intrinsics = intrinsics.crop([gmr_roi])
  gmr_pred = gmr_model.predict_from_rois(
      [image],
      [gmr_roi],
      camera_to_image=cropped_intrinsics,
  )
  gmr_vertices = gnm_np(
      identity=gmr_pred.identity[0],
      expression=gmr_pred.expression[0],
      rotations=gmr_pred.rotations[0],
      translation=gmr_pred.translation[0],
  )
  gmr_arrays: dict[str, Any] = {
      "identity": np.asarray(gmr_pred.identity, dtype=np.float32),
      "expression": np.asarray(gmr_pred.expression, dtype=np.float32),
      "rotations": np.asarray(gmr_pred.rotations, dtype=np.float32),
      "translation": np.asarray(gmr_pred.translation, dtype=np.float32),
      "vertices": np.asarray(gmr_vertices, dtype=np.float32),
      "camera_to_image_full": np.asarray(intrinsics.camera_to_image, dtype=np.float32),
      "camera_to_image_crop": np.asarray(cropped_intrinsics.camera_to_image, dtype=np.float32),
  }
  gmr_arrays.update(_extract_roi_dict(gmr_roi))
  manifest["files"]["gmr_vit_large"] = _save_npz(out_dir / "gmr_vit_large.npz", gmr_arrays)

  # 6. FirstOrderFitter full single-image pipeline
  print("Running FirstOrderFitter pipeline ...")
  builder = collection_builder.CollectionBuilder.from_scenario(
      scenario.Scenario.SINGLE_PERSON_IMAGE,
      gnm_np=gnm_np,
      image_processor=sample.image_processor,
  )
  fitter = first_order_fitter.FirstOrderFitter(
      stages=presets.single_image_preset(),
      forward_fn=lambda parameters, collection: forward.landmark_fitting_forward(
          gnm_jnp=gnm_jnp,
          parameters=parameters,
          collection=collection,
      ),
      losses=face_losses.build_face_loss(gnm_np=gnm_np),
      verbose=False,
  )
  pre_pipeline = pipeline_module.ProcessorPipeline(
      processors=(
          builder.processors[0],
          box_processor.IndependentImageBoxProcessor(detector=det_large),
          landmarks_processor.DenseLandmarksProcessor(
              model=glr_large, refinement_steps=0
          ),
          *builder.processors[1:],
          landmark_weights.OutOfFrameWeightsProcessor(),
          intrinsics_processor.IntrinsicsFromImageSizeProcessor(),
          gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np),
          pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np),
      )
  )
  observations, init_parameters = pre_pipeline.process(
      collection_module.Collection(),
      parameters_module.FittingParameters(),
  )
  observations, fitted_parameters = fitter.process(observations, init_parameters)

  fitter_arrays: dict[str, Any] = {}
  # Extract PnP-initialized params
  if hasattr(init_parameters, "gnm") and init_parameters.gnm is not None:
    fitter_arrays.update(_extract_gnm_params(init_parameters.gnm, prefix="init_"))
  # Extract fitted params
  if hasattr(fitted_parameters, "gnm") and fitted_parameters.gnm is not None:
    fitter_arrays.update(_extract_gnm_params(fitted_parameters.gnm, prefix="fitted_"))
  if hasattr(fitted_parameters, "camera") and fitted_parameters.camera is not None:
    for attr in ("camera_to_image", "world_to_camera", "focal_length", "principal_point", "intrinsics", "extrinsics"):
      if hasattr(fitted_parameters.camera, attr):
        val = _unwrap(getattr(fitted_parameters.camera, attr))
        if val is not None and not isinstance(val, bool):
          try:
            fitter_arrays[f"fitted_camera_{attr}"] = np.asarray(val, dtype=np.float32)
          except Exception:
            pass

  # Evaluate fitted 3D vertices with gnm_numpy
  f_id = np.asarray(_unwrap(fitted_parameters.gnm.identity), dtype=np.float32).reshape(-1, 253)[0]
  f_exp = np.asarray(_unwrap(fitted_parameters.gnm.expression), dtype=np.float32).reshape(-1, 383)[0]
  f_rot = np.asarray(_unwrap(fitted_parameters.gnm.rotations), dtype=np.float32).reshape(-1, 4, 3)[0]
  f_tr = np.asarray(_unwrap(fitted_parameters.gnm.translation), dtype=np.float32).reshape(-1, 3)[0]
  fitted_vertices = gnm_np(
      identity=f_id,
      expression=f_exp,
      rotations=f_rot,
      translation=f_tr,
  )
  fitter_arrays["fitted_vertices"] = np.asarray(fitted_vertices, dtype=np.float32)

  # Save observations landmarks/weights/intrinsics
  if hasattr(observations, "landmarks") and observations.landmarks is not None:
    for attr in ("coordinates", "sigmas", "weights"):
      if hasattr(observations.landmarks, attr):
        val = _unwrap(getattr(observations.landmarks, attr))
        if val is not None and not isinstance(val, bool):
          try:
            fitter_arrays[f"obs_landmarks_{attr}"] = np.asarray(val, dtype=np.float32)
          except Exception:
            pass
  if hasattr(observations, "camera") and observations.camera is not None:
    for attr in ("camera_to_image", "world_to_camera"):
      if hasattr(observations.camera, attr):
        val = _unwrap(getattr(observations.camera, attr))
        if val is not None and not isinstance(val, bool):
          try:
            fitter_arrays[f"obs_camera_{attr}"] = np.asarray(val, dtype=np.float32)
          except Exception:
            pass

  manifest["files"]["fitter_result"] = _save_npz(out_dir / "fitter_result.npz", fitter_arrays)

  # 7. OpenXR 68 blendshapes mapper
  print("Running OpenXR Expression Mapper ...")
  conv = openxr_conversion.OpenXRConversion.from_remote(gnm_numpy.GNMMajorVersion.V4)
  openxr_raw = conv.pca_to_openxr(f_exp)
  left_eye_idx = gnm_np.joint_names.index("left_eye")
  right_eye_idx = gnm_np.joint_names.index("right_eye")
  openxr_with_eyes = conv.pca_to_openxr(
      f_exp,
      left_eye_rotation=f_rot[left_eye_idx],
      right_eye_rotation=f_rot[right_eye_idx],
  )
  openxr_names = conv.output_expression_names or ()
  manifest["files"]["openxr_blendshapes"] = _save_npz(
      out_dir / "openxr_blendshapes.npz",
      {
          "expression_input": f_exp.astype(np.float32),
          "left_eye_rotation": f_rot[left_eye_idx].astype(np.float32),
          "right_eye_rotation": f_rot[right_eye_idx].astype(np.float32),
          "openxr_blendshapes": np.asarray(openxr_raw, dtype=np.float32),
          "openxr_blendshapes_with_eyes": np.asarray(openxr_with_eyes, dtype=np.float32),
          "output_expression_names": np.asarray(openxr_names, dtype=str),
      },
  )

  manifest_path = out_dir / "manifest.json"
  manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
  print(f"Wrote {manifest_path}")


if __name__ == "__main__":
  main()
