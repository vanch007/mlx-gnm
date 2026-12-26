#!/usr/bin/env python3
"""Inspect TFLite flatbuffers using ai_edge_litert.tools.flatbuffer_utils.

Produces a JSON op-census report covering operator types/counts, CUSTOM ops,
tensor dtypes, quantization, subgraph counts, signatures, input/output shapes,
and inferred tensor layout (NHWC vs NCHW).

Uses mmap + zero-copy flatbuffer readers (schema_fb.Model.GetRootAs) so
multi-GB models (GLR vit_large ~1.6 GB, GMR vit_large ~1.9 GB) inspect quickly
without loading all weight buffers into Python heap memory.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import mmap
from pathlib import Path
from typing import Any

from ai_edge_litert.tools import flatbuffer_utils


def _decode_name(raw: bytes | str | None) -> str:
  if raw is None:
    return ""
  if isinstance(raw, bytes):
    return raw.decode("utf-8", errors="replace")
  return str(raw)


def _tensor_shape(tensor: Any) -> list[int]:
  shape_len = tensor.ShapeLength()
  if shape_len == 0:
    return []
  return [int(tensor.Shape(i)) for i in range(shape_len)]


def _tensor_dtype_name(tensor: Any) -> str:
  return flatbuffer_utils.type_to_name(tensor.Type())


def _infer_layout_from_4d_shapes(shapes: list[list[int]]) -> str:
  nhwc_votes = 0
  nchw_votes = 0
  for s in shapes:
    if len(s) != 4:
      continue
    _, d1, d2, d3 = s
    if d3 in (1, 3, 4) and d1 > 8 and d2 > 8:
      nhwc_votes += 1
    elif d1 in (1, 3, 4) and d2 > 8 and d3 > 8:
      nchw_votes += 1
    elif d1 == d2 and d1 > d3:
      nhwc_votes += 1
    elif d2 == d3 and d2 > d1:
      nchw_votes += 1
  if nhwc_votes > 0 and nchw_votes == 0:
    return "NHWC"
  if nchw_votes > 0 and nhwc_votes == 0:
    return "NCHW"
  if nhwc_votes > 0 and nchw_votes > 0:
    return f"MIXED(nhwc={nhwc_votes},nchw={nchw_votes})"
  return "N/A (no 4D input)"


def _op_code_label(op_code: Any) -> tuple[str, bool, str]:
  """Returns (name, is_custom, custom_code)."""
  builtin_code = flatbuffer_utils.get_builtin_code_from_operator_code(op_code)
  if builtin_code == flatbuffer_utils.BuiltinOperator.CUSTOM:
    custom_code = _decode_name(op_code.CustomCode())
    return (f"CUSTOM:{custom_code}", True, custom_code)
  name = _BUILTIN_OP_NAMES.get(builtin_code, f"UNKNOWN_BUILTIN_{builtin_code}")
  return (name, False, "")


_BUILTIN_OP_NAMES: dict[int, str] = {
    getattr(flatbuffer_utils.BuiltinOperator, attr): attr
    for attr in dir(flatbuffer_utils.BuiltinOperator)
    if attr.isupper() and isinstance(getattr(flatbuffer_utils.BuiltinOperator, attr), int)
}


def inspect_model(path: Path) -> dict[str, Any]:
  size_bytes = path.stat().st_size
  with path.open("rb") as f:
    with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
      model = flatbuffer_utils.Model.GetRootAs(mm, 0)

      # Pre-decode operator codes table.
      op_codes: list[tuple[str, bool, str]] = []
      for i in range(model.OperatorCodesLength()):
        oc = model.OperatorCodes(i)
        op_codes.append(_op_code_label(oc))

      total_op_counts: Counter[str] = Counter()
      total_custom_ops: Counter[str] = Counter()
      total_tensor_dtypes: Counter[str] = Counter()
      quantized_tensor_dtypes: Counter[str] = Counter()
      weight_buffer_dtypes: Counter[str] = Counter()
      quantized_tensor_count = 0
      total_tensor_count = 0
      per_channel_quant_count = 0
      blockwise_quant_count = 0
      subgraphs_info: list[dict[str, Any]] = []
      input_4d_shapes: list[list[int]] = []

      for sg_idx in range(model.SubgraphsLength()):
        sg = model.Subgraphs(sg_idx)
        sg_name = _decode_name(sg.Name()) or f"subgraph_{sg_idx}"
        sg_op_counts: Counter[str] = Counter()
        sg_custom_ops: Counter[str] = Counter()

        n_tensors = sg.TensorsLength()
        total_tensor_count += n_tensors

        def _tensor_info(t_idx: int) -> dict[str, Any]:
          t = sg.Tensors(t_idx)
          info = {
              "index": int(t_idx),
              "name": _decode_name(t.Name()),
              "shape": _tensor_shape(t),
              "dtype": _tensor_dtype_name(t),
          }
          q = t.Quantization()
          if q is not None and (q.ScaleLength() > 0 or q.ZeroPointLength() > 0):
            info["quantized"] = True
            info["quant_scale_len"] = int(q.ScaleLength())
            info["quant_zp_len"] = int(q.ZeroPointLength())
            info["quantized_dimension"] = int(q.QuantizedDimension())
          return info

        for t_idx in range(n_tensors):
          t = sg.Tensors(t_idx)
          dt = _tensor_dtype_name(t)
          total_tensor_dtypes[dt] += 1
          buf_idx = t.Buffer()
          if buf_idx < model.BuffersLength():
            buf = model.Buffers(buf_idx)
            if buf.DataLength() > 0:
              weight_buffer_dtypes[dt] += 1
          q = t.Quantization()
          if q is not None:
            has_scale = q.ScaleLength() > 0
            has_zp = q.ZeroPointLength() > 0
            if has_scale or has_zp:
              quantized_tensor_count += 1
              quantized_tensor_dtypes[dt] += 1
              if q.ScaleLength() > 1:
                per_channel_quant_count += 1
            if hasattr(q, "DetailsType") and q.DetailsType() != 0:
              blockwise_quant_count += 1

        inputs = [_tensor_info(sg.Inputs(i)) for i in range(sg.InputsLength())]
        outputs = [_tensor_info(sg.Outputs(i)) for i in range(sg.OutputsLength())]
        if sg_idx == 0:
          for inp in inputs:
            if len(inp["shape"]) == 4:
              input_4d_shapes.append(inp["shape"])

        n_ops = sg.OperatorsLength()
        for op_idx in range(n_ops):
          op = sg.Operators(op_idx)
          oc_idx = op.OpcodeIndex()
          if 0 <= oc_idx < len(op_codes):
            label, is_custom, custom_code = op_codes[oc_idx]
          else:
            label, is_custom, custom_code = (f"UNKNOWN_OPCODE_{oc_idx}", False, "")
          sg_op_counts[label] += 1
          total_op_counts[label] += 1
          if is_custom:
            sg_custom_ops[custom_code] += 1
            total_custom_ops[custom_code] += 1

        subgraphs_info.append({
            "index": sg_idx,
            "name": sg_name,
            "tensor_count": int(n_tensors),
            "operator_count": int(n_ops),
            "inputs": inputs,
            "outputs": outputs,
            "operator_counts": dict(sg_op_counts.most_common()),
            "custom_ops": dict(sg_custom_ops.most_common()),
        })

      signatures_info: list[dict[str, Any]] = []
      for s_idx in range(model.SignatureDefsLength()):
        sig = model.SignatureDefs(s_idx)
        sg_idx = int(sig.SubgraphIndex())
        sg = model.Subgraphs(sg_idx) if 0 <= sg_idx < model.SubgraphsLength() else None
        sig_inputs = []
        for i in range(sig.InputsLength()):
          tm = sig.Inputs(i)
          t_idx = int(tm.TensorIndex())
          t_obj = sg.Tensors(t_idx) if sg is not None else None
          sig_inputs.append({
              "name": _decode_name(tm.Name()),
              "tensor_index": t_idx,
              "shape": _tensor_shape(t_obj) if t_obj is not None else [],
              "dtype": _tensor_dtype_name(t_obj) if t_obj is not None else "",
          })
        sig_outputs = []
        for i in range(sig.OutputsLength()):
          tm = sig.Outputs(i)
          t_idx = int(tm.TensorIndex())
          t_obj = sg.Tensors(t_idx) if sg is not None else None
          sig_outputs.append({
              "name": _decode_name(tm.Name()),
              "tensor_index": t_idx,
              "shape": _tensor_shape(t_obj) if t_obj is not None else [],
              "dtype": _tensor_dtype_name(t_obj) if t_obj is not None else "",
          })
        signatures_info.append({
            "signature_key": _decode_name(sig.SignatureKey()),
            "subgraph_index": sg_idx,
            "inputs": sig_inputs,
            "outputs": sig_outputs,
        })

      flex_ops = [k for k in total_custom_ops if k.startswith("Flex")]
      non_flex_custom = [k for k in total_custom_ops if not k.startswith("Flex")]

      return {
          "path": str(path),
          "size_bytes": int(size_bytes),
          "size_mb": round(size_bytes / (1024 * 1024), 2),
          "version": int(model.Version()),
          "description": _decode_name(model.Description()),
          "subgraph_count": int(model.SubgraphsLength()),
          "total_tensor_count": int(total_tensor_count),
          "total_operator_count": int(sum(total_op_counts.values())),
          "layout_hint": _infer_layout_from_4d_shapes(input_4d_shapes),
          "unique_op_count": len(total_op_counts),
          "operator_counts": dict(total_op_counts.most_common()),
          "custom_ops": dict(total_custom_ops.most_common()),
          "flex_ops": flex_ops,
          "non_flex_custom_ops": non_flex_custom,
          "tensor_dtypes": dict(total_tensor_dtypes.most_common()),
          "weight_buffer_dtypes": dict(weight_buffer_dtypes.most_common()),
          "quantization": {
              "quantized_tensor_count": int(quantized_tensor_count),
              "per_channel_quant_count": int(per_channel_quant_count),
              "quant_details_nonzero_count": int(blockwise_quant_count),
              "quantized_tensor_dtypes": dict(quantized_tensor_dtypes.most_common()),
          },
          "signatures": signatures_info,
          "subgraphs": subgraphs_info,
      }


def _discover_default_models(cache_root: Path) -> dict[str, Path]:
  candidates = {
      "openxr_expression_mapper": list(cache_root.rglob("*openxr*/*.tflite")) + list(cache_root.rglob("*expression*/*.tflite")),
      "glr_edge_xxs": list(cache_root.rglob("*/landmarks/head/edge_xxs/model.tflite")),
      "glr_vit_large": list(cache_root.rglob("*/landmarks/head/vit_large/model.tflite")),
      "gmr_vit_large": list(cache_root.rglob("*/gmr/head/vit_large/model.tflite")),
  }
  found: dict[str, Path] = {}
  for name, paths in candidates.items():
    uniq = sorted({p.resolve() for p in paths if p.is_file()})
    if uniq:
      found[name] = uniq[0]
  return found


def main() -> None:
  parser = argparse.ArgumentParser(description="Inspect TFLite models into JSON op census.")
  parser.add_argument(
      "--cache-root",
      type=Path,
      default=Path.home() / ".cache" / "gnm",
      help="Root directory to auto-discover cached GNM .tflite models.",
  )
  parser.add_argument(
      "--model",
      action="append",
      default=[],
      help="Explicit name=path pair (can be repeated). Overrides auto-discovery.",
  )
  parser.add_argument(
      "--output",
      type=Path,
      default=Path(__file__).resolve().parents[1] / "docs" / "tflite_op_census.json",
      help="Output JSON path.",
  )
  args = parser.parse_args()

  models: dict[str, Path] = {}
  if args.model:
    for item in args.model:
      name, path_str = item.split("=", 1)
      models[name] = Path(path_str)
  else:
    models = _discover_default_models(args.cache_root)

  if not models:
    raise SystemExit(f"No .tflite models found under {args.cache_root}")

  report: dict[str, Any] = {
      "tool": "inspect_tflite.py",
      "parser": "ai_edge_litert.tools.flatbuffer_utils (mmap Model.GetRootAs)",
      "model_count": len(models),
      "models": {},
  }
  for name, path in models.items():
    print(f"Inspecting {name}: {path} ...")
    info = inspect_model(path)
    report["models"][name] = info
    print(
        f"  {info['size_mb']} MB | subgraphs={info['subgraph_count']} | "
        f"ops={info['total_operator_count']} ({info['unique_op_count']} unique) | "
        f"custom={len(info['custom_ops'])} | quant_tensors={info['quantization']['quantized_tensor_count']} | "
        f"layout={info['layout_hint']}"
    )

  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  print(f"Wrote {args.output}")


if __name__ == "__main__":
  main()
