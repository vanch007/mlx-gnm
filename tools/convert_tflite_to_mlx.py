#!/usr/bin/env python3
"""Convert a TFLite flatbuffer model to pure-MLX format (weights.safetensors + graph.json).

Runs in `.venv-ref` using `ai_edge_litert.tools.flatbuffer_utils` with mmap
zero-copy parsing. Handles BOTH:
  - Inline buffers (`Buffer.DataLength() > 0`)
  - External offset buffers (`Buffer.Offset() > 0` and `Buffer.Size() > 0`),
    as used by `gmr_vit_large` (~1.8 GB).

Writes standard safetensors format directly (no extra dependency required).
"""

from __future__ import annotations

import argparse
import json
import mmap
from pathlib import Path
import shutil
import struct
from typing import Any

from ai_edge_litert.tools import flatbuffer_utils
import numpy as np


_BUILTIN_OP_NAMES: dict[int, str] = {
    getattr(flatbuffer_utils.BuiltinOperator, attr): attr
    for attr in dir(flatbuffer_utils.BuiltinOperator)
    if attr.isupper() and isinstance(getattr(flatbuffer_utils.BuiltinOperator, attr), int)
}

_ACTIVATION_NAMES: dict[int, str] = {
    getattr(flatbuffer_utils.ActivationFunctionType, attr): attr
    for attr in dir(flatbuffer_utils.ActivationFunctionType)
    if attr.isupper() and isinstance(getattr(flatbuffer_utils.ActivationFunctionType, attr), int)
}

_TFLITE_TO_NP_DTYPE: dict[str, tuple[np.dtype, str]] = {
    "FLOAT32": (np.dtype("<f4"), "F32"),
    "FLOAT16": (np.dtype("<f2"), "F16"),
    "FLOAT64": (np.dtype("<f8"), "F64"),
    "INT32": (np.dtype("<i4"), "I32"),
    "INT64": (np.dtype("<i8"), "I64"),
    "INT16": (np.dtype("<i2"), "I16"),
    "INT8": (np.dtype("i1"), "I8"),
    "UINT8": (np.dtype("u1"), "U8"),
    "UINT32": (np.dtype("<u4"), "U32"),
    "BOOL": (np.dtype("?"), "BOOL"),
}

_PADDING_NAMES = {0: "SAME", 1: "VALID"}


def _decode(raw: bytes | str | None) -> str:
  if raw is None:
    return ""
  if isinstance(raw, bytes):
    return raw.decode("utf-8", errors="replace")
  return str(raw)


def _act_name(code: int) -> str:
  return _ACTIVATION_NAMES.get(int(code), f"ACT_{code}")


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
  """Write a dict of NumPy arrays in standard safetensors binary format."""
  header: dict[str, Any] = {}
  data_chunks: list[bytes] = []
  offset = 0
  for key in sorted(tensors.keys()):
    arr = np.ascontiguousarray(tensors[key])
    st_dtype = {
        np.dtype("float32"): "F32",
        np.dtype("float16"): "F16",
        np.dtype("float64"): "F64",
        np.dtype("int32"): "I32",
        np.dtype("int64"): "I64",
        np.dtype("int16"): "I16",
        np.dtype("int8"): "I8",
        np.dtype("uint8"): "U8",
        np.dtype("uint32"): "U32",
        np.dtype("bool"): "BOOL",
    }[arr.dtype]
    raw = arr.tobytes()
    n = len(raw)
    header[key] = {
        "dtype": st_dtype,
        "shape": list(arr.shape),
        "data_offsets": [offset, offset + n],
    }
    data_chunks.append(raw)
    offset += n

  header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
  # Pad header to 8-byte alignment per safetensors best practice.
  pad = (8 - (len(header_bytes) % 8)) % 8
  if pad:
    header_bytes += b" " * pad

  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("wb") as f:
    f.write(struct.pack("<Q", len(header_bytes)))
    f.write(header_bytes)
    for chunk in data_chunks:
      f.write(chunk)


def _extract_options(op: Any, op_name: str) -> dict[str, Any]:
  """Extract builtin options dict for an operator."""
  opt_type = op.BuiltinOptionsType()
  table = op.BuiltinOptions()
  if table is None or opt_type == 0:
    return {}

  bo = flatbuffer_utils.BuiltinOptions
  fb = flatbuffer_utils.schema_fb

  def _init(cls_name: str) -> Any:
    cls = getattr(fb, cls_name)
    obj = cls()
    obj.Init(table.Bytes, table.Pos)
    return obj

  if opt_type == bo.Conv2DOptions:
    o = _init("Conv2DOptions")
    return {
        "padding": _PADDING_NAMES.get(o.Padding(), "SAME"),
        "stride_h": int(o.StrideH()),
        "stride_w": int(o.StrideW()),
        "dilation_h": int(o.DilationHFactor()),
        "dilation_w": int(o.DilationWFactor()),
        "fused_activation": _act_name(o.FusedActivationFunction()),
    }
  if opt_type == bo.DepthwiseConv2DOptions:
    o = _init("DepthwiseConv2DOptions")
    return {
        "padding": _PADDING_NAMES.get(o.Padding(), "SAME"),
        "stride_h": int(o.StrideH()),
        "stride_w": int(o.StrideW()),
        "dilation_h": int(o.DilationHFactor()),
        "dilation_w": int(o.DilationWFactor()),
        "depth_multiplier": int(o.DepthMultiplier()),
        "fused_activation": _act_name(o.FusedActivationFunction()),
    }
  if opt_type == bo.FullyConnectedOptions:
    o = _init("FullyConnectedOptions")
    return {
        "fused_activation": _act_name(o.FusedActivationFunction()),
        "keep_num_dims": bool(o.KeepNumDims()),
    }
  if opt_type == bo.BatchMatMulOptions:
    o = _init("BatchMatMulOptions")
    return {
        "adj_x": bool(o.AdjX()),
        "adj_y": bool(o.AdjY()),
    }
  if opt_type == bo.AddOptions:
    o = _init("AddOptions")
    return {"fused_activation": _act_name(o.FusedActivationFunction())}
  if opt_type == bo.SubOptions:
    o = _init("SubOptions")
    return {"fused_activation": _act_name(o.FusedActivationFunction())}
  if opt_type == bo.MulOptions:
    o = _init("MulOptions")
    return {"fused_activation": _act_name(o.FusedActivationFunction())}
  if opt_type == bo.DivOptions:
    o = _init("DivOptions")
    return {"fused_activation": _act_name(o.FusedActivationFunction())}
  if opt_type == bo.ConcatenationOptions:
    o = _init("ConcatenationOptions")
    return {
        "axis": int(o.Axis()),
        "fused_activation": _act_name(o.FusedActivationFunction()),
    }
  if opt_type == bo.SoftmaxOptions:
    o = _init("SoftmaxOptions")
    return {"beta": float(o.Beta())}
  if opt_type == bo.ReducerOptions:
    o = _init("ReducerOptions")
    return {"keep_dims": bool(o.KeepDims())}
  if opt_type == bo.ReshapeOptions:
    o = _init("ReshapeOptions")
    new_shape = [int(o.NewShape(i)) for i in range(o.NewShapeLength())]
    return {"new_shape": new_shape}
  if opt_type == bo.GeluOptions:
    o = _init("GeluOptions")
    return {"approximate": bool(o.Approximate())}
  if opt_type == bo.SplitOptions:
    o = _init("SplitOptions")
    return {"num_splits": int(o.NumSplits())}
  if opt_type == bo.PackOptions:
    o = _init("PackOptions")
    return {"values_count": int(o.ValuesCount()), "axis": int(o.Axis())}
  if opt_type == bo.StridedSliceOptions:
    o = _init("StridedSliceOptions")
    return {
        "begin_mask": int(o.BeginMask()),
        "end_mask": int(o.EndMask()),
        "ellipsis_mask": int(o.EllipsisMask()),
        "new_axis_mask": int(o.NewAxisMask()),
        "shrink_axis_mask": int(o.ShrinkAxisMask()),
        "offset": bool(o.Offset()) if hasattr(o, "Offset") else False,
    }
  if opt_type == bo.CastOptions:
    o = _init("CastOptions")
    return {
        "in_data_type": flatbuffer_utils.type_to_name(o.InDataType()),
        "out_data_type": flatbuffer_utils.type_to_name(o.OutDataType()),
    }
  return {}


def _read_buffer_bytes(buf: Any, mm: mmap.mmap) -> bytes | None:
  """Read raw bytes from either inline Buffer.Data or external Buffer.Offset/Size."""
  dl = buf.DataLength()
  if dl > 0:
    return bytes(buf.DataAsNumpy())
  off = int(buf.Offset()) if hasattr(buf, "Offset") else 0
  sz = int(buf.Size()) if hasattr(buf, "Size") else 0
  if off > 0 and sz > 0:
    return mm[off : off + sz]
  return None


def convert_model(tflite_path: Path, out_dir: Path, model_name: str | None = None) -> None:
  out_dir.mkdir(parents=True, exist_ok=True)
  if model_name is None:
    model_name = out_dir.name

  with tflite_path.open("rb") as f:
    with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
      model = flatbuffer_utils.Model.GetRootAs(mm, 0)

      op_codes: list[str] = []
      for i in range(model.OperatorCodesLength()):
        oc = model.OperatorCodes(i)
        code = flatbuffer_utils.get_builtin_code_from_operator_code(oc)
        if code == flatbuffer_utils.BuiltinOperator.CUSTOM:
          custom = _decode(oc.CustomCode())
          raise ValueError(f"Unsupported CUSTOM op in {tflite_path}: {custom}")
        op_codes.append(_BUILTIN_OP_NAMES.get(code, f"UNKNOWN_{code}"))

      weights: dict[str, np.ndarray] = {}
      buf_key_map: dict[tuple[int, str, tuple[int, ...]], str] = {}
      subgraphs_ir: list[dict[str, Any]] = []

      for sg_idx in range(model.SubgraphsLength()):
        sg = model.Subgraphs(sg_idx)
        tensors_ir: list[dict[str, Any]] = []

        for t_idx in range(sg.TensorsLength()):
          t = sg.Tensors(t_idx)
          t_name = _decode(t.Name())
          t_shape = [int(t.Shape(i)) for i in range(t.ShapeLength())]
          t_dtype = flatbuffer_utils.type_to_name(t.Type())
          buf_idx = int(t.Buffer())

          buffer_key: str | None = None
          if 0 <= buf_idx < model.BuffersLength():
            buf = model.Buffers(buf_idx)
            dedup_id = (buf_idx, t_dtype, tuple(t_shape))
            if dedup_id in buf_key_map:
              buffer_key = buf_key_map[dedup_id]
            else:
              raw = _read_buffer_bytes(buf, mm)
              if raw is not None:
                np_dtype, _ = _TFLITE_TO_NP_DTYPE[t_dtype]
                arr = np.frombuffer(raw, dtype=np_dtype).copy()
                if t_shape:
                  arr = arr.reshape(t_shape)
                elif arr.size == 1:
                  arr = arr.reshape(())
                buffer_key = f"b{buf_idx}"
                if buffer_key in weights:
                  buffer_key = f"b{buf_idx}_s{sg_idx}_t{t_idx}"
                weights[buffer_key] = arr
                buf_key_map[dedup_id] = buffer_key

          tensors_ir.append({
              "name": t_name,
              "shape": t_shape,
              "dtype": t_dtype,
              "buffer_key": buffer_key,
          })

        ops_ir: list[dict[str, Any]] = []
        for op_idx in range(sg.OperatorsLength()):
          op = sg.Operators(op_idx)
          oc_idx = int(op.OpcodeIndex())
          op_name = op_codes[oc_idx]
          op_inputs = [int(op.Inputs(i)) for i in range(op.InputsLength())]
          op_outputs = [int(op.Outputs(i)) for i in range(op.OutputsLength())]
          opts = _extract_options(op, op_name)
          ops_ir.append({
              "opcode": op_name,
              "inputs": op_inputs,
              "outputs": op_outputs,
              "options": opts,
          })

        sg_inputs = [int(sg.Inputs(i)) for i in range(sg.InputsLength())]
        sg_outputs = [int(sg.Outputs(i)) for i in range(sg.OutputsLength())]

        subgraphs_ir.append({
            "index": sg_idx,
            "name": _decode(sg.Name()) or f"subgraph_{sg_idx}",
            "inputs": sg_inputs,
            "outputs": sg_outputs,
            "tensors": tensors_ir,
            "ops": ops_ir,
        })

      signatures_ir: list[dict[str, Any]] = []
      for s_idx in range(model.SignatureDefsLength()):
        sig = model.SignatureDefs(s_idx)
        sg_idx = int(sig.SubgraphIndex())
        sg_t = subgraphs_ir[sg_idx]["tensors"]
        sig_inputs = [
            {
                "name": _decode(sig.Inputs(i).Name()),
                "tensor_index": int(sig.Inputs(i).TensorIndex()),
                "shape": sg_t[int(sig.Inputs(i).TensorIndex())]["shape"],
                "dtype": sg_t[int(sig.Inputs(i).TensorIndex())]["dtype"],
            }
            for i in range(sig.InputsLength())
        ]
        sig_outputs = [
            {
                "name": _decode(sig.Outputs(i).Name()),
                "tensor_index": int(sig.Outputs(i).TensorIndex()),
                "shape": sg_t[int(sig.Outputs(i).TensorIndex())]["shape"],
                "dtype": sg_t[int(sig.Outputs(i).TensorIndex())]["dtype"],
            }
            for i in range(sig.OutputsLength())
        ]
        signatures_ir.append({
            "name": _decode(sig.SignatureKey()),
            "subgraph_index": sg_idx,
            "inputs": sig_inputs,
            "outputs": sig_outputs,
        })

      # Fallback default signature if model has no SignatureDefs (e.g. openxr mapper).
      if not signatures_ir:
        sg0 = subgraphs_ir[0]
        sg_t = sg0["tensors"]
        signatures_ir.append({
            "name": "serving_default",
            "subgraph_index": 0,
            "inputs": [
                {
                    "name": sg_t[idx]["name"] or f"input_{k}",
                    "tensor_index": idx,
                    "shape": sg_t[idx]["shape"],
                    "dtype": sg_t[idx]["dtype"],
                }
                for k, idx in enumerate(sg0["inputs"])
            ],
            "outputs": [
                {
                    "name": sg_t[idx]["name"] or f"output_{k}",
                    "tensor_index": idx,
                    "shape": sg_t[idx]["shape"],
                    "dtype": sg_t[idx]["dtype"],
                }
                for k, idx in enumerate(sg0["outputs"])
            ],
        })

  weights_path = out_dir / "weights.safetensors"
  graph_path = out_dir / "graph.json"
  _write_safetensors(weights_path, weights)

  graph_ir = {
      "model_name": model_name,
      "source_tflite": str(tflite_path),
      "format_version": 1,
      "signatures": signatures_ir,
      "subgraphs": subgraphs_ir,
  }
  graph_path.write_text(json.dumps(graph_ir, separators=(",", ":")) + "\n", encoding="utf-8")

  # Copy sibling metadata.json if present.
  src_meta = tflite_path.parent / "metadata.json"
  if src_meta.is_file():
    shutil.copy2(src_meta, out_dir / "metadata.json")

  print(
      f"Converted {model_name}: {len(weights)} weight tensors -> "
      f"{weights_path.stat().st_size / (1024*1024):.2f} MB safetensors, "
      f"{graph_path.stat().st_size / 1024:.1f} KB graph.json, "
      f"{len(signatures_ir)} signature(s)"
  )


def main() -> None:
  parser = argparse.ArgumentParser(description="Convert TFLite model to MLX safetensors + graph.json.")
  parser.add_argument("--tflite", type=Path, required=True, help="Path to source .tflite file.")
  parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
  parser.add_argument("--name", default=None, help="Optional model name.")
  args = parser.parse_args()
  convert_model(args.tflite, args.out_dir, model_name=args.name)


if __name__ == "__main__":
  main()
