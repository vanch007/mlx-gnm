"""Pure-MLX executor for TFLite graphs exported by `tools/convert_tflite_to_mlx.py`.

Zero dependency on tensorflow, jax, torch, or ai_edge_litert.
Supports all 38 unique TFLite operators present across GNM v4 models:
  OpenXR Expression Mapper, GLR edge_xxs, GLR vit_large, and GMR vit_large.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np


_DTYPE_MAP: dict[str, mx.Dtype] = {
    "FLOAT32": mx.float32,
    "FLOAT16": mx.float16,
    "INT32": mx.int32,
    "INT64": mx.int64,
    "INT16": mx.int16,
    "INT8": mx.int8,
    "UINT8": mx.uint8,
    "UINT32": mx.uint32,
    "BOOL": mx.bool_,
}


def _apply_fused_activation(x: mx.array, name: str | None) -> mx.array:
  if not name or name == "NONE":
    return x
  if name == "RELU":
    return mx.maximum(x, 0)
  if name == "RELU6":
    return mx.clip(x, 0, 6)
  if name == "RELU_N1_TO_1":
    return mx.clip(x, -1, 1)
  if name == "RELU_0_TO_1":
    return mx.clip(x, 0, 1)
  if name == "TANH":
    return mx.tanh(x)
  raise NotImplementedError(f"Unsupported fused activation: {name}")


def _gelu(x: mx.array, approximate: bool) -> mx.array:
  if approximate:
    # tanh approximation matching TF/TFLite Gelu(approximate=True)
    return 0.5 * x * (1.0 + mx.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x * x * x))))
  return 0.5 * x * (1.0 + mx.erf(x / math.sqrt(2.0)))


def _same_pad_1d(in_size: int, kernel: int, stride: int, dilation: int) -> tuple[int, int]:
  eff_k = (kernel - 1) * dilation + 1
  out_size = (in_size + stride - 1) // stride
  total_pad = max((out_size - 1) * stride + eff_k - in_size, 0)
  pad_before = total_pad // 2
  pad_after = total_pad - pad_before
  return pad_before, pad_after


def _pad_nhwc_same(
    x: mx.array,
    kh: int,
    kw: int,
    sh: int,
    sw: int,
    dh: int,
    dw: int,
) -> mx.array:
  _, h, w, _ = x.shape
  pt, pb = _same_pad_1d(int(h), kh, sh, dh)
  pl, pr = _same_pad_1d(int(w), kw, sw, dw)
  if pt or pb or pl or pr:
    x = mx.pad(x, [(0, 0), (pt, pb), (pl, pr), (0, 0)])
  return x


def _as_py_ints(val: mx.array | np.ndarray) -> list[int]:
  if isinstance(val, mx.array):
    return [int(v) for v in np.asarray(val).reshape(-1)]
  return [int(v) for v in np.asarray(val).reshape(-1)]


def _exec_strided_slice(
    x: mx.array,
    begin_arr: mx.array,
    end_arr: mx.array,
    strides_arr: mx.array,
    opts: dict[str, Any],
) -> mx.array:
  begin = _as_py_ints(begin_arr)
  end = _as_py_ints(end_arr)
  strides = _as_py_ints(strides_arr)
  begin_mask = int(opts.get("begin_mask", 0))
  end_mask = int(opts.get("end_mask", 0))
  ellipsis_mask = int(opts.get("ellipsis_mask", 0))
  new_axis_mask = int(opts.get("new_axis_mask", 0))
  shrink_axis_mask = int(opts.get("shrink_axis_mask", 0))

  if ellipsis_mask != 0:
    # Expand ellipsis into full slices
    raise NotImplementedError("STRIDED_SLICE with non-zero ellipsis_mask is not implemented")

  n_specs = len(begin)
  slices: list[Any] = []
  shrink_axes: list[int] = []
  new_axes: list[int] = []
  in_dim = 0
  out_dim = 0
  for i in range(n_specs):
    bit = 1 << i
    if new_axis_mask & bit:
      slices.append(None)
      new_axes.append(out_dim)
      out_dim += 1
      continue
    if in_dim >= x.ndim:
      break
    if shrink_axis_mask & bit:
      idx = begin[i]
      if idx < 0:
        idx += x.shape[in_dim]
      slices.append(idx)
      shrink_axes.append(i)
      in_dim += 1
      continue
    st = strides[i] if i < len(strides) else 1
    b = None if (begin_mask & bit) else begin[i]
    e = None if (end_mask & bit) else end[i]
    slices.append(slice(b, e, st))
    in_dim += 1
    out_dim += 1
  while in_dim < x.ndim:
    slices.append(slice(None))
    in_dim += 1
  return x[tuple(slices)]


def _exec_gather_nd(params: mx.array, indices: mx.array) -> mx.array:
  idx_shape = indices.shape
  k = idx_shape[-1]
  out_shape = idx_shape[:-1] + params.shape[k:]
  idx_i = indices.astype(mx.int32).reshape(-1, k)
  strides = []
  acc = 1
  for d in reversed(params.shape[:k]):
    strides.append(acc)
    acc *= d
  strides.reverse()
  flat_idx = idx_i[:, 0] * strides[0]
  for j in range(1, k):
    flat_idx = flat_idx + idx_i[:, j] * strides[j]
  flat_params = params.reshape((acc,) + params.shape[k:])
  gathered = flat_params[flat_idx]
  return gathered.reshape(out_shape)


_PRECISION_DTYPE: dict[str, mx.Dtype | None] = {
    "fp32": None,
    "fp16_mixed": mx.float16,
    "bf16_mixed": mx.bfloat16,
}


class TFLiteMLXGraph:
  """Executes exported TFLite graph.json + weights.safetensors using pure MLX.

  Supports:
    - `precision`: `"fp32"` (exact reference), `"fp16_mixed"` (selective FP16 for large
      MatMul/Conv weights + FP32 LayerNorm self-square / Softmax / Div / Transcendentals,
      -50% weight RAM & ~0.06 mm vertex parity), or `"bf16_mixed"`.
    - `compile_graph`: fuses the op graph with `mx.compile` (and `mx.compile(mx.vmap(...))`
      when called with `batch > 1` on batch-1 TFLite signatures).
  """

  def __init__(
      self,
      model_dir: str | Path,
      *,
      device: mx.Device | None = None,
      precision: str = "fp32",
      compile_graph: bool = True,
  ) -> None:
    if precision not in _PRECISION_DTYPE:
      raise ValueError(
          f"Unsupported precision {precision!r}. Expected one of: {tuple(_PRECISION_DTYPE.keys())}"
      )
    self.model_dir = Path(model_dir)
    self.device = device
    self.precision: str = precision
    self._low_dtype: mx.Dtype | None = _PRECISION_DTYPE[precision]
    self.compile_graph: bool = bool(compile_graph)
    self.graph: dict[str, Any] = json.loads((self.model_dir / "graph.json").read_text(encoding="utf-8"))
    self.model_name: str = self.graph.get("model_name", self.model_dir.name)
    raw_weights: dict[str, mx.array] = mx.load(str(self.model_dir / "weights.safetensors"))
    if self._low_dtype is not None:
      # Selective mixed precision: cast large FLOAT32 weight tensors (>= 4096 elems) to low_dtype
      # while keeping LayerNorm/camera/regression small constants in full FLOAT32.
      self.weights: dict[str, mx.array] = {
          k: (v.astype(self._low_dtype) if (v.dtype == mx.float32 and v.size >= 4096) else v)
          for k, v in raw_weights.items()
      }
      mx.eval(*self.weights.values())
    else:
      self.weights = raw_weights
    # Keep numpy copies of tiny INT32/INT64 constant tensors (shapes/perm/axes/slices)
    # so shape ops avoid GPU->CPU sync overhead on every call and stay mx.compile-traceable.
    self._const_np: dict[str, np.ndarray] = {}
    self._compiled_cache: dict[tuple[str, bool], Any] = {}
    self.subgraphs: list[dict[str, Any]] = self.graph["subgraphs"]
    self.signatures: dict[str, dict[str, Any]] = {
        sig["name"]: sig for sig in self.graph["signatures"]
    }
    # Precompute last-consumer op index for each tensor in each subgraph
    # so dead intermediate activations can be freed immediately.
    self._last_use: list[dict[int, int]] = []
    for sg in self.subgraphs:
      lu: dict[int, int] = {}
      for op_idx, op in enumerate(sg["ops"]):
        for t_idx in op["inputs"]:
          if t_idx >= 0:
            lu[t_idx] = op_idx
      for out_idx in sg["outputs"]:
        lu[out_idx] = len(sg["ops"]) + 1
      self._last_use.append(lu)
      # Pre-cache small integer constants
      for t in sg["tensors"]:
        bk = t.get("buffer_key")
        if bk and bk in self.weights and t["dtype"] in ("INT32", "INT64", "BOOL"):
          arr = self.weights[bk]
          if arr.size <= 64 and bk not in self._const_np:
            self._const_np[bk] = np.asarray(arr)

  @property
  def weight_bytes(self) -> int:
    return sum(int(v.nbytes) for v in self.weights.values())

  @property
  def signature_names(self) -> tuple[str, ...]:
    return tuple(self.signatures.keys())

  def _get_const_np(self, sg: dict[str, Any], env: dict[int, mx.array], t_idx: int) -> np.ndarray:
    bk = sg["tensors"][t_idx].get("buffer_key")
    if bk and bk in self._const_np:
      return self._const_np[bk]
    return np.asarray(env[t_idx])

  def _eval_subgraph_tuple(
      self,
      sig: dict[str, Any],
      ordered_inputs: tuple[mx.array, ...],
  ) -> tuple[mx.array, ...]:
    sg_idx = int(sig["subgraph_index"])
    sg = self.subgraphs[sg_idx]
    tensors_meta = sg["tensors"]
    last_use = self._last_use[sg_idx]
    low_dtype = self._low_dtype

    env: dict[int, mx.array] = {}
    for t_idx, t_meta in enumerate(tensors_meta):
      bk = t_meta.get("buffer_key")
      if bk is not None:
        env[t_idx] = self.weights[bk]

    for spec, arr in zip(sig["inputs"], ordered_inputs):
      t_idx = int(spec["tensor_index"])
      expected_dtype = _DTYPE_MAP[tensors_meta[t_idx]["dtype"]]
      if arr.dtype != expected_dtype:
        arr = arr.astype(expected_dtype)
      env[t_idx] = arr

    output_indices = {int(spec["tensor_index"]) for spec in sig["outputs"]}
    const_indices = {t_idx for t_idx, t_meta in enumerate(tensors_meta) if t_meta.get("buffer_key") is not None}

    for op_idx, op in enumerate(sg["ops"]):
      opcode = op["opcode"]
      in_idxs = op["inputs"]
      out_idxs = op["outputs"]
      opts = op.get("options", {})

      def _in(k: int) -> mx.array | None:
        if k >= len(in_idxs) or in_idxs[k] < 0:
          return None
        return env[in_idxs[k]]

      if opcode == "ADD":
        out = _apply_fused_activation(_in(0) + _in(1), opts.get("fused_activation"))
        env[out_idxs[0]] = out
      elif opcode == "SUB":
        out = _apply_fused_activation(_in(0) - _in(1), opts.get("fused_activation"))
        env[out_idxs[0]] = out
      elif opcode == "MUL":
        if low_dtype is not None and len(in_idxs) >= 2 and in_idxs[0] == in_idxs[1]:
          # LayerNorm variance in TFLite is lowered as MUL(x, x): compute in FP32 to prevent FP16 overflow!
          xf = _in(0).astype(mx.float32)
          out = _apply_fused_activation(xf * xf, opts.get("fused_activation"))
        else:
          out = _apply_fused_activation(_in(0) * _in(1), opts.get("fused_activation"))
        env[out_idxs[0]] = out
      elif opcode == "DIV":
        if low_dtype is not None:
          out = _apply_fused_activation(_in(0).astype(mx.float32) / _in(1).astype(mx.float32), opts.get("fused_activation"))
        else:
          out = _apply_fused_activation(_in(0) / _in(1), opts.get("fused_activation"))
        env[out_idxs[0]] = out
      elif opcode == "MAXIMUM":
        env[out_idxs[0]] = mx.maximum(_in(0), _in(1))
      elif opcode == "MINIMUM":
        env[out_idxs[0]] = mx.minimum(_in(0), _in(1))
      elif opcode == "ABS":
        env[out_idxs[0]] = mx.abs(_in(0))
      elif opcode == "NEG":
        env[out_idxs[0]] = -_in(0)
      elif opcode == "EXP":
        env[out_idxs[0]] = mx.exp(_in(0).astype(mx.float32) if low_dtype is not None else _in(0))
      elif opcode == "LOG":
        env[out_idxs[0]] = mx.log(_in(0).astype(mx.float32) if low_dtype is not None else _in(0))
      elif opcode == "RSQRT":
        env[out_idxs[0]] = mx.rsqrt(_in(0).astype(mx.float32) if low_dtype is not None else _in(0))
      elif opcode == "SQUARE":
        x = _in(0).astype(mx.float32) if low_dtype is not None else _in(0)
        env[out_idxs[0]] = x * x
      elif opcode == "SIGN":
        env[out_idxs[0]] = mx.sign(_in(0))
      elif opcode == "SIN":
        env[out_idxs[0]] = mx.sin(_in(0).astype(mx.float32) if low_dtype is not None else _in(0))
      elif opcode == "COS":
        env[out_idxs[0]] = mx.cos(_in(0).astype(mx.float32) if low_dtype is not None else _in(0))
      elif opcode == "LOGISTIC":
        env[out_idxs[0]] = mx.sigmoid(_in(0).astype(mx.float32) if low_dtype is not None else _in(0))
      elif opcode == "RELU":
        env[out_idxs[0]] = mx.maximum(_in(0), 0)
      elif opcode == "RELU_0_TO_1":
        env[out_idxs[0]] = mx.clip(_in(0), 0, 1)
      elif opcode == "GELU":
        x = _in(0).astype(low_dtype) if low_dtype is not None else _in(0)
        env[out_idxs[0]] = _gelu(x, bool(opts.get("approximate", False)))
      elif opcode == "SOFTMAX":
        beta = float(opts.get("beta", 1.0))
        x = _in(0)
        if low_dtype is not None:
          env[out_idxs[0]] = mx.softmax(x.astype(mx.float32) * beta, axis=-1).astype(low_dtype)
        else:
          env[out_idxs[0]] = mx.softmax(x * beta, axis=-1)
      elif opcode == "LESS":
        env[out_idxs[0]] = _in(0) < _in(1)
      elif opcode == "LESS_EQUAL":
        env[out_idxs[0]] = _in(0) <= _in(1)
      elif opcode == "GREATER_EQUAL":
        env[out_idxs[0]] = _in(0) >= _in(1)
      elif opcode in ("SELECT", "SELECT_V2"):
        env[out_idxs[0]] = mx.where(_in(0), _in(1), _in(2))
      elif opcode == "CAST":
        target_dtype = _DTYPE_MAP[tensors_meta[out_idxs[0]]["dtype"]]
        env[out_idxs[0]] = _in(0).astype(target_dtype)
      elif opcode == "MEAN":
        axes = tuple(int(a) for a in self._get_const_np(sg, env, in_idxs[1]).reshape(-1))
        keep_dims = bool(opts.get("keep_dims", False))
        x = _in(0).astype(mx.float32) if low_dtype is not None else _in(0)
        env[out_idxs[0]] = mx.mean(x, axis=axes, keepdims=keep_dims)
      elif opcode == "RESHAPE":
        x = _in(0)
        if len(in_idxs) >= 2 and in_idxs[1] >= 0:
          new_shape = [int(d) for d in self._get_const_np(sg, env, in_idxs[1]).reshape(-1)]
        else:
          new_shape = [int(d) for d in opts.get("new_shape", [])]
        env[out_idxs[0]] = mx.reshape(x, new_shape)
      elif opcode == "TRANSPOSE":
        perm = [int(p) for p in self._get_const_np(sg, env, in_idxs[1]).reshape(-1)]
        env[out_idxs[0]] = mx.transpose(_in(0), axes=perm)
      elif opcode == "CONCATENATION":
        axis = int(opts.get("axis", 0))
        xs = [env[idx] for idx in in_idxs if idx >= 0]
        env[out_idxs[0]] = _apply_fused_activation(
            mx.concatenate(xs, axis=axis), opts.get("fused_activation")
        )
      elif opcode == "SPLIT":
        axis = int(self._get_const_np(sg, env, in_idxs[0]).reshape(-1)[0])
        num_splits = int(opts.get("num_splits", len(out_idxs)))
        parts = mx.split(_in(1), num_splits, axis=axis)
        for o_idx, part in zip(out_idxs, parts):
          env[o_idx] = part
      elif opcode == "PACK":
        axis = int(opts.get("axis", 0))
        xs = [env[idx] for idx in in_idxs if idx >= 0]
        env[out_idxs[0]] = mx.stack(xs, axis=axis)
      elif opcode == "SLICE":
        x = _in(0)
        begin = [int(v) for v in self._get_const_np(sg, env, in_idxs[1]).reshape(-1)]
        size = [int(v) for v in self._get_const_np(sg, env, in_idxs[2]).reshape(-1)]
        slices = []
        for d, (b, s) in enumerate(zip(begin, size)):
          e = x.shape[d] if s == -1 else b + s
          slices.append(slice(b, e))
        env[out_idxs[0]] = x[tuple(slices)]
      elif opcode == "STRIDED_SLICE":
        env[out_idxs[0]] = _exec_strided_slice(
            _in(0),
            mx.array(self._get_const_np(sg, env, in_idxs[1])),
            mx.array(self._get_const_np(sg, env, in_idxs[2])),
            mx.array(self._get_const_np(sg, env, in_idxs[3])),
            opts,
        )
      elif opcode == "GATHER_ND":
        env[out_idxs[0]] = _exec_gather_nd(_in(0), _in(1))
      elif opcode == "FULLY_CONNECTED":
        x = _in(0)
        w = _in(1)  # (out_features, in_features)
        b = _in(2)
        keep_num_dims = bool(opts.get("keep_num_dims", False))
        orig_shape = x.shape
        if not keep_num_dims and x.ndim > 2:
          x = mx.reshape(x, (-1, orig_shape[-1]))
        if low_dtype is not None:
          if w.dtype == low_dtype:
            y = x.astype(low_dtype) @ mx.transpose(w)
            if b is not None:
              y = y + b.astype(low_dtype)
          else:
            y = x.astype(mx.float32) @ mx.transpose(w.astype(mx.float32))
            if b is not None:
              y = y + b.astype(mx.float32)
        else:
          y = x @ mx.transpose(w)
          if b is not None:
            y = y + b
        if not keep_num_dims and len(orig_shape) > 2:
          y = mx.reshape(y, orig_shape[:-1] + (w.shape[0],))
        env[out_idxs[0]] = _apply_fused_activation(y, opts.get("fused_activation"))
      elif opcode == "BATCH_MATMUL":
        x = _in(0)
        y = _in(1)
        if low_dtype is not None:
          x = x.astype(low_dtype)
          y = y.astype(low_dtype)
        if opts.get("adj_x", False):
          x = mx.swapaxes(x, -1, -2)
        if opts.get("adj_y", False):
          y = mx.swapaxes(y, -1, -2)
        env[out_idxs[0]] = x @ y
      elif opcode == "CONV_2D":
        x = _in(0)
        w = _in(1)  # (C_out, kH, kW, C_in_per_group)
        b = _in(2)
        if low_dtype is not None:
          x = x.astype(w.dtype)
        sh = int(opts.get("stride_h", 1))
        sw = int(opts.get("stride_w", 1))
        dh = int(opts.get("dilation_h", 1))
        dw = int(opts.get("dilation_w", 1))
        padding_mode = opts.get("padding", "VALID")
        groups = int(x.shape[-1]) // int(w.shape[-1])
        if padding_mode == "SAME":
          x = _pad_nhwc_same(x, int(w.shape[1]), int(w.shape[2]), sh, sw, dh, dw)
        y = mx.conv2d(x, w, stride=(sh, sw), padding=(0, 0), dilation=(dh, dw), groups=groups)
        if b is not None:
          y = y + (b.astype(w.dtype) if low_dtype is not None else b)
        env[out_idxs[0]] = _apply_fused_activation(y, opts.get("fused_activation"))
      elif opcode == "DEPTHWISE_CONV_2D":
        x = _in(0)
        w = _in(1)  # TFLite: (1, kH, kW, C_in * depth_multiplier)
        b = _in(2)
        if low_dtype is not None:
          x = x.astype(w.dtype)
        sh = int(opts.get("stride_h", 1))
        sw = int(opts.get("stride_w", 1))
        dh = int(opts.get("dilation_h", 1))
        dw = int(opts.get("dilation_w", 1))
        padding_mode = opts.get("padding", "VALID")
        _, kh, kw, c_out = w.shape
        c_in = int(x.shape[-1])
        if padding_mode == "SAME":
          x = _pad_nhwc_same(x, int(kh), int(kw), sh, sw, dh, dw)
        w_mlx = mx.transpose(w[0], axes=(2, 0, 1))[..., None]
        y = mx.conv2d(x, w_mlx, stride=(sh, sw), padding=(0, 0), dilation=(dh, dw), groups=c_in)
        if b is not None:
          y = y + (b.astype(w.dtype) if low_dtype is not None else b)
        env[out_idxs[0]] = _apply_fused_activation(y, opts.get("fused_activation"))
      else:
        raise NotImplementedError(f"Unsupported TFLite operator: {opcode}")

      # Free dead intermediate activations
      for t_idx in in_idxs:
        if t_idx >= 0 and t_idx not in const_indices and t_idx not in output_indices:
          if last_use.get(t_idx, -1) <= op_idx:
            env.pop(t_idx, None)

    out_arrays: list[mx.array] = []
    for spec in sig["outputs"]:
      o_idx = int(spec["tensor_index"])
      arr = env[o_idx]
      target_dt = _DTYPE_MAP[tensors_meta[o_idx]["dtype"]]
      if arr.dtype != target_dt:
        arr = arr.astype(target_dt)
      out_arrays.append(arr)
    return tuple(out_arrays)

  def _get_executor(self, signature: str, *, batched: bool):
    key = (signature, batched)
    fn = self._compiled_cache.get(key)
    if fn is not None:
      return fn
    sig = self.signatures[signature]
    out_specs = sig["outputs"]
    squeeze_flags = tuple(bool(s["shape"] and int(s["shape"][0]) == 1) for s in out_specs)

    if not batched:
      def _single(*args: mx.array) -> tuple[mx.array, ...]:
        return self._eval_subgraph_tuple(sig, args)
      fn = mx.compile(_single) if self.compile_graph else _single
    else:
      def _one_item(*args: mx.array) -> tuple[mx.array, ...]:
        outs = self._eval_subgraph_tuple(sig, tuple(a[None] for a in args))
        return tuple(o[0] if sq else o for o, sq in zip(outs, squeeze_flags))
      vfn = mx.vmap(_one_item)
      fn = mx.compile(vfn) if self.compile_graph else vfn

    self._compiled_cache[key] = fn
    return fn

  def run(
      self,
      inputs: dict[str, mx.array | np.ndarray],
      *,
      signature: str | None = None,
  ) -> dict[str, mx.array]:
    if signature is None:
      signature = next(iter(self.signatures.keys()))
    if signature not in self.signatures:
      raise ValueError(
          f"Unknown signature {signature!r}. Available: {self.signature_names}"
      )
    sig = self.signatures[signature]
    expected_names = {spec["name"] for spec in sig["inputs"]}
    for name in inputs:
      if name not in expected_names:
        raise ValueError(
            f"Unexpected input {name!r} for signature {signature!r}. "
            f"Expected: {tuple(spec['name'] for spec in sig['inputs'])}"
        )

    ordered: list[mx.array] = []
    batch_sizes: list[int] = []
    for spec in sig["inputs"]:
      name = spec["name"]
      if name not in inputs:
        raise ValueError(f"Missing required input {name!r} for signature {signature!r}")
      val = inputs[name]
      arr = val if isinstance(val, mx.array) else mx.array(val)
      ordered.append(arr)
      decl_shape = spec.get("shape") or []
      if decl_shape and int(decl_shape[0]) == 1 and arr.ndim >= 1:
        batch_sizes.append(int(arr.shape[0]))

    batched = bool(batch_sizes) and all(b > 1 for b in batch_sizes) and len(set(batch_sizes)) == 1
    executor = self._get_executor(signature, batched=batched)
    out_tuple = executor(*ordered)
    return {spec["name"]: out for spec, out in zip(sig["outputs"], out_tuple)}
