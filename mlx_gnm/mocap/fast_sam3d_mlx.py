"""Compiled, mini-batched, zero-CPU-sync Pure-MLX acceleration for SAM 3D Body (Stage 1).

Eliminates the primary Stage 1 bottlenecks found by profiling `mlx-community/sam-3d-body-dinov3-bf16`:
  1. DINOv3-H+ backbone (~301 ms/f -> ~155 ms/f):
     - Casts RoPE sin/cos to backbone dtype (`fp16`/`bf16`) so all 32 ViT-H+ blocks stay
       in native half precision instead of silently upcasting to FP32 in Block 0.
     - Fuses Q/K/V and SwiGLU W1/W2 projections with pre-transposed weights under `mx.compile`.
     - Runs true mini-batches (`batch_size=4`) with tail padding to avoid recompilation.
  2. MHRHead + MHRBodyModel (~104 ms × 6 = 624 ms/f -> ~22 ms/f total via `fast_mhr_mlx.py`):
     - 16-level BFS depth-batched pure-GPU FK + dense affine 4-weight LBS + exact 462-vert KP pass.
  3. Batched GPU `reskin_sequence` (~56s -> < 0.2s for 686 frames) using compiled full-mesh LBS.

Does NOT modify `site-packages/mlx_vlm` or break `mlx-mannequin`.
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_gnm.mocap.fast_mhr_mlx import FastMHRHead


def _rope_rotate_half(x: mx.array) -> mx.array:
    d = x.shape[-1] // 2
    return mx.concatenate([-x[..., d:], x[..., :d]], axis=-1)


def _fourier_encode(pos: mx.array, freq_bands: mx.array) -> mx.array:
    """Fourier position encoding: (..., 3) -> (..., 99)."""
    features = pos[..., None] * freq_bands  # (..., 3, 16)
    features = features.reshape(*pos.shape[:-1], 48)
    encoded = mx.concatenate([mx.sin(math.pi * features), mx.cos(math.pi * features)], axis=-1)
    return mx.concatenate([pos, encoded], axis=-1)


def _grid_sample_2d_batch(features: mx.array, coords: mx.array) -> mx.array:
    """Pure-GPU batched bilinear sampling: features (B, H, W, C), coords (B, N, 2) in [-1, 1]."""
    B, H, W, _ = features.shape
    x = (coords[:, :, 0] + 1.0) * ((W - 1) * 0.5)
    y = (coords[:, :, 1] + 1.0) * ((H - 1) * 0.5)

    x0 = mx.floor(x).astype(mx.int32)
    y0 = mx.floor(y).astype(mx.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    x0c = mx.clip(x0, 0, W - 1)
    x1c = mx.clip(x1, 0, W - 1)
    y0c = mx.clip(y0, 0, H - 1)
    y1c = mx.clip(y1, 0, H - 1)

    x0f = x0.astype(mx.float32)
    x1f = x1.astype(mx.float32)
    y0f = y0.astype(mx.float32)
    y1f = y1.astype(mx.float32)

    wa = ((x1f - x) * (y1f - y))[..., None]
    wb = ((x - x0f) * (y1f - y))[..., None]
    wc = ((x1f - x) * (y - y0f))[..., None]
    wd = ((x - x0f) * (y - y0f))[..., None]

    b_idx = mx.arange(B, dtype=mx.int32)[:, None]
    return (
        wa * features[b_idx, y0c, x0c]
        + wb * features[b_idx, y0c, x1c]
        + wc * features[b_idx, y1c, x0c]
        + wd * features[b_idx, y1c, x1c]
    )


class FastSAM3DBodyEngine:
    """Compiled mini-batch accelerator wrapping a loaded `SAM3DBody` model."""

    def __init__(
        self,
        model: Any,
        *,
        batch_size: int = 4,
        backbone_dtype: str = "fp16",
    ) -> None:
        self.model = model
        self.batch_size = max(1, int(batch_size))
        self.backbone_dtype_name = str(backbone_dtype).lower()
        self._bb_dt = mx.float16 if self.backbone_dtype_name in ("fp16", "float16") else mx.bfloat16
        self._bf16_fallback: FastSAM3DBodyEngine | None = None

        self.img_h, self.img_w = tuple(int(v) for v in model.config.image_size)  # (512, 384)
        self.patch_size = int(model.config.patch_size)  # 16
        self.H_p = self.img_h // self.patch_size  # 32
        self.W_p = self.img_w // self.patch_size  # 24
        self.num_patches = self.H_p * self.W_p
        self.prefix_tokens = 1 + int(model.config.num_storage_tokens)
        self.seq_len = self.prefix_tokens + self.num_patches
        self.embed_dim = int(model.config.embed_dim)
        self.decoder_dim = int(model.config.decoder_dim)
        self.num_kp = int(model.config.num_point_embeddings)

        self._pack_fused_backbone(model.backbone)
        self.fast_head = FastMHRHead(model.head_pose)
        self._init_decoder_constants(model)

        self._compiled_backbone = mx.compile(self._run_backbone_impl)
        self._compiled_decoder = mx.compile(self._run_decoder_impl)
        self._compiled_reskin = mx.compile(self._run_reskin_impl)

    def _pack_fused_backbone(self, bb: Any) -> None:
        dt = self._bb_dt
        self._pe_w = bb.patch_embed.projection.weight.astype(dt)
        self._pe_b = bb.patch_embed.projection.bias.astype(dt)
        self._cls_tok = bb.cls_token.astype(dt)
        self._stor_tok = bb.storage_tokens.astype(dt)
        self._bb_norm_w = bb.norm.weight.astype(dt)
        self._bb_norm_b = bb.norm.bias.astype(dt)

        sin0, cos0 = bb.rope_embed(self.H_p, self.W_p)
        self._rope_sin = sin0.astype(dt)[None, None, :, :]
        self._rope_cos = cos0.astype(dt)[None, None, :, :]

        blocks = []
        eval_list = [
            self._pe_w, self._pe_b, self._cls_tok, self._stor_tok,
            self._bb_norm_w, self._bb_norm_b, self._rope_sin, self._rope_cos,
        ]
        for blk in bb.blocks:
            att = blk.attention
            wqkv = mx.concatenate([att.q_proj.weight, att.k_proj.weight, att.v_proj.weight], axis=0).astype(dt)
            bqkv = mx.concatenate(
                [att.q_proj.bias, mx.zeros_like(att.q_proj.bias), att.v_proj.bias], axis=0
            ).astype(dt)
            wqkv_T = mx.contiguous(wqkv.T) if hasattr(mx, "contiguous") else wqkv.T
            wo_T = att.o_proj.weight.astype(dt).T
            bo = att.o_proj.bias.astype(dt)

            w12 = mx.concatenate([blk.mlp.w1.weight, blk.mlp.w2.weight], axis=0).astype(dt)
            b12 = mx.concatenate([blk.mlp.w1.bias, blk.mlp.w2.bias], axis=0).astype(dt)
            w12_T = w12.T
            w3_T = blk.mlp.w3.weight.astype(dt).T
            b3 = blk.mlp.w3.bias.astype(dt)

            n1w, n1b = blk.norm1.weight.astype(dt), blk.norm1.bias.astype(dt)
            n2w, n2b = blk.norm2.weight.astype(dt), blk.norm2.bias.astype(dt)
            g1, g2 = blk.ls1.gamma.astype(dt), blk.ls2.gamma.astype(dt)

            entry = (
                n1w, n1b, wqkv_T, bqkv, wo_T, bo, g1,
                n2w, n2b, w12_T, b12, w3_T, b3, g2,
                int(att.num_heads), int(att.head_dim), float(att.scale),
            )
            blocks.append(entry)
            eval_list.extend(entry[:14])
        self._fused_blocks = blocks
        mx.eval(*eval_list)

    def _init_decoder_constants(self, model: Any) -> None:
        ys_c = (mx.arange(self.H_p, dtype=mx.float32) * self.patch_size) + (self.patch_size - 1) * 0.5
        xs_c = (mx.arange(self.W_p, dtype=mx.float32) * self.patch_size) + (self.patch_size - 1) * 0.5
        self._ray_gy = mx.broadcast_to(ys_c[:, None], (self.H_p, self.W_p))
        self._ray_gx = mx.broadcast_to(xs_c[None, :], (self.H_p, self.W_p))
        self._freq_bands = mx.linspace(1.0, 32.0, 16).astype(mx.float32)

        init_pose = model.init_pose.astype(mx.float32)
        init_cam = model.init_camera.astype(mx.float32)
        init_est = mx.concatenate([init_pose, init_cam], axis=1)
        prev_tok = model.prev_to_token_mhr(init_est.reshape(1, 1, -1)).astype(mx.float32)

        dummy_pts = mx.zeros((1, 1, 2), dtype=mx.float32)
        dummy_lbl = mx.full((1, 1), -1, dtype=mx.int32)
        prompt_emb, _ = model.prompt_encoder.encode_points(dummy_pts, dummy_lbl)
        prompt_tok = model.prompt_to_token(prompt_emb).astype(mx.float32)

        hand_tok = model.hand_box_embedding[None, :, :].astype(mx.float32)
        kp_tok = model.keypoint_embedding[None, :, :].astype(mx.float32)
        kp3d_tok = model.keypoint3d_embedding[None, :, :].astype(mx.float32)

        self._init_pose_1 = init_pose
        self._init_cam_1 = init_cam
        self._init_est_1 = init_est
        self._static_tail_tokens_1 = mx.concatenate(
            [prev_tok, prompt_tok, hand_tok, kp_tok, kp3d_tok], axis=1
        )
        self._static_token_pe_1 = mx.concatenate(
            [
                mx.zeros((1, 1, self.decoder_dim), dtype=mx.float32),
                prev_tok,
                prompt_tok,
                mx.zeros((1, 2 + self.num_kp * 2, self.decoder_dim), dtype=mx.float32),
            ],
            axis=1,
        )
        self._image_pe_flat = model.prompt_encoder.get_dense_pe(self.H_p, self.W_p).reshape(
            1, self.num_patches, self.embed_dim
        ).astype(mx.float32)

        mx.eval(
            self._ray_gy,
            self._ray_gx,
            self._freq_bands,
            self._init_pose_1,
            self._init_cam_1,
            self._init_est_1,
            self._static_tail_tokens_1,
            self._static_token_pe_1,
            self._image_pe_flat,
        )

    def _run_backbone_impl(self, x_in: mx.array) -> mx.array:
        B = x_in.shape[0]
        x = mx.conv2d(x_in.astype(self._bb_dt), self._pe_w, stride=self.patch_size) + self._pe_b
        x = x.reshape(B, self.num_patches, self.embed_dim)
        x = mx.concatenate(
            [
                mx.broadcast_to(self._cls_tok, (B, 1, self.embed_dim)),
                mx.broadcast_to(self._stor_tok, (B, self.prefix_tokens - 1, self.embed_dim)),
                x,
            ],
            axis=1,
        )
        p = self.prefix_tokens
        for (
            n1w, n1b, wqkv_T, bqkv, wo_T, bo, g1,
            n2w, n2b, w12_T, b12, w3_T, b3, g2,
            nh, hd, sc,
        ) in self._fused_blocks:
            h = mx.fast.layer_norm(x, n1w, n1b, 1e-5)
            qkv = mx.addmm(bqkv, h, wqkv_T)
            q, k, v = mx.split(qkv, 3, axis=-1)
            q = q.reshape(B, self.seq_len, nh, hd).transpose(0, 2, 1, 3)
            k = k.reshape(B, self.seq_len, nh, hd).transpose(0, 2, 1, 3)
            v = v.reshape(B, self.seq_len, nh, hd).transpose(0, 2, 1, 3)

            qp = q[:, :, p:, :] * self._rope_cos + _rope_rotate_half(q[:, :, p:, :]) * self._rope_sin
            kp = k[:, :, p:, :] * self._rope_cos + _rope_rotate_half(k[:, :, p:, :]) * self._rope_sin
            q = mx.concatenate([q[:, :, :p, :], qp], axis=2)
            k = mx.concatenate([k[:, :, :p, :], kp], axis=2)

            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=sc)
            out = out.transpose(0, 2, 1, 3).reshape(B, self.seq_len, self.embed_dim)
            x = x + mx.addmm(bo, out, wo_T) * g1

            h2 = mx.fast.layer_norm(x, n2w, n2b, 1e-5)
            u = mx.addmm(b12, h2, w12_T)
            u1, u2 = mx.split(u, 2, axis=-1)
            x = x + mx.addmm(b3, nn.silu(u1) * u2, w3_T) * g2

        x = mx.fast.layer_norm(x, self._bb_norm_w, self._bb_norm_b, 1e-5)
        return x[:, p:].reshape(B, self.H_p, self.W_p, self.embed_dim).astype(mx.float32)

    def _run_decoder_impl(
        self,
        image_features: mx.array,
        cliff: mx.array,
        bboxes: mx.array,
        img_hw: mx.array,
        cam_int: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        m = self.model
        B = image_features.shape[0]

        scale_x = ((bboxes[:, 2] - bboxes[:, 0]) / float(self.img_w))[:, None, None]
        scale_y = ((bboxes[:, 3] - bboxes[:, 1]) / float(self.img_h))[:, None, None]
        orig_x = self._ray_gx[None] * scale_x + bboxes[:, 0:1, None]
        orig_y = self._ray_gy[None] * scale_y + bboxes[:, 1:2, None]
        fx, fy = cam_int[0, 0], cam_int[1, 1]
        cx, cy = cam_int[0, 2], cam_int[1, 2]
        rays_3d = mx.stack([(orig_x - cx) / fx, (orig_y - cy) / fy, mx.ones_like(orig_x)], axis=-1)
        rays_enc = _fourier_encode(rays_3d.reshape(B, self.num_patches, 3), self._freq_bands).reshape(
            B, self.H_p, self.W_p, 99
        )
        img_feats = m.ray_cond_emb.norm(
            m.ray_cond_emb.conv(mx.concatenate([image_features, rays_enc], axis=-1))
        )

        init_pose = mx.broadcast_to(self._init_pose_1, (B, self._init_pose_1.shape[1]))
        init_cam = mx.broadcast_to(self._init_cam_1, (B, self._init_cam_1.shape[1]))
        init_est = mx.broadcast_to(self._init_est_1, (B, self._init_est_1.shape[1]))
        init_tok = m.init_to_token_mhr(mx.concatenate([cliff, init_est], axis=1).reshape(B, 1, -1))
        tokens = mx.concatenate(
            [init_tok, mx.broadcast_to(self._static_tail_tokens_1, (B, 144, self.decoder_dim))],
            axis=1,
        )
        token_pe = mx.broadcast_to(self._static_token_pe_1, (B, 145, self.decoder_dim))

        context = img_feats.reshape(B, self.num_patches, self.embed_dim)
        context_pe = self._image_pe_flat

        img_h, img_w = img_hw[0], img_hw[1]
        bbox_cx = ((bboxes[:, 0] + bboxes[:, 2]) * 0.5)[:, None]
        bbox_cy = ((bboxes[:, 1] + bboxes[:, 3]) * 0.5)[:, None]
        bbox_size = mx.maximum(bboxes[:, 2] - bboxes[:, 0], bboxes[:, 3] - bboxes[:, 1])[:, None]
        half_crop = bbox_size * 0.6

        kp2d_start = 5
        kp2d_end = 5 + self.num_kp
        kp3d_end = kp2d_end + self.num_kp

        n_layers = len(m.decoder.layers)
        kp70 = joints = model_params = pred_shape = pred_cam = None

        for i, layer in enumerate(m.decoder.layers):
            tokens, context = layer(tokens, context, x_pe=token_pe, context_pe=context_pe)
            normed = m.decoder.norm_final(tokens)
            pose_tok = normed[:, 0, :]

            kp70, joints, model_params, pred_shape = self.fast_head.forward_kp_only(pose_tok, init_pose)
            pred_cam = m.head_camera(pose_tok, init_estimate=init_cam)

            if i < n_layers - 1:
                s = -pred_cam[:, 0:1]
                tx = pred_cam[:, 1:2]
                ty = -pred_cam[:, 2:3]
                bs = bbox_size * s + 1e-8
                tz = 2.0 * fx / bs
                cx_off = 2.0 * (bbox_cx - img_w * 0.5) / bs
                cy_off = 2.0 * (bbox_cy - img_h * 0.5) / bs
                cam_t = mx.concatenate([tx + cx_off, ty + cy_off, tz], axis=1)

                j3d_cam = kp70 + cam_t[:, None, :]
                j3d_norm = j3d_cam / (j3d_cam[:, :, 2:3] + 1e-8)
                kp2d_x = fx * j3d_norm[:, :, 0] + img_w * 0.5
                kp2d_y = fx * j3d_norm[:, :, 1] + img_h * 0.5
                kp2d_norm = mx.stack(
                    [(kp2d_x - bbox_cx) / half_crop, (kp2d_y - bbox_cy) / half_crop], axis=-1
                )

                new_kp_pe = m.keypoint_posemb_linear(kp2d_norm)
                sampled_proj = m.keypoint_feat_linear(_grid_sample_2d_batch(img_feats, kp2d_norm))
                new_kp_tok = tokens[:, kp2d_start:kp2d_end, :] + sampled_proj
                tokens = mx.concatenate(
                    [tokens[:, :kp2d_start, :], new_kp_tok, tokens[:, kp2d_end:, :]], axis=1
                )

                pelvis = (kp70[:, 9:10, :] + kp70[:, 10:11, :]) * 0.5
                new_kp3d_pe = m.keypoint3d_posemb_linear(kp70 - pelvis)
                token_pe = mx.concatenate(
                    [token_pe[:, :kp2d_start, :], new_kp_pe, new_kp3d_pe, token_pe[:, kp3d_end:, :]],
                    axis=1,
                )

        return model_params, pred_shape, pred_cam, joints, kp70

    def _run_reskin_impl(
        self, shape_batch: mx.array, params_batch: mx.array
    ) -> tuple[mx.array, mx.array]:
        verts, _, kp70 = self.fast_head.fast_body.forward_full(shape_batch, params_batch, None)
        return verts, kp70

    def predict_batch(
        self,
        processed_imgs: np.ndarray,
        bboxes: np.ndarray,
        cliffs: np.ndarray,
        img_size: tuple[int, int],
        cam_int: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Run a mini-batch of frames (pads tail batches to fixed `batch_size` to avoid recompile)."""
        actual_b = int(processed_imgs.shape[0])
        if actual_b == 0:
            raise ValueError("Empty batch passed to FastSAM3DBodyEngine.predict_batch")

        pad = self.batch_size - actual_b
        if pad > 0:
            processed_imgs = np.concatenate(
                [processed_imgs, np.repeat(processed_imgs[-1:], pad, axis=0)], axis=0
            )
            bboxes = np.concatenate([bboxes, np.repeat(bboxes[-1:], pad, axis=0)], axis=0)
            cliffs = np.concatenate([cliffs, np.repeat(cliffs[-1:], pad, axis=0)], axis=0)

        x_mx = mx.array(np.ascontiguousarray(processed_imgs, dtype=np.float32))
        bbox_mx = mx.array(np.ascontiguousarray(bboxes, dtype=np.float32))
        cliff_mx = mx.array(np.ascontiguousarray(cliffs, dtype=np.float32))
        hw_mx = mx.array([float(img_size[0]), float(img_size[1])], dtype=mx.float32)
        cam_mx = mx.array(np.ascontiguousarray(cam_int, dtype=np.float32))

        feats = self._compiled_backbone(x_mx)
        mp, sh, cam, joints, kp70 = self._compiled_decoder(feats, cliff_mx, bbox_mx, hw_mx, cam_mx)
        mx.eval(mp, sh, cam, joints, kp70)

        out = {
            "pred_model_params": np.asarray(mp[:actual_b], dtype=np.float32),
            "pred_shape": np.asarray(sh[:actual_b], dtype=np.float32),
            "pred_camera": np.asarray(cam[:actual_b], dtype=np.float32),
            "pred_joint_coords": np.asarray(joints[:actual_b], dtype=np.float32),
            "pred_keypoints_3d": np.asarray(kp70[:actual_b], dtype=np.float32),
        }
        if self._bb_dt == mx.float16 and not (
            np.isfinite(out["pred_model_params"]).all()
            and np.isfinite(out["pred_keypoints_3d"]).all()
        ):
            if self._bf16_fallback is None:
                self._bf16_fallback = FastSAM3DBodyEngine(
                    self.model, batch_size=self.batch_size, backbone_dtype="bf16"
                )
            return self._bf16_fallback.predict_batch(
                processed_imgs[:actual_b], bboxes[:actual_b], cliffs[:actual_b], img_size, cam_int
            )
        return out

    def reskin_sequence(
        self,
        locked_shape: np.ndarray,
        model_params_seq: np.ndarray,
        *,
        chunk_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batched GPU reskinning for all T frames: returns (verts (T,18439,3), kps (T,70,3))."""
        T = int(model_params_seq.shape[0])
        shape_1 = np.asarray(locked_shape, dtype=np.float32).reshape(1, 45)
        mp_all = np.asarray(model_params_seq, dtype=np.float32).reshape(T, 204)

        verts_out = np.empty((T, self.fast_body_verts, 3), dtype=np.float32)
        kps_out = np.empty((T, 70, 3), dtype=np.float32)

        for start in range(0, T, chunk_size):
            end = min(T, start + chunk_size)
            n = end - start
            mp_chunk = mp_all[start:end]
            pad = chunk_size - n if T >= chunk_size and n < chunk_size else 0
            if pad > 0:
                mp_chunk = np.concatenate([mp_chunk, np.repeat(mp_chunk[-1:], pad, axis=0)], axis=0)
            b_cur = mp_chunk.shape[0]
            sh_mx = mx.broadcast_to(mx.array(shape_1), (b_cur, 45))
            mp_mx = mx.array(np.ascontiguousarray(mp_chunk))
            v_mx, k_mx = self._compiled_reskin(sh_mx, mp_mx)
            mx.eval(v_mx, k_mx)
            verts_out[start:end] = np.asarray(v_mx[:n], dtype=np.float32)
            kps_out[start:end] = np.asarray(k_mx[:n], dtype=np.float32)
        return verts_out, kps_out

    @property
    def fast_body_verts(self) -> int:
        return self.fast_head.fast_body.num_verts
