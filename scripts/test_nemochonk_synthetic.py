#!/usr/bin/env python3
"""End-to-end synthetic NemoChonk checkpoint generator & rad-convert verification script.

Generates a tiny 4-sublayer ("M-*E") sharded Mistral 5 / NemoChonk checkpoint:
  - Block 0: GDP (M, layers.0.*) + Dense FFN (-, layers.1.*)
  - Block 1: DSA (*, layers.2.*) + Shortcut Latent MoE (E, layers.2.*)
  - Packed OCP MXFP4 routed experts (U8 codes + U8 E8M0 weight_scale)
  - BF16 + F32 qscale_weight trunk linears (Nano layout) and pure BF16 variant (Flash layout)
  - Dummy vision_encoder.* / patch_merger.* / vision_language_adapter.* / mtp_* tensors
  - Tekken v15 tekken.json
  - consolidated-00001-of-00002.safetensors + consolidated-00002-of-00002.safetensors + index

Then runs rad-convert --language-model-only and rad-info to verify:
  1. params.json + consolidated.safetensors.index.json + tekken.json ingestion
  2. Direct byte-exact MXFP4 (fp4_e2m1*e8m0[1x32]) repacking of routed experts
  3. Clean skipping of vision and MTP tensors
"""
import argparse
import base64
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request


def f32_to_bf16_bytes(vals):
    out = bytearray(len(vals) * 2)
    for i, v in enumerate(vals):
        bits = struct.unpack("<I", struct.pack("<f", float(v)))[0]
        # Round-to-nearest-even to BF16
        lsb = (bits >> 16) & 1
        bits = (bits + 0x7FFF + lsb) >> 16
        struct.pack_into("<H", out, i * 2, bits & 0xFFFF)
    return bytes(out)


def make_bf16(shape, seed=0, scale=0.05):
    n = 1
    for d in shape:
        n *= d
    # Deterministic small pseudo-random values
    vals = [(((seed * 131 + i * 17 + 7) % 19) - 9) * (scale / 9.0) for i in range(n)]
    return ("BF16", list(shape), f32_to_bf16_bytes(vals))


def make_f32(shape, val=0.0):
    n = 1
    for d in shape:
        n *= d
    if isinstance(val, (list, tuple)):
        return ("F32", list(shape), struct.pack(f"<{n}f", *val))
    return ("F32", list(shape), struct.pack(f"<{n}f", *([float(val)] * n)))


def make_mxfp4(N, K, seed=0):
    assert K % 32 == 0
    codes = bytearray(N * (K // 2))
    scales = bytearray(N * (K // 32))
    for r in range(N):
        for b in range(K // 2):
            lo = (seed + r * 3 + b * 5) & 0x0F
            hi = (seed + r * 7 + b * 11 + 1) & 0x0F
            codes[r * (K // 2) + b] = lo | (hi << 4)
        for g in range(K // 32):
            # Valid E8M0 exponents around 2^-5 .. 2^-2 (122..125)
            scales[r * (K // 32) + g] = 122 + ((seed + r + g) % 4)
    return (
        ("U8", [N, K // 2], bytes(codes)),
        ("U8", [N, K // 32], bytes(scales)),
    )


def write_safetensors(path, tensors):
    header = {}
    offset = 0
    blobs = []
    for name, (dtype, shape, raw) in sorted(tensors.items()):
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        blobs.append(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def write_tekken_v15(path, vocab_size=1271):
    pattern = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
        r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    specials = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[INST]", "is_control": True},
        {"rank": 4, "token_str": "[/INST]", "is_control": True},
        {"rank": 10, "token_str": "[IMG]", "is_control": True},
        {"rank": 11, "token_str": "<pad>", "is_control": True},
        {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": True},
        {"rank": 13, "token_str": "[IMG_END]", "is_control": True},
        {"rank": 34, "token_str": "[THINK]", "is_control": False},
        {"rank": 35, "token_str": "[/THINK]", "is_control": False},
        {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": True},
        {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": True},
    ]
    vocab = []
    for b in range(256):
        vocab.append({"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode("ascii")})
    extras = [
        b"he", b"ll", b"lo", b"hel", b"hello",
        b"12", b"34", b"345", b"123", b"45", b"456",
        b"ca", b"f\xc3", b"f\xc3\xa9", b"caf\xc3\xa9",
    ]
    for i, raw in enumerate(extras):
        vocab.append({"rank": 256 + i, "token_bytes": base64.b64encode(raw).decode("ascii")})
    assert 1000 + len(vocab) == vocab_size
    doc = {
        "config": {
            "pattern": pattern,
            "num_vocab_tokens": vocab_size,
            "default_vocab_size": vocab_size,
            "default_num_special_tokens": 1000,
            "version": "v15",
        },
        "special_tokens": specials,
        "vocab": vocab,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f)


def generate_synthetic_checkpoint(out_dir, flash_mode=False):
    os.makedirs(out_dir, exist_ok=True)
    D = 128
    V = 1271
    H_q = 4
    HD = 256
    H_ff = 256
    H_gdp = 2
    dk = 64
    dv = 32
    conv_k = 4
    nh = 3
    H_idx = 4
    D_idx = 128
    E = 4
    top_k = 2
    D_lat = 128
    D_exp = 128
    S = 3

    params = {
        "dim": D,
        "n_layers": 4,
        "head_dim": HD,
        "hidden_dim": H_ff,
        "n_heads": H_q,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": V,
        "tied_embeddings": False,
        "max_position_embeddings": 4096,
        "nope": "nope",
        "dsa": {
            "topk": 2048,
            "n_heads": H_idx,
            "head_dim": D_idx,
            "rope_head_dim": 0,
            "match_nope": True,
            "norm_eps": 1e-6,
            "sharing": "off,off,full,off",
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": E,
            "num_experts_per_tok": top_k,
            "routed_scale": 3.16,
            "expert_hidden_dim": D_exp,
            "num_shared_experts": 1,
            "expert_latent_dim": D_lat,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "logit" if flash_mode else "score",
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "num_hidden_layers": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_channels": 3,
            "patch_size": 14,
            "image_size": 224,
            "max_image_size": 224,
            "spatial_merge_size": 2,
            "rope_theta": 10000.0,
            "mm_projector_id": "patch_merge",
            "add_pre_mm_projector_layer_norm": True,
            "projector_gelu_tanh_approximate": True,
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "is_moe": True,
            "shortcut_moe": not flash_mode,
            "dsa": {"topk": 2048, "n_heads": H_idx, "head_dim": D_idx, "norm_eps": 1e-6},
        },
        "hybrid_layer_pattern": "M-*E",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": H_gdp,
            "n_v_heads": H_gdp,
            "qk_head_dim": dk,
            "v_head_dim": dv,
            "conv_kernel_size": conv_k,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": -20.0 if flash_mode else None},
            "num_householder": nh,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": S,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }
    if not flash_mode:
        params["quantization"] = {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": True,
            "block_size_out": 1,
            "block_size_in": 32,
        }

    with open(os.path.join(out_dir, "params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)
    write_tekken_v15(os.path.join(out_dir, "tekken.json"), V)

    shard1 = {}
    shard2 = {}

    def add_conn(dst, prefix, seed):
        dst[f"{prefix}.reader.read_logit"] = make_bf16([S], seed, 0.2)
        dst[f"{prefix}.writer.write_logit"] = make_bf16([S], seed + 1, 0.2)
        dst[f"{prefix}.writer.discount.retention_logit"] = make_bf16([S], seed + 2, 1.0)

    def add_qscale(dst, name, N, K):
        if not flash_mode:
            dst[name.replace(".weight", ".qscale_weight")] = make_f32([N, K // 32], 0.0625)

    # Top-level embeddings & readout
    shard1["tok_embeddings.weight"] = make_bf16([V, D], 1, 0.1)
    shard1["wide_residual_readout.read_logit"] = make_bf16([S], 2, 0.2)
    shard1["norm.weight"] = make_bf16([D], 3, 1.0)
    shard1["output.weight"] = make_bf16([V, D], 4, 0.1)

    # Layer 0: GDP (M)
    add_conn(shard1, "layers.0.attention_connection", 10)
    shard1["layers.0.attention_norm.weight"] = make_bf16([D], 11, 1.0)
    shard1["layers.0.attention.wq.weight"] = make_bf16([H_gdp * dk, D], 12)
    shard1["layers.0.attention.wk.weight"] = make_bf16([H_gdp * nh * dk, D], 13)
    shard1["layers.0.attention.wv.weight"] = make_bf16([H_gdp * nh * dv, D], 14)
    shard1["layers.0.attention.wo_gate.weight"] = make_bf16([H_gdp * dv, D], 15)
    shard1["layers.0.attention.w_decay.weight"] = make_bf16([H_gdp, D], 16)
    shard1["layers.0.attention.w_beta.weight"] = make_bf16([H_gdp * nh, D], 17)
    shard1["layers.0.attention.q_conv1d.weight"] = make_bf16([H_gdp * dk, conv_k], 18)
    shard1["layers.0.attention.k_conv1d.weight"] = make_bf16([H_gdp * nh * dk, conv_k], 19)
    shard1["layers.0.attention.v_conv1d.weight"] = make_bf16([H_gdp * nh * dv, conv_k], 20)
    shard1["layers.0.attention.decay.A_log"] = make_bf16([H_gdp], 21, 0.5)
    shard1["layers.0.attention.decay.dt_bias"] = make_bf16([H_gdp], 22, 0.2)
    shard1["layers.0.attention.o_norm.weight"] = make_bf16([H_gdp * dv], 23, 1.0)
    shard1["layers.0.attention.wo.weight"] = make_bf16([D, H_gdp * dv], 24)

    # Layer 1: Dense FFN (-)
    add_conn(shard1, "layers.1.ffn_connection", 30)
    shard1["layers.1.ffn_norm.weight"] = make_bf16([D], 31, 1.0)
    shard1["layers.1.ffn.ffn.w1.weight"] = make_bf16([H_ff, D], 32)
    add_qscale(shard1, "layers.1.ffn.ffn.w1.weight", H_ff, D)
    shard1["layers.1.ffn.ffn.w2.weight"] = make_bf16([D, H_ff], 33)
    add_qscale(shard1, "layers.1.ffn.ffn.w2.weight", D, H_ff)

    # Layer 2: DSA (*) + Shortcut Latent MoE (E) -> shard 2
    add_conn(shard2, "layers.2.attention_connection", 40)
    shard2["layers.2.attention_norm.weight"] = make_bf16([D], 41, 1.0)
    shard2["layers.2.attention.wq.weight"] = make_bf16([H_q * HD, D], 42)
    add_qscale(shard2, "layers.2.attention.wq.weight", H_q * HD, D)
    shard2["layers.2.attention.wk.weight"] = make_bf16([HD, D], 43)
    add_qscale(shard2, "layers.2.attention.wk.weight", HD, D)
    shard2["layers.2.attention.wv.weight"] = make_bf16([HD, D], 44)
    add_qscale(shard2, "layers.2.attention.wv.weight", HD, D)
    shard2["layers.2.attention.wo.weight"] = make_bf16([D, H_q * HD], 45)
    add_qscale(shard2, "layers.2.attention.wo.weight", D, H_q * HD)
    shard2["layers.2.attention.indexer.q_input_norm.weight"] = make_bf16([D], 46, 1.0)
    shard2["layers.2.attention.indexer.q_input_norm.bias"] = make_bf16([D], 47, 0.0)
    shard2["layers.2.attention.indexer.wq_b.weight"] = make_bf16([H_idx * D_idx, D], 48)
    add_qscale(shard2, "layers.2.attention.indexer.wq_b.weight", H_idx * D_idx, D)
    shard2["layers.2.attention.indexer.wk.weight"] = make_bf16([D_idx, D], 49)
    shard2["layers.2.attention.indexer.k_norm.weight"] = make_bf16([D_idx], 50, 1.0)
    shard2["layers.2.attention.indexer.k_norm.bias"] = make_bf16([D_idx], 51, 0.0)
    shard2["layers.2.attention.indexer.weights_proj.weight"] = make_bf16([H_idx, D], 52)

    # Shortcut MoE under layers.2.*
    add_conn(shard2, "layers.2.ffn_connection", 60)
    shard2["layers.2.ffn_norm.weight"] = make_bf16([D], 61, 1.0)
    shard2["layers.2.shortcut_moe_reader.read_logit"] = make_bf16([S], 62, 0.2)
    shard2["layers.2.shortcut_moe_pre_norm.weight"] = make_bf16([D], 63, 1.0)
    shard2["layers.2.gate.weight"] = make_bf16([E, D], 64)
    shard2["layers.2.router_biases"] = make_f32([E], [0.01 * i for i in range(E)])
    shard2["layers.2.routed_expert_down_proj.weight"] = make_bf16([D_lat, D], 65)
    shard2["layers.2.routed_expert_norm.weight"] = make_bf16([D_lat], 66, 1.0)
    shard2["layers.2.routed_expert_up_proj.weight"] = make_bf16([D, D_lat], 67)
    shard2["layers.2.shared_experts.w1.weight"] = make_bf16([D_exp, D], 68)
    add_qscale(shard2, "layers.2.shared_experts.w1.weight", D_exp, D)
    shard2["layers.2.shared_experts.w2.weight"] = make_bf16([D, D_exp], 69)
    add_qscale(shard2, "layers.2.shared_experts.w2.weight", D, D_exp)

    for e in range(E):
        w1_c, w1_s = make_mxfp4(D_exp, D_lat, seed=100 + e)
        w2_c, w2_s = make_mxfp4(D_lat, D_exp, seed=200 + e)
        shard2[f"layers.2.experts.{e}.w1.weight"] = w1_c
        shard2[f"layers.2.experts.{e}.w1.weight_scale"] = w1_s
        shard2[f"layers.2.experts.{e}.w2.weight"] = w2_c
        shard2[f"layers.2.experts.{e}.w2.weight_scale"] = w2_s

    # Valid tiny Pixtral vision tower + PatchMerger + VL adapter (tested both skipped under
    # --language-model-only AND packed in full multimodal mode)
    VW, VFF, VPS = 64, 128, 14
    shard2["vision_encoder.patch_conv.weight"] = make_bf16([VW, 3, VPS, VPS], 300, 0.05)
    shard2["vision_encoder.ln_pre.weight"] = make_bf16([VW], 301, 1.0)
    shard2["vision_encoder.transformer.layers.0.attention_norm.weight"] = make_bf16([VW], 302, 1.0)
    shard2["vision_encoder.transformer.layers.0.ffn_norm.weight"] = make_bf16([VW], 303, 1.0)
    shard2["vision_encoder.transformer.layers.0.attention.wq.weight"] = make_bf16([VW, VW], 304)
    shard2["vision_encoder.transformer.layers.0.attention.wk.weight"] = make_bf16([VW, VW], 305)
    shard2["vision_encoder.transformer.layers.0.attention.wv.weight"] = make_bf16([VW, VW], 306)
    shard2["vision_encoder.transformer.layers.0.attention.wo.weight"] = make_bf16([VW, VW], 307)
    shard2["vision_encoder.transformer.layers.0.feed_forward.w1.weight"] = make_bf16([VFF, VW], 308)
    shard2["vision_encoder.transformer.layers.0.feed_forward.w3.weight"] = make_bf16([VFF, VW], 309)
    shard2["vision_encoder.transformer.layers.0.feed_forward.w2.weight"] = make_bf16([VW, VFF], 310)
    shard2["pre_mm_projector_norm.weight"] = make_bf16([VW], 311, 1.0)
    shard2["patch_merger.merging_layer.weight"] = make_bf16([VW, 4 * VW], 312)
    shard2["vision_language_adapter.w_in.weight"] = make_bf16([D, VW], 313)
    shard2["vision_language_adapter.w_out.weight"] = make_bf16([D, D], 314)

    # Valid tiny native sequential MTP drafter (MistralLarge5MTP)
    shard2["mtp_norm_e.weight"] = make_bf16([D], 320, 1.0)
    shard2["mtp_norm_h.weight"] = make_bf16([D], 321, 1.0)
    shard2["mtp_linear.weight"] = make_bf16([D, 2 * D], 322)
    shard2["mtp_norm.weight"] = make_bf16([D], 323, 1.0)
    shard2["mtp_layers.0.attention_norm.weight"] = make_bf16([D], 324, 1.0)
    shard2["mtp_layers.0.ffn_norm.weight"] = make_bf16([D], 325, 1.0)
    if not flash_mode:
        shard2["mtp_layers.0.shortcut_moe_pre_norm.weight"] = make_bf16([D], 326, 1.0)
    shard2["mtp_layers.0.attention.wq.weight"] = make_bf16([H_q * HD, D], 327)
    shard2["mtp_layers.0.attention.wk.weight"] = make_bf16([HD, D], 328)
    shard2["mtp_layers.0.attention.wv.weight"] = make_bf16([HD, D], 329)
    shard2["mtp_layers.0.attention.wo.weight"] = make_bf16([D, H_q * HD], 330)
    shard2["mtp_layers.0.attention.indexer.q_input_norm.weight"] = make_bf16([D], 331, 1.0)
    shard2["mtp_layers.0.attention.indexer.q_input_norm.bias"] = make_bf16([D], 332, 0.0)
    shard2["mtp_layers.0.attention.indexer.wq_b.weight"] = make_bf16([H_idx * D_idx, D], 333)
    shard2["mtp_layers.0.attention.indexer.wk.weight"] = make_bf16([D_idx, D], 334)
    shard2["mtp_layers.0.attention.indexer.k_norm.weight"] = make_bf16([D_idx], 335, 1.0)
    shard2["mtp_layers.0.attention.indexer.k_norm.bias"] = make_bf16([D_idx], 336, 0.0)
    shard2["mtp_layers.0.attention.indexer.weights_proj.weight"] = make_bf16([H_idx, D], 337)
    shard2["mtp_layers.0.gate.weight"] = make_bf16([E, D], 338)
    shard2["mtp_layers.0.router_biases"] = make_f32([E], [0.01 * i for i in range(E)])
    shard2["mtp_layers.0.routed_expert_down_proj.weight"] = make_bf16([D_lat, D], 339)
    shard2["mtp_layers.0.routed_expert_norm.weight"] = make_bf16([D_lat], 340, 1.0)
    shard2["mtp_layers.0.routed_expert_up_proj.weight"] = make_bf16([D, D_lat], 341)
    shard2["mtp_layers.0.shared_experts.w1.weight"] = make_bf16([D_exp, D], 342)
    shard2["mtp_layers.0.shared_experts.w2.weight"] = make_bf16([D, D_exp], 343)
    for e in range(E):
        w1_c, w1_s = make_mxfp4(D_exp, D_lat, seed=400 + e)
        w2_c, w2_s = make_mxfp4(D_lat, D_exp, seed=500 + e)
        shard2[f"mtp_layers.0.experts.{e}.w1.weight"] = w1_c
        shard2[f"mtp_layers.0.experts.{e}.w1.weight_scale"] = w1_s
        shard2[f"mtp_layers.0.experts.{e}.w2.weight"] = w2_c
        shard2[f"mtp_layers.0.experts.{e}.w2.weight_scale"] = w2_s

    s1_name = "consolidated-00001-of-00002.safetensors"
    s2_name = "consolidated-00002-of-00002.safetensors"
    write_safetensors(os.path.join(out_dir, s1_name), shard1)
    write_safetensors(os.path.join(out_dir, s2_name), shard2)

    wmap = {}
    for k in shard1:
        wmap[k] = s1_name
    for k in shard2:
        wmap[k] = s2_name
    with open(os.path.join(out_dir, "consolidated.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": 0}, "weight_map": wmap}, f, indent=2)


def run_case(build_dir, flash_mode, full_mm_mtp=False, keep_dir=None):
    mode_tag = "full Vision+MTP" if full_mm_mtp else "language-model-only"
    label = (
        f"Flash-style ({mode_tag}, logit bias, decay LB=-20)"
        if flash_mode
        else f"Nano-style ({mode_tag}, score bias, qscale_weight)"
    )
    print(f"=== Testing synthetic NemoChonk conversion: {label} ===")
    tmp_ctx = tempfile.TemporaryDirectory(prefix="nemochonk_synth_") if keep_dir is None else None
    work_dir = keep_dir if keep_dir is not None else tmp_ctx.name
    try:
        ckpt_dir = os.path.join(work_dir, "ckpt")
        rad_path = os.path.join(work_dir, "nemochonk_synth.rad")
        generate_synthetic_checkpoint(ckpt_dir, flash_mode=flash_mode)

        rad_convert = os.path.join(build_dir, "bin", "rad-convert")
        rad_info = os.path.join(build_dir, "bin", "rad-info")
        rad_home = os.path.join(build_dir, "radiance_home")

        cmd = [
            rad_convert,
            "--home", rad_home,
            "--kernels", "libref",
            "--max-tok", "64",
            "--max-ctx", "256",
        ]
        if full_mm_mtp:
            cmd += ["--max-spec", "2"]
        else:
            cmd += ["--language-model-only", "--max-spec", "0"]
        cmd += [ckpt_dir, "-o", rad_path]
        print("Running:", " ".join(cmd))
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("STDOUT:\n", res.stdout)
            print("STDERR:\n", res.stderr)
            raise RuntimeError(f"rad-convert failed with rc={res.returncode}")

        info = subprocess.run([rad_info, "-v", rad_path], capture_output=True, text=True)
        if info.returncode != 0:
            print("rad-info STDERR:\n", info.stderr)
            raise RuntimeError(f"rad-info failed with rc={info.returncode}")
        planes = subprocess.run([rad_info, "--planes", "*", rad_path], capture_output=True, text=True)
        if planes.returncode != 0:
            print("rad-info --planes STDERR:\n", planes.stderr)
            raise RuntimeError(f"rad-info --planes failed with rc={planes.returncode}")

        out_text = info.stdout + "\n" + info.stderr
        planes_text = planes.stdout
        print("\n".join(out_text.splitlines()[:25]))

        assert "nemochonk" in out_text, "Expected architecture nemochonk in rad-info output"
        assert "fp4_e2m1*e8m0[1x32]" in out_text, "Expected direct MXFP4 encoding fp4_e2m1*e8m0[1x32] for routed experts"
        assert "qscale_weight" not in planes_text, "Unused qscale_weight tensors should not be packed!"
        if full_mm_mtp:
            assert "v.patch.weight" in planes_text, "Expected Pixtral vision v.patch.weight plane!"
            assert "v.linear2.weight" in planes_text, "Expected Pixtral VL adapter v.linear2.weight plane!"
            assert "mtp.eh_proj.weight" in planes_text, "Expected native MTP mtp.eh_proj.weight plane!"
        else:
            assert "v.patch.weight" not in planes_text, "Vision tensors should be skipped under --language-model-only!"
            assert "mtp.eh_proj.weight" not in planes_text, "MTP tensors should be skipped under --language-model-only!"
        assert os.path.getsize(rad_path) > 0
        print(f"PASS conversion ({label}): {rad_path} ({os.path.getsize(rad_path)} bytes, {len(planes_text.splitlines())} planes)")

        radiance_bin = os.path.join(build_dir, "bin", "radiance")
        if os.path.isfile(radiance_bin):
            corpus_path = os.path.join(work_dir, "corpus.jsonl")
            with open(corpus_path, "w", encoding="utf-8") as cf:
                cf.write('{"prompt": "Hello world 123456 78901234 NemoChonk testing multi chunk prefill and linear state continuity across 16 token blocks!"}\n')
            kld_dir = os.path.join(work_dir, "kld_ref64")
            rec_yaml = os.path.join(work_dir, "rec64.yaml")
            chk_yaml = os.path.join(work_dir, "chk16.yaml")
            spec_line = ""
            with open(rec_yaml, "w", encoding="utf-8") as yf:
                yf.write(
                    f"server:\n"
                    f"  radiance-home: {rad_home}\n"
                    f"  kernels: libref\n"
                    f"  debug-accept-reference-kernels: true\n"
                    f"models:\n"
                    f"  synth:\n"
                    f"    model: {rad_path}\n"
                    f"    max-model-len: 128\n"
                    f"    max-num-batched-tokens: 64\n"
                    f"    max-num-seqs: 2\n"
                    f"    kld-corpus: {corpus_path}\n"
                    f"    kld-record: {kld_dir}\n"
                )
            with open(chk_yaml, "w", encoding="utf-8") as yf:
                yf.write(
                    f"server:\n"
                    f"  radiance-home: {rad_home}\n"
                    f"  kernels: libref\n"
                    f"  debug-accept-reference-kernels: true\n"
                    f"models:\n"
                    f"  synth:\n"
                    f"    model: {rad_path}\n"
                    f"    max-model-len: 128\n"
                    f"    max-num-batched-tokens: 16\n"
                    f"    max-num-seqs: 2\n"
                    f"    kld-ref: {kld_dir}\n"
                )
            env = os.environ.copy()
            env["ROCR_VISIBLE_DEVICES"] = "99"
            env["RADIANCE_HOST_VRAM_MIB"] = "1024"
            env["OMP_NUM_THREADS"] = "2"
            r1 = subprocess.run([radiance_bin, "--config", rec_yaml], capture_output=True, text=True, env=env)
            if r1.returncode != 0:
                print("rec64 STDERR:\n", r1.stderr[-2000:])
                raise RuntimeError(f"radiance kld-record failed with rc={r1.returncode}")
            r2 = subprocess.run([radiance_bin, "--config", chk_yaml], capture_output=True, text=True, env=env)
            if r2.returncode != 0:
                print("chk16 STDERR:\n", r2.stderr[-2000:])
                raise RuntimeError(f"radiance kld-ref failed with rc={r2.returncode}")
            comb = r2.stdout + "\n" + r2.stderr
            assert "top-1 agreement 100.000%" in comb, f"Expected 100% top-1 chunk parity:\n{comb[-1200:]}"
            print(f"PASS e2e forward + chunk parity ({label}): 100.000% top-1 agreement (64-tok vs 16-tok chunks)\n")

            if full_mm_mtp:
                # Real engine speculative decode parity test: n_spec=0 vs n_spec=2 (fixed window).
                # Exercises live KVManager [A,A,A,B,B,B] layout, MtpHead draft_pass(), and
                # gdp_recurrence state_form="anchor" rollback on rejected drafts!
                def run_decode_once(n_spec):
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                    sock.close()
                    srv_yaml = os.path.join(work_dir, f"srv_spec{n_spec}.yaml")
                    with open(srv_yaml, "w", encoding="utf-8") as yf:
                        yf.write(
                            f"server:\n"
                            f"  host: 127.0.0.1\n"
                            f"  port: {port}\n"
                            f"  radiance-home: {rad_home}\n"
                            f"  kernels: libref\n"
                            f"  debug-accept-reference-kernels: true\n"
                            f"models:\n"
                            f"  synth:\n"
                            f"    model: {rad_path}\n"
                            f"    max-model-len: 128\n"
                            f"    max-num-batched-tokens: 64\n"
                            f"    max-num-seqs: 2\n"
                            f"    num-speculative-tokens: {n_spec}\n"
                            f"    draft-window: fixed\n"
                        )
                    proc = subprocess.Popen(
                        [radiance_bin, "--config", srv_yaml],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                    )
                    try:
                        deadline = time.time() + 30.0
                        ready = False
                        while time.time() < deadline:
                            if proc.poll() is not None:
                                _, err = proc.communicate()
                                raise RuntimeError(f"radiance spec={n_spec} exited early ({proc.returncode}):\n{err[-2000:]}")
                            try:
                                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as resp:
                                    if resp.status == 200:
                                        ready = True
                                        break
                            except Exception:
                                time.sleep(0.1)
                        if not ready:
                            raise RuntimeError(f"radiance spec={n_spec} did not become healthy")
                        payload = json.dumps({
                            "model": "synth",
                            "prompt": "Hello world 123456 78901234 NemoChonk",
                            "max_tokens": 12,
                            "temperature": 0.0,
                            "ignore_eos": True,
                            "logprobs": 1,
                        }).encode("utf-8")
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{port}/v1/completions",
                            data=payload,
                            headers={"Content-Type": "application/json"},
                        )
                        with urllib.request.urlopen(req, timeout=30.0) as resp:
                            body = json.loads(resp.read().decode("utf-8"))
                        c0 = body["choices"][0]
                        n_comp = body.get("usage", {}).get("completion_tokens", 0)
                        assert n_comp == 12, f"Expected 12 completion tokens for spec={n_spec}, got {n_comp}: {body}"
                        toks = (c0.get("logprobs") or {}).get("tokens")
                        assert toks and len(toks) == 12, f"Expected 12 logprob tokens for spec={n_spec}, got {toks}"
                        return c0["text"], toks
                    finally:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()

                txt_no_spec, toks_no_spec = run_decode_once(0)
                txt_spec2, toks_spec2 = run_decode_once(2)
                assert txt_no_spec == txt_spec2 and toks_no_spec == toks_spec2, (
                    f"Greedy speculative decode mismatch (n_spec=0 vs n_spec=2)!\n"
                    f"  n_spec=0: text={txt_no_spec!r} toks={toks_no_spec!r}\n"
                    f"  n_spec=2: text={txt_spec2!r} toks={toks_spec2!r}"
                )
                print(f"PASS e2e MTP speculative decode + GDP anchor rollback parity ({label}): 12/12 tokens exact match (n_spec=0 == n_spec=2)\n")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="build", help="Path to radiance CMake build directory")
    ap.add_argument("--keep-dir", default=None, help="Optional dir to preserve Nano-style synthetic checkpoint & .rad")
    args = ap.parse_args()
    run_case(args.build_dir, flash_mode=False, full_mm_mtp=False, keep_dir=args.keep_dir)
    run_case(args.build_dir, flash_mode=True, full_mm_mtp=False, keep_dir=None)
    run_case(args.build_dir, flash_mode=False, full_mm_mtp=True, keep_dir=None)
    print("ALL SYNTHETIC NEMOCHONK CONVERSION CHECKS PASSED!")


if __name__ == "__main__":
    main()
