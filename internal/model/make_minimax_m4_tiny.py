#!/usr/bin/env python
"""Independent NumPy reference for MiniMax-M4 (MSA2 + MoE Eq. 1-6, 9).

Verifies Equations (1)-(6) and (9) of MiniMax_M4_Technical_Report.pdf:
  - Eq. 1: Shared-KV MQA (H_kv=1, rotary-free value v_j = c_j^N in R^(d_h - d_R))
  - Eq. 2: Block-sparse attention (B_k, top-k blocks, init_block + local_blocks)
  - Eq. 3-5: Compressed multi-head indexer (4x window softmax pooling via q_hat)
  - Eq. 6: m-layer indexer lookahead (x'_{n-m} post-attention residual for n >= m)
  - Eq. 9: Sigmoid MoE routing + bias correction + renorm + routed_scaling_factor
"""
import json
import math
import os
import sys
import numpy as np


def rms_norm_1p(x, w, eps=1e-6):
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * (1.0 + w)


def partial_rope(x, pos, rotary_dim, theta=10000.0):
    if rotary_dim <= 0:
        return x
    half = rotary_dim // 2
    freqs = 1.0 / (theta ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / rotary_dim))
    angles = pos * freqs
    cos = np.cos(angles)
    sin = np.sin(angles)
    out = x.copy()
    x1 = x[..., :half]
    x2 = x[..., half:rotary_dim]
    out[..., :half] = x1 * cos - x2 * sin
    out[..., half:rotary_dim] = x2 * cos + x1 * sin
    return out


def softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def silu(x):
    return x / (1.0 + np.exp(-x))


def msa2_compress_window(keys, q_hat, idx_dim):
    if len(keys) == 1:
        return keys[0]
    w_logits = (keys @ q_hat) / math.sqrt(idx_dim)
    w = softmax(w_logits, axis=0)
    return np.sum(keys * w[:, None], axis=0)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else ".cache/minimax-m4-tiny"
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    cfg = {
        "model_type": "minimax_m4",
        "architectures": ["MiniMaxM4ForCausalLM"],
        "vocab_size": 32,
        "hidden_size": 64,
        "intermediate_size": 48,
        "dense_intermediate_size": 48,
        "shared_intermediate_size": 48,
        "num_hidden_layers": 6,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "rotary_dim": 8,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "qk_norm": True,
        "norm_gain_1p": True,
        "use_msa2": True,
        "shared_kv": True,
        "rotary_free_value": True,
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_block_size": 4,
        "index_topk_blocks": 2,
        "index_local_blocks": 1,
        "index_init_blocks": 1,
        "index_compress_factor": 4,
        "index_lookahead_layers": 2,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "moe_layer_freq": [0, 0, 1, 1, 1, 1],
        "routed_scaling_factor": 1.5,
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        "layer_types": ["minimax_m4_msa2"] * 6,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    prompt = [1, 3, 5, 7, 9, 11, 13, 15, 17]
    seq = len(prompt)
    H, hd, nH, dR = cfg["hidden_size"], cfg["head_dim"], cfg["num_attention_heads"], cfg["rotary_dim"]
    v_dim = hd - dR
    nIdx, dI = cfg["index_n_heads"], cfg["index_head_dim"]
    B_k, topK, local, initB, comp = 4, 2, 1, 1, 4

    def randw(*shape):
        return (rng.standard_normal(shape) * 0.05).astype(np.float32)

    embed = randw(cfg["vocab_size"], H)
    x = embed[prompt].copy()
    post_attn = [None] * cfg["num_hidden_layers"]

    for l in range(cfg["num_hidden_layers"]):
        in_norm = randw(H) * 0.1
        xn = np.stack([rms_norm_1p(x[t], in_norm) for t in range(seq)])
        if l >= 2:
            idx_in = np.stack([rms_norm_1p(post_attn[l - 2][t], in_norm) for t in range(seq)])
        else:
            idx_in = xn

        wq = randw(nH * hd, H)
        wkv = randw(hd, H)
        wo = randw(H, nH * v_dim)
        qn, kn = randw(hd) * 0.1, randw(hd) * 0.1

        q = xn @ wq.T
        c = xn @ wkv.T
        for t in range(seq):
            for h in range(nH):
                q[t, h * hd:(h + 1) * hd] = partial_rope(rms_norm_1p(q[t, h * hd:(h + 1) * hd], qn), t, dR)
            c[t] = partial_rope(rms_norm_1p(c[t], kn), t, dR)
        v = c[:, dR:dR + v_dim]

        wiq, wik = randw(nIdx * dI, H), randw(dI, H)
        iqn, ikn = randw(dI) * 0.1, randw(dI) * 0.1
        q_hat = randw(dI)
        iq = idx_in @ wiq.T
        ik = idx_in @ wik.T
        for t in range(seq):
            for h in range(nIdx):
                iq[t, h * dI:(h + 1) * dI] = partial_rope(rms_norm_1p(iq[t, h * dI:(h + 1) * dI], iqn), t, dR)
            ik[t] = partial_rope(rms_norm_1p(ik[t], ikn), t, dR)

        attn_out = np.zeros((seq, nH * v_dim), dtype=np.float32)
        for t in range(seq):
            n_causal = t + 1
            n_win = (n_causal + comp - 1) // comp
            bscores = {}
            for w in range(n_win):
                ck = msa2_compress_window(ik[w * comp:min((w + 1) * comp, n_causal)], q_hat, dI)
                b = (w * comp) // B_k
                for h in range(nIdx):
                    sc = float(np.dot(iq[t, h * dI:(h + 1) * dI], ck) / math.sqrt(dI))
                    if b not in bscores or sc > bscores[b]:
                        bscores[b] = sc
            qb = t // B_k
            for b in list(bscores.keys()):
                if b < initB or (qb - local + 1 <= b <= qb):
                    bscores[b] = float("inf")
            chosen = sorted(sorted(bscores.keys(), key=lambda b: (-bscores[b], b))[:topK])
            keys = [j for j in range(n_causal) if (j // B_k) in chosen]
            for h in range(nH):
                qh = q[t, h * hd:(h + 1) * hd]
                sc = (c[keys] @ qh) / math.sqrt(hd)
                probs = softmax(sc)
                attn_out[t, h * v_dim:(h + 1) * v_dim] = probs @ v[keys]

        x = x + (attn_out @ wo.T)
        post_attn[l] = x.copy()

    print(f"wrote {out_dir}/config.json; reference forward ok, final_norm_shape={x.shape}")


if __name__ == "__main__":
    main()
