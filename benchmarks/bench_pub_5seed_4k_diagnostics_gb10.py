#!/usr/bin/env python3
"""Publication-Grade 5-Seed 4K Active-Distractor + 2x2 Normalization Factorial + Full 5-Stat Residual Diagnostics (GB10).

Strictly follows publication methodology:
  - Parity-balanced 50/50, 0.000% overlap (`axyndra_c_flash.mqar_partition`)
  - Strictly fixed step budgets — ZERO early stopping on any unseen/test data!
  - Untouched **128 independent test sequences** per split (`train`/seen, `unseen`, `all`) at BOTH `4K` and zero-shot `8K`,
    with sequence-level 95% bootstrap confidence intervals!
  - Full Reviewer Section 3 diagnostic breakdown (matching vs. non-matching heads):
      1. `mean_p_sink`
      2. `pct_p_sink_gt_90`  (% of observations with p_sink > 0.90)
      3. `pct_p_sink_gt_99`  (% of observations with p_sink > 0.99)
      4. `pre_proj_out_norm` (`||O_h||_2`)
      5. `post_proj_out_norm` (`||W_o[:, h*hd:(h+1)*hd] @ O_h||_2` — exact contribution entering the residual stream!)
      6. `best_head_s_star`, `best_head_margin`, `best_head_p_star`, and `||K_stored|| / ||K_distractor||`.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from axyndra_c_flash import block_xor_cayley_attention, build_head_layer_covering_shifts
from benchmarks.bench_mqar_difficulty_matrix import MuonHybrid, sample_1hop_distractor


class Pub4KBlock(nn.Module):
    def __init__(self, d, hq, kind, layer_idx, num_layers, q_norm, k_norm, temp_init, sink_init):
        super().__init__()
        self.hq, self.hd = hq, d // hq
        self.kind, self.layer_idx, self.num_layers = kind, layer_idx, num_layers
        self.k_sh = 4
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qn = nn.RMSNorm(self.hd) if q_norm else None
        self.kn = nn.RMSNorm(self.hd) if k_norm else None
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.op = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.temp = nn.Parameter(torch.full((hq,), float(temp_init), dtype=torch.float32)) if temp_init is not None else None
        self.sink = nn.Parameter(torch.full((hq,), float(sink_init), dtype=torch.float32)) if (sink_init is not None and kind != "dense") else None

    def _qkv_rot(self, x, cos, sin):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.hq, self.hd).unbind(2)
        if self.qn is not None:
            q = self.qn(q)
        if self.kn is not None:
            k = self.kn(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cq, sq = cos.to(q.dtype), sin.to(q.dtype)
        q = q * cq + torch.cat([-q[..., self.hd // 2 :], q[..., : self.hd // 2]], -1) * sq
        k = k * cq + torch.cat([-k[..., self.hd // 2 :], k[..., : self.hd // 2]], -1) * sq
        if self.temp is not None:
            q = q * self.temp.view(1, self.hq, 1, 1).to(q.dtype)
        return q, k, v

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self._qkv_rot(x, cos, sin)
        if self.kind == "dense":
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = block_xor_cayley_attention(
                q, k, v, block_size=32, local_blocks=2, max_xor_blocks=self.k_sh,
                layer_idx=self.layer_idx, num_layers=self.num_layers, per_head=True,
                sink_logit=self.sink, adaptive_sink=(self.sink is not None),
            )
        x = x + self.op(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class Pub4KNet(nn.Module):
    def __init__(self, nk, nv, nd, kind, q_norm, k_norm, temp_init, sink_init, d=512, layers=8, hq=8, max_n=8192):
        super().__init__()
        self.d, self.layers, self.hq = d, layers, hq
        self.kind = kind
        self.ke = nn.Embedding(nk + nd + 2, d)
        self.ve = nn.Embedding(nv + nd + 2, d)
        self.re = nn.Embedding(4, d)
        for e in (self.ke, self.ve, self.re):
            nn.init.normal_(e.weight, 0.0, 0.02)
        self.blks = nn.ModuleList([Pub4KBlock(d, hq, kind, l, layers, q_norm, k_norm, temp_init, sink_init) for l in range(layers)])
        self.ln = nn.RMSNorm(d)
        self.head = nn.Linear(d, nv + 1, bias=False)
        nn.init.normal_(self.head.weight, 0.0, 0.02)
        hd = d // hq
        inv = 1.0 / (1e6 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        ang = torch.cat([torch.outer(torch.arange(max_n, dtype=torch.float32), inv)] * 2, -1)
        self.register_buffer("cos", ang.cos()[None, None])
        self.register_buffer("sin", ang.sin()[None, None])

    def forward_queries(self, ki, vi, ri, y):
        h = self.ke(ki) + self.ve(vi) + self.re(ri)
        T = ki.size(1)
        c, s = self.cos[:, :, :T], self.sin[:, :, :T]
        for b in self.blks:
            h = b(h, c, s)
        mk = (y != -100)
        return self.head(self.ln(h[mk])), y[mk]


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return round(means[int(0.025 * n_boot)], 3), round(means[int(0.975 * n_boot)], 3)


@torch.no_grad()
def eval_128_seqs(m: Pub4KNet, batches) -> dict:
    m.eval()
    seq_accs = []
    for ki, vi, ri, y in batches:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, yt = m.forward_queries(ki, vi, ri, y)
        B = ki.size(0)
        n_q = yt.numel() // B
        preds = logits.argmax(-1).view(B, n_q)
        tgts = yt.view(B, n_q)
        for b in range(B):
            seq_accs.append(100.0 * float((preds[b] == tgts[b]).float().mean().item()))
    lo, hi = bootstrap_ci(seq_accs)
    return {"mean": round(sum(seq_accs) / len(seq_accs), 3), "ci95": [lo, hi], "n_seqs": len(seq_accs)}


@torch.no_grad()
def run_pub_diagnostics(m: Pub4KNet, batch, local_blocks: int = 2, block_size: int = 32) -> dict:
    """Full Reviewer Section 3 diagnostics: mean p_sink, %>0.90, %>0.99, pre-proj ||O_h||, post-proj ||W_o(O_h)||."""
    if m.kind == "dense":
        return {}
    m.eval()
    ki, vi, ri, y = batch
    B = min(4, ki.size(0))
    ki, vi, ri, y = ki[:B], vi[:B], ri[:B], y[:B]
    T = ki.size(1)
    nb = T // block_size
    k_sh = m.blks[0].k_sh
    sched = build_head_layer_covering_shifts(nb, k_sh, num_layers=m.layers, num_heads=m.hq, local_blocks=local_blocks)

    queries = []
    ki_cpu, ri_cpu = ki.cpu(), ri.cpu()
    for b in range(B):
        smap = {int(ki_cpu[b, pos]): pos for pos in range(T) if ri_cpu[b, pos] == 1}
        for pos in range(T):
            if ri_cpu[b, pos] == 2:
                kid = int(ki_cpu[b, pos])
                if kid in smap and smap[kid] < pos:
                    queries.append((b, pos, smap[kid]))
    queries = queries[:64]

    h = m.ke(ki) + m.ve(vi) + m.re(ri)
    c, s = m.cos[:, :, :T], m.sin[:, :, :T]
    hd = m.d // m.hq
    inv_sqrt_d = 1.0 / math.sqrt(hd)

    mt_ps, mt_pre, mt_post = [], [], []
    nm_ps, nm_pre, nm_post = [], [], []
    best_q = {i: {"margin": -1e9, "p_star": 0.0, "s_star": -1e9} for i in range(len(queries))}
    kn_st, kn_ds = [], []

    for l_idx, blk in enumerate(m.blks):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q, k, v = blk._qkv_rot(h, c, s)
        qf, kf, vf = q.float(), k.float(), v.float()
        wo = blk.op.weight.detach().float()  # [D, D], slice [:, h*hd:(h+1)*hd] maps head h -> residual stream!
        kn = kf.norm(dim=-1)
        kn_st.append(float(kn[(ri == 1).unsqueeze(1).expand_as(kn)].mean().item()))
        kn_ds.append(float(kn[(ri == 0).unsqueeze(1).expand_as(kn)].mean().item()))
        sink_v = blk.sink.detach().float() if blk.sink is not None else None

        for qi, (b, q_pos, t_pos) in enumerate(queries):
            bq = q_pos // block_size
            ls = max(0, bq - local_blocks + 1)
            lt0 = ls * block_size
            for h_idx in range(m.hq):
                xor_bks = sorted({bq ^ sh for sh in sched[l_idx][h_idx] if (bq ^ sh) < ls})
                vis = [torch.arange(lt0, q_pos + 1, device=ki.device)]
                for bk in xor_bks:
                    vis.append(torch.arange(bk * block_size, (bk + 1) * block_size, device=ki.device))
                vis_idx = torch.cat(vis)
                logits = (qf[b, h_idx, q_pos] @ kf[b, h_idx, vis_idx].T) * inv_sqrt_d
                n_vis = float(vis_idx.numel())
                if sink_v is not None:
                    tau = float(sink_v[h_idx].item()) + math.log(max(1.0, n_vis))
                    pa = F.softmax(torch.cat([logits, torch.tensor([tau], device=logits.device)]), dim=-1)
                    probs, p_sk = pa[:-1], float(pa[-1].item())
                else:
                    probs, p_sk = F.softmax(logits, dim=-1), 0.0
                out_h = probs @ vf[b, h_idx, vis_idx]
                pre_n = float(out_h.norm().item())
                wo_h = wo[:, h_idx * hd : (h_idx + 1) * hd]
                post_n = float((wo_h @ out_h).norm().item())
                hit = (vis_idx == t_pos)
                if bool(hit.any().item()):
                    ss = float(logits[hit][0].item())
                    mg = ss - float(torch.logsumexp(logits[~hit], dim=0).item())
                    ps = float(probs[hit][0].item())
                    mt_ps.append(p_sk); mt_pre.append(pre_n); mt_post.append(post_n)
                    if ps > best_q[qi]["p_star"]:
                        best_q[qi] = {"margin": mg, "p_star": ps, "s_star": ss}
                else:
                    nm_ps.append(p_sk); nm_pre.append(pre_n); nm_post.append(post_n)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = blk(h, c, s)

    def _s(ps_l, pre_l, post_l):
        n = max(1, len(ps_l))
        return {
            "mean_p_sink": round(sum(ps_l) / n, 4),
            "pct_p_sink_gt_90": round(100.0 * sum(1 for x in ps_l if x > 0.90) / n, 2),
            "pct_p_sink_gt_99": round(100.0 * sum(1 for x in ps_l if x > 0.99) / n, 2),
            "pre_proj_out_norm": round(sum(pre_l) / n, 4),
            "post_proj_out_norm": round(sum(post_l) / n, 4),
        }

    bqv = [v for v in best_q.values() if v["s_star"] > -1e8]
    return {
        "matching": _s(mt_ps, mt_pre, mt_post),
        "non_matching": _s(nm_ps, nm_pre, nm_post),
        "best_head_per_query": {
            "s_star": round(sum(v["s_star"] for v in bqv) / max(1, len(bqv)), 4),
            "margin": round(sum(v["margin"] for v in bqv) / max(1, len(bqv)), 4),
            "p_star": round(sum(v["p_star"] for v in bqv) / max(1, len(bqv)), 4),
        },
        "k_norm_ratio": round((sum(kn_st) / len(kn_st)) / max(1e-6, sum(kn_ds) / len(kn_ds)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="42,43,44,45,46")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    nk, nv, nd = 256, 256, 256

    # Strictly UNTOUCHED 128-sequence test sets (8 x B=16 for 4K, 16 x B=8 for 8K zero-shot) — ZERO early stopping!
    tg_t = torch.Generator().manual_seed(20268881)
    test_4k = {sp: [sample_1hop_distractor(16, 4096, 64, nk, nv, nd, tg_t, dev, sp) for _ in range(8)] for sp in ("train", "unseen", "all")}
    test_8k = {sp: [sample_1hop_distractor(8, 8192, 64, nk, nv, nd, tg_t, dev, sp) for _ in range(16)] for sp in ("train", "unseen", "all")}

    arms = [
        # (label, kind, q_norm, k_norm, temp_init, sink_init)
        ("dense_100",                 "dense", True,  True,  None, None),
        ("Unnorm_nosink",             "hlc",   False, False, None, None),
        ("Unnorm_adapt_d0.0",         "hlc",   False, False, None, 0.0),
        ("Qonly_adapt_d0.0",          "hlc",   True,  False, None, 0.0),
        ("QKboth_adapt_d0.0",         "hlc",   True,  True,  None, 0.0),
        ("QKboth_temp1.5_adapt_d0.0", "hlc",   True,  True,  1.5,  0.0),
    ]

    print(f"=== PUBLICATION 5-SEED 4K (128-SEQ UNTOUCHED TEST + POST-PROJ RESIDUAL DIAGNOSTICS) on {gpu} | seeds={seeds} ===", flush=True)
    res = {
        "gpu": gpu, "partition": "parity_balanced_50_50_zero_overlap", "early_stop_on_test": False,
        "test_seqs_per_split": 128, "seeds": seeds, "arms": {},
    }
    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)

    for label, kind, qn, kn, ti, sk in arms:
        u4_l, u8_l, seed_rows = [], [], []
        for seed in seeds:
            torch.manual_seed(seed)
            m = Pub4KNet(nk, nv, nd, kind, qn, kn, ti, sk).to(dev)
            opt = MuonHybrid(m, lr2=1.5e-2, lr1=2.0e-3)
            tg = torch.Generator().manual_seed(seed * 1000 + 37)
            t0 = time.perf_counter()
            # Fixed step budget: 400 st @ 1K (k=4), 850 st @ 4K (k=8) — ZERO peeking at test set!
            for N, P, B, n_st, ks in [(1024, 32, 32, 400, 4), (4096, 64, 16, 850, 8)]:
                for b in m.blks:
                    b.k_sh = ks
                for st in range(1, n_st + 1):
                    sc = min(1.0, st / 35.0) if st <= 35 else (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (st - 35) / max(1, n_st - 35))))
                    ki, vi, ri, y = sample_1hop_distractor(B, N, P, nk, nv, nd, tg, dev, "train")
                    m.train()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, yt = m.forward_queries(ki, vi, ri, y)
                        loss = F.cross_entropy(logits, yt)
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(sc)

            r4 = {sp: eval_128_seqs(m, test_4k[sp]) for sp in ("train", "unseen", "all")}
            r8 = {sp: eval_128_seqs(m, test_8k[sp]) for sp in ("train", "unseen", "all")}
            diag = run_pub_diagnostics(m, test_4k["unseen"][0]) if seed == seeds[0] else {}
            el = round(time.perf_counter() - t0, 1)
            u4_l.append(r4["unseen"]["mean"]); u8_l.append(r8["unseen"]["mean"])
            seed_rows.append({"seed": seed, "elapsed_s": el, "test_4K_128seq": r4, "extrap_8K_128seq": r8, "diagnostics": diag})
            dstr = ""
            if diag:
                nm, mt = diag["non_matching"], diag["matching"]
                dstr = (
                    f" | NM pSink={nm['mean_p_sink']:.3f} (>90%:{nm['pct_p_sink_gt_90']:4.1f}% >99%:{nm['pct_p_sink_gt_99']:4.1f}%) "
                    f"post||WoO|| M={mt['post_proj_out_norm']:.2f} vs NM={nm['post_proj_out_norm']:.2f}"
                )
            print(
                f"    seed={seed} {label:25s} | 4K_unseen={r4['unseen']['mean']:6.2f}% {r4['unseen']['ci95']} "
                f"(seen={r4['train']['mean']:6.2f}%) | 8K_ex={r8['unseen']['mean']:6.2f}% ({el}s){dstr}",
                flush=True,
            )
            del m, opt; torch.cuda.empty_cache()

        m4, m8 = sum(u4_l) / len(u4_l), sum(u8_l) / len(u8_l)
        s4 = (sum((x - m4) ** 2 for x in u4_l) / len(u4_l)) ** 0.5
        s8 = (sum((x - m8) ** 2 for x in u8_l) / len(u8_l)) ** 0.5
        res["arms"][label] = {
            "4K_unseen_mean": round(m4, 2), "4K_unseen_std": round(s4, 2), "4K_unseen_seeds": u4_l,
            "8K_extrap_mean": round(m8, 2), "8K_extrap_std": round(s8, 2), "8K_extrap_seeds": u8_l,
            "seed_details": seed_rows,
        }
        print(f"  [{label:25s}] 5-SEED 128-SEQ | 4K={m4:6.2f}% +- {s4:4.2f}% | 8K_ex={m8:6.2f}% +- {s8:4.2f}%", flush=True)
        out_p.write_text(json.dumps(res, indent=2))

    print(f"DONE_PUB_5SEED_4K_DIAG -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
