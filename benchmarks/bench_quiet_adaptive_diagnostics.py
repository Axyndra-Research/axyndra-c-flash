#!/usr/bin/env python3
"""Adaptive Quiet-HLC + Per-Head Temperature + Full Matching/Non-Matching Mechanistic Diagnostics (1K -> 4K).

Tests on Active-Distractor MQAR (exact 0.000%-leakage unseen holdout, 256 random active distractors):
  1. NO QK-RMSNorm vs QK-RMSNorm + learnable per-head temperature alpha_{l,h} (1.5, 2.0)
  2. Adaptive Sink calibration tau_{i,l,h} = log(n_i) + delta_{l,h} across delta in {0, +2, +4} vs fixed sink vs no sink
  3. Learnable distance bias beta_{l,h} combined with Adaptive Quiet-HLC
  4. Exact Matching-Head vs Non-Matching-Head Mechanistic Diagnostics:
       - correct_key_logit, max_distractor_logit, retrieval_margin (s* - logsumexp(s_dist)),
         correct_key_prob, sink_prob, attn_entropy, output_norm, AND ||K_stored|| / ||K_distractor|| ratio!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from axyndra_c_flash import block_xor_cayley_attention, build_head_layer_covering_shifts
from benchmarks.bench_mqar_difficulty_matrix import MuonHybrid, sample_1hop_distractor


class DiagBlock(nn.Module):
    def __init__(
        self,
        d: int,
        hq: int,
        layer_idx: int,
        num_layers: int,
        k_sh: int,
        qk_norm: bool,
        temp_init: float | None,
        sink_init: float | None,
        adaptive_sink: bool,
        beta_init: float | None,
    ):
        super().__init__()
        self.hq, self.hd = hq, d // hq
        self.layer_idx, self.num_layers = layer_idx, num_layers
        self.k_sh = k_sh
        self.adaptive_sink = adaptive_sink
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qn = nn.RMSNorm(self.hd) if qk_norm else None
        self.kn = nn.RMSNorm(self.hd) if qk_norm else None
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.op = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.temp = nn.Parameter(torch.full((hq,), float(temp_init))) if temp_init is not None else None
        self.sink = nn.Parameter(torch.full((hq,), float(sink_init))) if sink_init is not None else None
        self.beta = nn.Parameter(torch.full((hq,), float(beta_init))) if beta_init is not None else None

    def _qkv_rot(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.hq, self.hd).unbind(2)
        if self.qn is not None:
            q, k = self.qn(q), self.kn(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cq, sq = cos.to(q.dtype), sin.to(q.dtype)
        q = q * cq + torch.cat([-q[..., self.hd // 2 :], q[..., : self.hd // 2]], -1) * sq
        k = k * cq + torch.cat([-k[..., self.hd // 2 :], k[..., : self.hd // 2]], -1) * sq
        if self.temp is not None:
            q = q * self.temp.view(1, self.hq, 1, 1).to(q.dtype)
        return q, k, v

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self._qkv_rot(x, cos, sin)
        y = block_xor_cayley_attention(
            q, k, v,
            block_size=32, local_blocks=2, max_xor_blocks=self.k_sh,
            layer_idx=self.layer_idx, num_layers=self.num_layers, per_head=True,
            xor_bias=self.beta, sink_logit=self.sink, adaptive_sink=self.adaptive_sink,
        )
        x = x + self.op(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class DiagNet(nn.Module):
    def __init__(
        self, n_keys: int, n_vals: int, n_dist: int, k_sh: int,
        qk_norm: bool, temp_init: float | None, sink_init: float | None,
        adaptive_sink: bool, beta_init: float | None,
        d: int = 512, layers: int = 8, hq: int = 8,
    ):
        super().__init__()
        self.d, self.layers, self.hq = d, layers, hq
        self.ke = nn.Embedding(n_keys + n_dist + 2, d)
        self.ve = nn.Embedding(n_vals + n_dist + 2, d)
        self.re = nn.Embedding(4, d)
        for e in (self.ke, self.ve, self.re):
            nn.init.normal_(e.weight, 0.0, 0.02)
        self.blks = nn.ModuleList([
            DiagBlock(d, hq, l, layers, k_sh, qk_norm, temp_init, sink_init, adaptive_sink, beta_init)
            for l in range(layers)
        ])
        self.ln = nn.RMSNorm(d)
        self.head = nn.Linear(d, n_vals + 1, bias=False)
        nn.init.normal_(self.head.weight, 0.0, 0.02)
        hd = d // hq
        inv = 1.0 / (1e6 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        ang = torch.cat([torch.outer(torch.arange(8192, dtype=torch.float32), inv)] * 2, -1)
        self.register_buffer("cos", ang.cos()[None, None])
        self.register_buffer("sin", ang.sin()[None, None])

    def forward(self, ki, vi, ri):
        h = self.ke(ki) + self.ve(vi) + self.re(ri)
        T = ki.size(1)
        c, s = self.cos[:, :, :T], self.sin[:, :, :T]
        for b in self.blks:
            h = b(h, c, s)
        return self.head(self.ln(h))


@torch.no_grad()
def evaluate_acc(m: DiagNet, val_batches) -> float:
    m.eval()
    ok = tot = 0
    for ki, vi, ri, y in val_batches:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p = m(ki, vi, ri).argmax(-1)
        mk = y != -100
        ok += int((p[mk] == y[mk]).sum())
        tot += int(mk.sum())
    return 100.0 * ok / tot


@torch.no_grad()
def run_mechanistic_diagnostics(m: DiagNet, batch, local_blocks: int = 2, block_size: int = 32) -> dict:
    """Compute exact Matching vs Non-Matching head diagnostics + ||K_stored|| / ||K_dist|| ratio."""
    m.eval()
    ki, vi, ri, y = batch
    B = min(4, ki.size(0))
    ki, vi, ri, y = ki[:B], vi[:B], ri[:B], y[:B]
    T = ki.size(1)
    nb = T // block_size
    k_sh = m.blks[0].k_sh
    sched = build_head_layer_covering_shifts(nb, k_sh, num_layers=m.layers, num_heads=m.hq, local_blocks=local_blocks)

    # Map each query (b, q_pos) -> its unique stored fact position t_pos (role == 1 with same key)
    queries = []  # list of (b, q_pos, t_pos)
    ki_cpu, ri_cpu = ki.cpu(), ri.cpu()
    for b in range(B):
        store_map = {}
        for pos in range(T):
            if ri_cpu[b, pos].item() == 1:
                store_map[int(ki_cpu[b, pos].item())] = pos
        for pos in range(T):
            if ri_cpu[b, pos].item() == 2:
                k_id = int(ki_cpu[b, pos].item())
                if k_id in store_map and store_map[k_id] < pos:
                    queries.append((b, pos, store_map[k_id]))

    h = m.ke(ki) + m.ve(vi) + m.re(ri)
    c, s = m.cos[:, :, :T], m.sin[:, :, :T]
    inv_sqrt_d = 1.0 / math.sqrt(m.d // m.hq)

    match_stats = {k: [] for k in ("correct_logit", "max_dist_logit", "margin", "correct_prob", "sink_prob", "entropy", "out_norm")}
    nomatch_stats = {k: [] for k in ("max_dist_logit", "sink_prob", "entropy", "out_norm")}
    knorm_stored_all, knorm_dist_all = [], []

    for l_idx, blk in enumerate(m.blks):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q, k, v = blk._qkv_rot(h, c, s)
        qf, kf, vf = q.float(), k.float(), v.float()

        # Key norm ratio: stored facts (ri==1) vs active distractors (ri==0)
        kn = kf.norm(dim=-1)  # [B, H, T]
        st_m = (ri == 1).unsqueeze(1).expand_as(kn)
        ds_m = (ri == 0).unsqueeze(1).expand_as(kn)
        knorm_stored_all.append(float(kn[st_m].mean().item()))
        knorm_dist_all.append(float(kn[ds_m].mean().item()))

        beta_v = blk.beta.detach().float() if blk.beta is not None else None
        sink_v = blk.sink.detach().float() if blk.sink is not None else None

        # Sample up to 64 queries for ultra-fast exact inspection across all 64 (layer, head) slots
        for b, q_pos, t_pos in queries[:64]:
            bq = q_pos // block_size
            ls = max(0, bq - local_blocks + 1)
            loc_start_tok = ls * block_size
            for h_idx in range(m.hq):
                xor_bks = sorted({bq ^ sh for sh in sched[l_idx][h_idx] if (bq ^ sh) < ls})
                vis_parts = [torch.arange(loc_start_tok, q_pos + 1, device=ki.device)]
                is_xor_parts = [torch.zeros(q_pos - loc_start_tok + 1, dtype=torch.bool, device=ki.device)]
                for bk in xor_bks:
                    vis_parts.append(torch.arange(bk * block_size, (bk + 1) * block_size, device=ki.device))
                    is_xor_parts.append(torch.ones(block_size, dtype=torch.bool, device=ki.device))
                vis_idx = torch.cat(vis_parts)
                is_xor = torch.cat(is_xor_parts)

                logits = (qf[b, h_idx, q_pos] @ kf[b, h_idx, vis_idx].T) * inv_sqrt_d
                if beta_v is not None:
                    logits = logits + is_xor.float() * beta_v[h_idx]
                n_vis = float(vis_idx.numel())

                if sink_v is not None:
                    tau = float(sink_v[h_idx].item()) + (math.log(max(1.0, n_vis)) if blk.adaptive_sink else 0.0)
                    aug = torch.cat([logits, torch.tensor([tau], device=logits.device, dtype=torch.float32)])
                    probs_all = F.softmax(aug, dim=-1)
                    probs = probs_all[:-1]
                    p_sink = float(probs_all[-1].item())
                else:
                    probs = F.softmax(logits, dim=-1)
                    p_sink = 0.0

                out_vec = probs @ vf[b, h_idx, vis_idx]
                out_norm = float(out_vec.norm().item())
                p_safe = probs.clamp(min=1e-12)
                ent = float(-(probs * p_safe.log()).sum().item())
                if sink_v is not None and p_sink > 1e-12:
                    ent += -p_sink * math.log(p_sink)

                hit = (vis_idx == t_pos)
                if bool(hit.any().item()):
                    s_star = float(logits[hit][0].item())
                    dist_logits = logits[~hit]
                    max_d = float(dist_logits.max().item())
                    lse_d = float(torch.logsumexp(dist_logits, dim=0).item())
                    p_star = float(probs[hit][0].item())
                    match_stats["correct_logit"].append(s_star)
                    match_stats["max_dist_logit"].append(max_d)
                    match_stats["margin"].append(s_star - lse_d)
                    match_stats["correct_prob"].append(p_star)
                    match_stats["sink_prob"].append(p_sink)
                    match_stats["entropy"].append(ent)
                    match_stats["out_norm"].append(out_norm)
                else:
                    nomatch_stats["max_dist_logit"].append(float(logits.max().item()))
                    nomatch_stats["sink_prob"].append(p_sink)
                    nomatch_stats["entropy"].append(ent)
                    nomatch_stats["out_norm"].append(out_norm)

        # Advance h to next layer
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = blk(h, c, s)

    def _avg(lst):
        return round(sum(lst) / max(1, len(lst)), 4)

    ks_mean = sum(knorm_stored_all) / len(knorm_stored_all)
    kd_mean = sum(knorm_dist_all) / len(knorm_dist_all)
    return {
        "matching": {k: _avg(v) for k, v in match_stats.items()},
        "non_matching": {k: _avg(v) for k, v in nomatch_stats.items()},
        "k_norm_stored": round(ks_mean, 4),
        "k_norm_distractor": round(kd_mean, 4),
        "k_norm_ratio_stored_over_dist": round(ks_mean / max(1e-6, kd_mean), 4),
        "n_matching_obs": len(match_stats["margin"]),
        "n_nonmatching_obs": len(nomatch_stats["sink_prob"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps1k", type=int, default=400)
    ap.add_argument("--steps4k", type=int, default=900)
    ap.add_argument("--k4k", type=int, default=8, help="XOR shifts/head at 4K (k=8 -> 512 slots = 4x cover)")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    n_keys, n_vals, n_dist = 256, 256, 256
    ev_g = torch.Generator().manual_seed(99991)
    val_1k = [sample_1hop_distractor(16, 1024, 32, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(4)]
    val_4k = [sample_1hop_distractor(16, 4096, 64, n_keys, n_vals, n_dist, ev_g, dev, split="unseen") for _ in range(4)]

    arms = [
        # (label, qk_norm, temp_init, sink_init, adaptive_sink, beta_init)
        ("std_noQK",              False, None, None, False, None),
        ("noQK_adapt_d0",         False, None,  0.0, True,  None),
        ("noQK_adapt_d2",         False, None,  2.0, True,  None),
        ("noQK_adapt_d4",         False, None,  4.0, True,  None),
        ("noQK_fixed_sk6",        False, None,  6.0, False, None),
        ("noQK_adapt_d2_temp2",   False,  2.0,  2.0, True,  None),
        ("noQK_adapt_d2_beta_m2", False, None,  2.0, True,  -2.0),
        ("qkn_temp1.5_adapt_d2",  True,   1.5,  2.0, True,  None),
        ("qkn_temp2.0_adapt_d2",  True,   2.0,  2.0, True,  None),
    ]

    print(f"=== ADAPTIVE QUIET-HLC + TEMPERATURE + 7-METRIC DIAGNOSTICS on {gpu} (1K k=4 -> 4K k={args.k4k}, 256 active distractors, 0.000% leak) ===", flush=True)
    res = {"gpu": gpu, "steps1k": args.steps1k, "steps4k": args.steps4k, "k4k": args.k4k, "arms": {}}
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    for label, qk_norm, temp_init, sink_init, adapt, beta_init in arms:
        torch.manual_seed(42)
        m = DiagNet(n_keys, n_vals, n_dist, 4, qk_norm, temp_init, sink_init, adapt, beta_init).to(dev)
        opt = MuonHybrid(m, lr2=1.5e-2, lr1=2.0e-3)
        tg = torch.Generator().manual_seed(42013)
        t0 = time.perf_counter()
        print(f"\n=== {label} (qk_norm={qk_norm}, temp={temp_init}, sink={sink_init}, adapt={adapt}, beta={beta_init}) ===", flush=True)
        arm_res = {"1K": {}, "4K": {}}
        for sn, N, npa, B, steps, ks, vb in [
            ("1K", 1024, 32, 32, args.steps1k, 4, val_1k),
            ("4K", 4096, 64, 16, args.steps4k, args.k4k, val_4k),
        ]:
            for b in m.blks:
                b.k_sh = ks
            hist = []
            acc = 0.0
            for st in range(1, steps + 1):
                sc = min(1.0, st / 30.0) if st <= 30 else (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (st - 30) / max(1, steps - 30))))
                ki, vi, ri, y = sample_1hop_distractor(B, N, npa, n_keys, n_vals, n_dist, tg, dev, "train")
                m.train()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(m(ki, vi, ri).reshape(-1, n_vals + 1), y.reshape(-1), ignore_index=-100)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(sc)
                if st % 150 == 0 or st == steps:
                    acc = evaluate_acc(m, vb)
                    hist.append({"step": st, "loss": round(loss.item(), 4), "unseen": round(acc, 2)})
                    extras = []
                    if sink_init is not None:
                        sv = torch.cat([b.sink.detach().float().cpu() for b in m.blks])
                        extras.append(f"sink={sv.mean():.2f}[{sv.min():.2f},{sv.max():.2f}]")
                    if temp_init is not None:
                        tv = torch.cat([b.temp.detach().float().cpu() for b in m.blks])
                        extras.append(f"temp={tv.mean():.2f}[{tv.min():.2f},{tv.max():.2f}]")
                    if beta_init is not None:
                        bv = torch.cat([b.beta.detach().float().cpu() for b in m.blks])
                        extras.append(f"beta={bv.mean():.2f}")
                    ex_s = (" | " + " ".join(extras)) if extras else ""
                    print(f"  [{label:22s} {sn} k={ks} st={st:3d}] loss={loss.item():.4f} unseen={acc:6.2f}%{ex_s}", flush=True)
                    if acc >= 99.90 and st >= 200:
                        break
            arm_res[sn] = {"final_unseen": round(acc, 2), "final_loss": round(loss.item(), 4), "steps_run": st, "history": hist}

        diag = run_mechanistic_diagnostics(m, val_4k[0])
        arm_res["diagnostics_4K"] = diag
        arm_res["elapsed_s"] = round(time.perf_counter() - t0, 1)
        mt, nm = diag["matching"], diag["non_matching"]
        print(
            f"  [DIAG 4K {label:20s}] MATCH: s*={mt['correct_logit']:.2f} maxD={mt['max_dist_logit']:.2f} "
            f"margin={mt['margin']:+.2f} p*={mt['correct_prob']:.3f} pSink={mt['sink_prob']:.3f} ||O||={mt['out_norm']:.2f} | "
            f"NOMATCH: pSink={nm['sink_prob']:.3f} ||O||={nm['out_norm']:.2f} | ||K_st||/||K_ds||={diag['k_norm_ratio_stored_over_dist']:.2f}x",
            flush=True,
        )
        res["arms"][label] = arm_res
        out_p.write_text(json.dumps(res, indent=2))
        del m, opt
        torch.cuda.empty_cache()

    print(f"DONE_ADAPTIVE_QUIET_DIAG -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
