#!/usr/bin/env python3
"""2x2 Q/K Normalization Factorial + Adaptive Quiet-HLC Sweet-Spot (delta in {0.0, 0.4}) 4K -> 16K Suite (RTX 4090).

Uses the verified zero-overlap, 50/50 parity-balanced partition (`axyndra_c_flash.mqar_partition`) and reports
ALL THREE evaluation splits on fresh sequences:
  - `seen`   : fresh sequences containing training-partition `(key, val)` pairs
  - `unseen` : fresh sequences containing strictly held-out unseen `(key, val)` pairs (0.000% overlap, 50/50 parity)
  - `all`    : fresh sequences with unrestricted random `(key, val)` pairs

2x2 Normalization Factorial (all 100% pure sparse, zero dense layers, 256 random active distractors):
  1. `Unnorm_adapt_d0.0`     : Q=unnorm, K=unnorm, adaptive sink delta=0.0  (+ 8K extrap + 16K k=14)
  2. `Unnorm_adapt_d0.4`     : Q=unnorm, K=unnorm, adaptive sink delta=0.4  (+ 8K extrap + 16K k=14)
  3. `Unnorm_nosink`         : Q=unnorm, K=unnorm, NO sink                  (+ 8K extrap + 16K k=14)
  4. `Qonly_norm_adapt_d0.0` : Q=RMSNorm, K=unnorm, adaptive sink delta=0.0
  5. `Konly_norm_adapt_d0.0` : Q=unnorm, K=RMSNorm, adaptive sink delta=0.0
  6. `QKboth_norm_adapt_d0.0`: Q=RMSNorm, K=RMSNorm, adaptive sink delta=0.0
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from axyndra_c_flash import block_xor_cayley_attention, build_head_layer_covering_shifts
from benchmarks.bench_mqar_difficulty_matrix import MuonHybrid, sample_1hop_distractor


class FactBlock(nn.Module):
    def __init__(self, d: int, hq: int, layer_idx: int, num_layers: int, q_norm: bool, k_norm: bool, sink_init: float | None, adaptive_sink: bool):
        super().__init__()
        self.hq, self.hd = hq, d // hq
        self.layer_idx, self.num_layers = layer_idx, num_layers
        self.k_sh = 4
        self.adaptive_sink = adaptive_sink
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qn = nn.RMSNorm(self.hd) if q_norm else None
        self.kn = nn.RMSNorm(self.hd) if k_norm else None
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.op = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.sink = nn.Parameter(torch.full((hq,), float(sink_init), dtype=torch.float32)) if sink_init is not None else None

    def _qkv_rot(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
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
        return q, k, v

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self._qkv_rot(x, cos, sin)
        y = block_xor_cayley_attention(
            q, k, v, block_size=32, local_blocks=2, max_xor_blocks=self.k_sh,
            layer_idx=self.layer_idx, num_layers=self.num_layers, per_head=True,
            sink_logit=self.sink, adaptive_sink=self.adaptive_sink,
        )
        x = x + self.op(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class FactNet(nn.Module):
    def __init__(self, n_keys, n_vals, n_dist, q_norm, k_norm, sink_init, adaptive_sink, d=512, layers=8, hq=8, max_n=32768):
        super().__init__()
        self.d, self.layers, self.hq = d, layers, hq
        self.ke = nn.Embedding(n_keys + n_dist + 2, d)
        self.ve = nn.Embedding(n_vals + n_dist + 2, d)
        self.re = nn.Embedding(4, d)
        for e in (self.ke, self.ve, self.re):
            nn.init.normal_(e.weight, 0.0, 0.02)
        self.blks = nn.ModuleList([FactBlock(d, hq, l, layers, q_norm, k_norm, sink_init, adaptive_sink) for l in range(layers)])
        self.ln = nn.RMSNorm(d)
        self.head = nn.Linear(d, n_vals + 1, bias=False)
        nn.init.normal_(self.head.weight, 0.0, 0.02)
        hd = d // hq
        inv = 1.0 / (1e6 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        ang = torch.cat([torch.outer(torch.arange(max_n, dtype=torch.float32), inv)] * 2, -1)
        self.register_buffer("cos", ang.cos()[None, None])
        self.register_buffer("sin", ang.sin()[None, None])
        self.use_ckpt = False

    def forward_queries(self, ki, vi, ri, y):
        h = self.ke(ki) + self.ve(vi) + self.re(ri)
        T = ki.size(1)
        c, s = self.cos[:, :, :T], self.sin[:, :, :T]
        for b in self.blks:
            if self.use_ckpt and self.training:
                h = checkpoint(b, h, c, s, use_reentrant=False)
            else:
                h = b(h, c, s)
        mk = (y != -100)
        return self.head(self.ln(h[mk])), y[mk]


@torch.no_grad()
def eval_split(m: FactNet, vb) -> float:
    m.eval()
    ok = tot = 0
    for ki, vi, ri, y in vb:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, yt = m.forward_queries(ki, vi, ri, y)
        ok += int((logits.argmax(-1) == yt).sum())
        tot += int(yt.numel())
    return 100.0 * ok / tot


@torch.no_grad()
def eval_3splits(m: FactNet, val_dict: dict) -> dict:
    return {sp: round(eval_split(m, vb), 2) for sp, vb in val_dict.items()}


@torch.no_grad()
def run_rich_diagnostics(m: FactNet, batch, local_blocks: int = 2, block_size: int = 32) -> dict:
    """Matching vs non-matching diagnostics PLUS best-matching-head margin/p* and ||Q||, ||K_st||/||K_ds||."""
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
    inv_sqrt_d = 1.0 / math.sqrt(m.d // m.hq)

    ms = {k: [] for k in ("s_star", "max_d", "margin", "p_star", "p_sink", "ent", "out_norm")}
    nm = {k: [] for k in ("max_d", "p_sink", "ent", "out_norm")}
    best_per_q = {i: {"margin": -1e9, "p_star": 0.0, "s_star": -1e9} for i in range(len(queries))}
    kn_st, kn_ds, qn_q = [], [], []

    for l_idx, blk in enumerate(m.blks):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q, k, v = blk._qkv_rot(h, c, s)
        qf, kf, vf = q.float(), k.float(), v.float()
        kn = kf.norm(dim=-1)
        qn = qf.norm(dim=-1)
        kn_st.append(float(kn[(ri == 1).unsqueeze(1).expand_as(kn)].mean().item()))
        kn_ds.append(float(kn[(ri == 0).unsqueeze(1).expand_as(kn)].mean().item()))
        qn_q.append(float(qn[(ri == 2).unsqueeze(1).expand_as(qn)].mean().item()))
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
                    tau = float(sink_v[h_idx].item()) + (math.log(max(1.0, n_vis)) if blk.adaptive_sink else 0.0)
                    pa = F.softmax(torch.cat([logits, torch.tensor([tau], device=logits.device)]), dim=-1)
                    probs, p_sk = pa[:-1], float(pa[-1].item())
                else:
                    probs, p_sk = F.softmax(logits, dim=-1), 0.0
                on = float((probs @ vf[b, h_idx, vis_idx]).norm().item())
                ent = float(-(probs * probs.clamp(min=1e-12).log()).sum().item()) + (-p_sk * math.log(p_sk) if p_sk > 1e-12 else 0.0)
                hit = (vis_idx == t_pos)
                if bool(hit.any().item()):
                    ss = float(logits[hit][0].item())
                    dl = logits[~hit]
                    md = float(dl.max().item())
                    mg = ss - float(torch.logsumexp(dl, dim=0).item())
                    ps = float(probs[hit][0].item())
                    ms["s_star"].append(ss); ms["max_d"].append(md); ms["margin"].append(mg)
                    ms["p_star"].append(ps); ms["p_sink"].append(p_sk); ms["ent"].append(ent); ms["out_norm"].append(on)
                    if ps > best_per_q[qi]["p_star"]:
                        best_per_q[qi] = {"margin": mg, "p_star": ps, "s_star": ss}
                else:
                    nm["max_d"].append(float(logits.max().item())); nm["p_sink"].append(p_sk)
                    nm["ent"].append(ent); nm["out_norm"].append(on)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = blk(h, c, s)

    avg = lambda d: {k: round(sum(v) / max(1, len(v)), 4) for k, v in d.items()}
    bq_vals = [v for v in best_per_q.values() if v["s_star"] > -1e8]
    ks_m, kd_m, qq_m = sum(kn_st) / len(kn_st), sum(kn_ds) / len(kn_ds), sum(qn_q) / len(qn_q)
    return {
        "matching_mean": avg(ms),
        "matching_best_head_per_query": {
            "s_star": round(sum(v["s_star"] for v in bq_vals) / max(1, len(bq_vals)), 4),
            "margin": round(sum(v["margin"] for v in bq_vals) / max(1, len(bq_vals)), 4),
            "p_star": round(sum(v["p_star"] for v in bq_vals) / max(1, len(bq_vals)), 4),
        },
        "non_matching_mean": avg(nm),
        "q_norm_query": round(qq_m, 4),
        "k_norm_stored": round(ks_m, 4),
        "k_norm_distractor": round(kd_m, 4),
        "k_norm_ratio": round(ks_m / max(1e-6, kd_m), 4),
    }


def main():
    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    n_keys, n_vals, n_dist = 256, 256, 256
    evg = torch.Generator().manual_seed(99955)

    def _mk3(B, N, P, nb=4):
        return {
            sp: [sample_1hop_distractor(B, N, P, n_keys, n_vals, n_dist, evg, dev, split=sp) for _ in range(nb)]
            for sp in ("train", "unseen", "all")
        }

    val_1k = _mk3(16, 1024, 32, 3)
    val_4k = _mk3(16, 4096, 64, 4)
    val_8k = _mk3(8, 8192, 64, 3)
    val_16k = _mk3(4, 16384, 128, 4)

    arms = [
        # (label, q_norm, k_norm, sink_init, adaptive, run_16k)
        ("Unnorm_adapt_d0.0",      False, False, 0.0,  True,  True),
        ("Unnorm_adapt_d0.4",      False, False, 0.4,  True,  True),
        ("Unnorm_nosink",          False, False, None, False, True),
        ("Qonly_norm_adapt_d0.0",  True,  False, 0.0,  True,  False),
        ("Konly_norm_adapt_d0.0",  False, True,  0.0,  True,  False),
        ("QKboth_norm_adapt_d0.0", True,  True,  0.0,  True,  False),
    ]

    out_p = Path("benchmarks/results_qk_2x2_factorial_and_16k_4090.json")
    res = {"gpu": gpu, "partition": "parity_balanced_50_50_zero_overlap", "active_distractors": n_dist, "arms": {}}
    print(f"=== 2x2 Q/K FACTORIAL + ADAPTIVE SWEET-SPOT 4K->16K (PARITY-BALANCED 3-SPLIT) on {gpu} ===", flush=True)

    for label, qn, kn, sk, adapt, run_16k in arms:
        torch.manual_seed(42)
        m = FactNet(n_keys, n_vals, n_dist, qn, kn, sk, adapt).to(dev)
        opt = MuonHybrid(m, lr2=1.5e-2, lr1=2.0e-3)
        tg = torch.Generator().manual_seed(42055)
        t0 = time.perf_counter()
        arm_out = {"q_norm": qn, "k_norm": kn, "sink_init": sk, "adaptive_sink": adapt}
        print(f"\n=== {label} (q_norm={qn}, k_norm={kn}, sink={sk}, adapt={adapt}) ===", flush=True)

        stages = [
            ("1K",  1024,  32, 32, 1,  400,  4, val_1k),
            ("4K",  4096,  64, 16, 1,  900,  8, val_4k),
        ]
        if run_16k:
            stages.append(("16K", 16384, 128, 4, 2, 1000, 14, val_16k))

        for sn, N, npa, B, ga, steps, ks, vdict in stages:
            if sn == "16K" and arm_out.get("4K", {}).get("splits", {}).get("unseen", 0.0) < 90.0:
                continue
            m.use_ckpt = (N >= 16384)
            for b in m.blks:
                b.k_sh = ks
            hist = []
            for st in range(1, steps + 1):
                sc = min(1.0, st / 35.0) if st <= 35 else (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (st - 35) / max(1, steps - 35))))
                opt.zero_grad()
                tot_loss = 0.0
                for _ in range(ga):
                    ki, vi, ri, y = sample_1hop_distractor(B, N, npa, n_keys, n_vals, n_dist, tg, dev, "train")
                    m.train()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, yt = m.forward_queries(ki, vi, ri, y)
                        loss = F.cross_entropy(logits, yt) / ga
                    loss.backward()
                    tot_loss += loss.item()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(sc)
                if st % 150 == 0 or st == steps:
                    u_acc = eval_split(m, vdict["unseen"])
                    hist.append({"step": st, "loss": round(tot_loss, 4), "unseen": round(u_acc, 2)})
                    ss = ""
                    if sk is not None:
                        sv = torch.cat([b.sink.detach().float().cpu() for b in m.blks])
                        ss = f" | delta={sv.mean():+.2f}[{sv.min():+.2f},{sv.max():+.2f}]"
                    print(f"  [{label:22s} {sn:3s} k={ks:2d} st={st:4d}] loss={tot_loss:.4f} unseen={u_acc:6.2f}%{ss}", flush=True)
                    if u_acc >= 99.90 and st >= 300:
                        break
            sp3 = eval_3splits(m, vdict)
            arm_out[sn] = {"splits": sp3, "final_loss": round(tot_loss, 4), "steps_run": st, "history": hist}
            print(f"  [3-SPLIT {label:22s} {sn:3s}] seen={sp3['train']:6.2f}% | unseen={sp3['unseen']:6.2f}% | all={sp3['all']:6.2f}%", flush=True)
            if sn == "4K":
                for b in m.blks:
                    b.k_sh = 8
                ex8 = eval_3splits(m, val_8k)
                diag = run_rich_diagnostics(m, val_4k["unseen"][0])
                arm_out["4K"]["extrap_8K_3splits"] = ex8
                arm_out["4K"]["diagnostics"] = diag
                mm, mb, nm = diag["matching_mean"], diag["matching_best_head_per_query"], diag["non_matching_mean"]
                print(
                    f"  [4K DIAG {label:22s}] extrap8K_unseen={ex8['unseen']:5.2f}% | "
                    f"BEST_HEAD s*={mb['s_star']:.2f} margin={mb['margin']:+.2f} p*={mb['p_star']:.3f} | "
                    f"MATCH pSink={mm['p_sink']:.3f} ||O||={mm['out_norm']:.2f} | NOMATCH pSink={nm['p_sink']:.3f} ||O||={nm['out_norm']:.2f} | "
                    f"||Q||={diag['q_norm_query']:.2f} ||K_st||/||K_ds||={diag['k_norm_ratio']:.2f}x",
                    flush=True,
                )

        arm_out["elapsed_s"] = round(time.perf_counter() - t0, 1)
        res["arms"][label] = arm_out
        out_p.write_text(json.dumps(res, indent=2))
        del m, opt
        torch.cuda.empty_cache()

    print(f"DONE_QK_2X2_AND_16K -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
