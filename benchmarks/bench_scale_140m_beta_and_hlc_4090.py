#!/usr/bin/env python3
"""139.3M Parameter GQA N=16K Ablation on RTX 4090: Learnable Distant Logit Bias (beta_{l,h}),
Progressive Cayley Activation, and 100% Pure Sparse HLC-C-Flash (Zero Dense Layers!) + Exact NVML Energy.

Directly comparable apples-to-apples to `results_scale_140m_4090.json` (identical 139.3M 16L GQA architecture,
identical FineWeb-Edu 32.6M GPT-2 BPE cache & eval splits, identical 720s wall-clock budget, identical MuonHybrid!).

Arms tested:
  1. `hybrid_75_25_hlc_beta_m4` : 75% HLC-C-Flash + 25% Global, learnable per-head `xor_bias` init = -4.0
  2. `hybrid_75_25_hlc_prog`    : 75% HLC-C-Flash + 25% Global, Progressive Cayley (`k: 0->2->4->8->14`)
  3. `cflash_hlc_100_beta_m4`   : 100% PURE SPARSE HLC-C-Flash (0 dense layers!), learnable `xor_bias` init = -4.0
  4. `cflash_hlc_100_beta_0`    : 100% PURE SPARSE HLC-C-Flash (0 dense layers!), `xor_bias = None` (beta=0 control)
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from axyndra_c_flash import block_xor_cayley_attention

OUT_PATH = Path(__file__).resolve().parent / "results_scale_140m_beta_hlc_4090.json"
BASE_JSON = Path(__file__).resolve().parent / "results_scale_140m_4090.json"


def select_dense_backend(dev: torch.device) -> tuple[SDPBackend, str]:
    q = torch.randn(1, 6, 1024, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 2, 1024, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 2, 1024, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    for bk, name in [(SDPBackend.FLASH_ATTENTION, "FLASH_ATTENTION"), (SDPBackend.CUDNN_ATTENTION, "CUDNN_ATTENTION")]:
        try:
            with sdpa_kernel(bk):
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                o.sum().backward()
            return bk, name
        except Exception:
            pass
    return SDPBackend.EFFICIENT_ATTENTION, "EFFICIENT_ATTENTION"


class NVMLPowerMeter:
    """High-frequency continuous NVML GPU energy meter (20 Hz, <0.05 ms overhead; replaces laggy nvidia-smi subprocess)."""
    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self._running = False
        self._active = False
        self._lock = threading.Lock()
        self._joules = 0.0
        self._watt_sum = 0.0
        self._samples = 0
        self._last_t = 0.0
        self._thread = None
        self._nvml_ok = False
        try:
            import pynvml
            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._nvml_ok = True
        except Exception:
            self._nvml_ok = False

    def _read_watts(self) -> float:
        if not self._nvml_ok:
            return 0.0
        try:
            return float(self._pynvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
        except Exception:
            return 0.0

    def _loop(self):
        while self._running:
            t = time.perf_counter()
            w = self._read_watts()
            with self._lock:
                if self._active and w > 0.0:
                    dt = t - self._last_t
                    if 0.0 < dt < 2.0:
                        self._joules += w * dt
                        self._watt_sum += w
                        self._samples += 1
                self._last_t = t
            time.sleep(self.interval)

    def start(self):
        self._joules = 0.0
        self._watt_sum = 0.0
        self._samples = 0
        self._last_t = time.perf_counter()
        self._running = True
        self._active = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_active(self, active: bool):
        with self._lock:
            self._last_t = time.perf_counter()
            self._active = active

    def snapshot(self) -> tuple[float, float]:
        with self._lock:
            return self._joules / 1000.0, self._watt_sum / max(1, self._samples)

    def stop(self) -> tuple[float, float]:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return self.snapshot()


def newton_schulz_5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    tr = X.size(0) > X.size(1)
    if tr:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return (X.T if tr else X).to(G.dtype)


class MuonHybrid:
    def __init__(self, model: nn.Module, lr_2d: float = 1.5e-2, lr_1d: float = 2.0e-3, wd: float = 0.01):
        p2d, p1d_d, p1d_nd = [], [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "emb" not in n and "head" not in n:
                p2d.append(p)
            elif "emb" in n or "head" in n or p.ndim < 2:
                p1d_nd.append(p)
            else:
                p1d_d.append(p)
        self.p2d = p2d
        self.lr_2d, self.lr_1d, self.wd = lr_2d, lr_1d, wd
        self.buf = {id(p): torch.zeros_like(p) for p in p2d}
        self.adam = torch.optim.AdamW(
            [{"params": p1d_d, "weight_decay": wd}, {"params": p1d_nd, "weight_decay": 0.0}],
            lr=lr_1d, betas=(0.9, 0.95),
        )
        self._scale = 1.0

    def set_lr_scale(self, sc: float) -> None:
        self._scale = sc
        for pg in self.adam.param_groups:
            pg["lr"] = self.lr_1d * sc

    def zero_grad(self) -> None:
        self.adam.zero_grad(set_to_none=True)
        for p in self.p2d:
            p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        self.adam.step()
        lr = self.lr_2d * self._scale
        for p in self.p2d:
            if p.grad is None:
                continue
            m = self.buf[id(p)]
            m.mul_(0.95).add_(p.grad)
            upd = newton_schulz_5(p.grad + 0.95 * m)
            p.mul_(1.0 - lr * self.wd).add_(upd, alpha=-lr * (max(1.0, p.size(0) / p.size(1)) ** 0.5))


class ScaleHLCBlock(nn.Module):
    def __init__(
        self, d: int, hq: int, hkv: int, kind: str,
        sparse_idx: int, n_sparse: int, dense_bk: SDPBackend,
        local_blocks: int = 2, max_xor_blocks: int = 14, beta_init: float | None = None,
    ):
        super().__init__()
        self.hq, self.hkv, self.hd = hq, hkv, d // hq
        self.kind = kind
        self.sparse_idx = sparse_idx
        self.n_sparse = n_sparse
        self.dense_bk = dense_bk
        self.local_blocks = local_blocks
        self.max_xor_blocks = max_xor_blocks
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.q_proj = nn.Linear(d, hq * self.hd, bias=False)
        self.k_proj = nn.Linear(d, hkv * self.hd, bias=False)
        self.v_proj = nn.Linear(d, hkv * self.hd, bias=False)
        self.o_proj = nn.Linear(hq * self.hd, d, bias=False)
        inter = 2048
        self.w_gate = nn.Linear(d, inter, bias=False)
        self.w_up = nn.Linear(d, inter, bias=False)
        self.w_dn = nn.Linear(inter, d, bias=False)
        if kind == "cflash_hlc" and beta_init is not None:
            self.xor_bias = nn.Parameter(torch.full((hq,), float(beta_init), dtype=torch.float32))
        else:
            self.register_parameter("xor_bias", None)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        xn = self.n1(x)
        q = self.q_proj(xn).view(B, T, self.hq, self.hd).transpose(1, 2)
        k = self.k_proj(xn).view(B, T, self.hkv, self.hd).transpose(1, 2)
        v = self.v_proj(xn).view(B, T, self.hkv, self.hd).transpose(1, 2)
        cq, sq = cos.to(q.dtype), sin.to(q.dtype)
        q = q * cq + torch.cat([-q[..., self.hd // 2 :], q[..., : self.hd // 2]], dim=-1) * sq
        k = k * cq + torch.cat([-k[..., self.hd // 2 :], k[..., : self.hd // 2]], dim=-1) * sq

        if self.kind == "dense":
            with sdpa_kernel(self.dense_bk):
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.hq != self.hkv))
        else:
            y = block_xor_cayley_attention(
                q, k, v, block_size=32, local_blocks=self.local_blocks, max_xor_blocks=self.max_xor_blocks,
                layer_idx=self.sparse_idx, num_layers=self.n_sparse, per_head=True,
                start_cover_layer=1 if self.n_sparse >= 8 else 0,
                xor_bias=self.xor_bias if self.max_xor_blocks > 0 else None,
            )

        x = x + self.o_proj(y.transpose(1, 2).reshape(B, T, D))
        xn2 = self.n2(x)
        return x + self.w_dn(F.silu(self.w_gate(xn2)) * self.w_up(xn2))


class Scale140MHLC(nn.Module):
    def __init__(self, vocab_size: int, max_pos: int, arch: str, dense_bk: SDPBackend):
        super().__init__()
        d, layers, hq, hkv = 768, 16, 6, 2
        if arch.startswith("hybrid_75_25_"):
            sched = ["dense" if (i + 1) % 4 == 0 else "cflash_hlc" for i in range(layers)]
        elif arch.startswith("cflash_hlc_100_"):
            sched = ["cflash_hlc"] * layers
        else:
            raise ValueError(arch)
        beta_init = -4.0 if "beta_m4" in arch else None
        init_k = 0 if arch.endswith("_prog") else 14

        sp_idx = [i for i, k in enumerate(sched) if k == "cflash_hlc"]
        sp_map = {i: idx for idx, i in enumerate(sp_idx)}
        n_sp = max(1, len(sp_idx))

        self.emb = nn.Embedding(vocab_size, d)
        self.blocks = nn.ModuleList([
            ScaleHLCBlock(d, hq, hkv, sched[i], sp_map.get(i, 0), n_sp, dense_bk, 2, init_k, beta_init)
            for i in range(layers)
        ])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        res_std = 0.02 / math.sqrt(2.0 * layers)
        nn.init.normal_(self.emb.weight, 0.0, 0.02)
        for blk in self.blocks:
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.w_gate, blk.w_up):
                nn.init.normal_(lin.weight, 0.0, 0.02)
            for lin in (blk.o_proj, blk.w_dn):
                nn.init.normal_(lin.weight, 0.0, res_std)
        self.head.weight = self.emb.weight

        hd = d // hq
        inv_f = 1.0 / (500000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        ang = torch.cat([torch.outer(torch.arange(max_pos, dtype=torch.float32), inv_f)] * 2, dim=-1)
        self.register_buffer("cos", ang.cos()[None, None])
        self.register_buffer("sin", ang.sin()[None, None])

    def set_max_xor(self, k: int) -> None:
        for blk in self.blocks:
            if blk.kind == "cflash_hlc":
                blk.max_xor_blocks = k

    def beta_stats(self) -> dict | None:
        vals = [blk.xor_bias.detach().float().cpu() for blk in self.blocks if blk.xor_bias is not None]
        if not vals:
            return None
        cat = torch.cat(vals)
        return {
            "mean": round(float(cat.mean()), 4),
            "min": round(float(cat.min()), 4),
            "max": round(float(cat.max()), 4),
            "per_layer_mean": [round(float(v.mean()), 3) for v in vals],
        }

    def forward_hidden(self, x: torch.Tensor, use_ckpt: bool = False) -> torch.Tensor:
        h = self.emb(x)
        T = x.shape[1]
        c, s = self.cos[:, :, :T], self.sin[:, :, :T]
        for blk in self.blocks:
            if use_ckpt and self.training:
                h = torch.utils.checkpoint.checkpoint(blk, h, c, s, use_reentrant=False)
            else:
                h = blk(h, c, s)
        return self.norm(h)


def chunked_ce_backward(model: Scale140MHLC, h: torch.Tensor, targets: torch.Tensor, chunk_t: int = 2048) -> float:
    B, T, D = h.shape
    h_flat = h.reshape(B * T, D)
    t_flat = targets.reshape(B * T)
    N_tot = B * T
    grad_h = torch.empty_like(h_flat)
    loss_val = 0.0
    for s0 in range(0, N_tot, chunk_t):
        s1 = min(N_tot, s0 + chunk_t)
        hc = h_flat[s0:s1].detach().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model.head(hc)
            lc = F.cross_entropy(lg.float(), t_flat[s0:s1], reduction="sum") / float(N_tot)
        lc.backward()
        grad_h[s0:s1] = hc.grad
        loss_val += float(lc.item())
    h_flat.backward(grad_h)
    return loss_val


def load_fineweb_32m():
    cache_pt = Path.home() / ".cache" / "axyndra_c_flash" / "fineweb_edu_gpt2_bpe_32.6M.pt"
    d = torch.load(cache_pt, map_location="cpu", weights_only=False)
    return d["train"], d["val"], int(d["vocab_size"])


def load_python_stdlib_ood(n_tokens: int = 200_000) -> torch.Tensor:
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    stdlib_dir = Path(os.__file__).resolve().parent
    ids: list[int] = []
    for p in sorted(stdlib_dir.glob("*.py")):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if len(txt) < 500:
                continue
            ids.extend(enc.encode_ordinary(txt) + [enc.eot_token])
            if len(ids) >= n_tokens:
                break
        except Exception:
            continue
    return torch.tensor(ids[:n_tokens], dtype=torch.int32)


@torch.no_grad()
def eval_corpus_loss(model: Scale140MHLC, chunks: torch.Tensor, dev: torch.device, chunk_t: int = 2048) -> tuple[float, float]:
    model.eval()
    tot_nll = tail_nll = 0.0
    tot_tok = tail_tok = 0
    T = chunks.shape[1] - 1
    half = T // 2
    for i in range(len(chunks)):
        vb = chunks[i : i + 1].to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_hidden(vb[:, :-1], use_ckpt=False)
        tgt = vb[0, 1:]
        per_tok = torch.empty(T, dtype=torch.float32, device=dev)
        for s0 in range(0, T, chunk_t):
            s1 = min(T, s0 + chunk_t)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model.head(h[0, s0:s1])
            per_tok[s0:s1] = F.cross_entropy(lg.float(), tgt[s0:s1], reduction="none")
        tot_nll += float(per_tok.sum().item()); tot_tok += T
        tail_nll += float(per_tok[half:].sum().item()); tail_tok += (T - half)
    return tot_nll / tot_tok, tail_nll / tail_tok


@torch.no_grad()
def eval_12k_repeat_retrieval(model: Scale140MHLC, val_ids: torch.Tensor, dev: torch.device, n_docs: int = 16) -> dict:
    model.eval()
    N, p1, p2, span = 16384, 1024, 13312, 64
    nll1_all, nll2_all, nll1_post, nll2_post = [], [], [], []
    for i in range(n_docs):
        base = val_ids[i * (N + 1) : i * (N + 1) + N + 1].long().clone()
        if base.numel() < N + 1:
            break
        base[p2 : p2 + span] = base[p1 : p1 + span].clone()
        vb = base.unsqueeze(0).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_hidden(vb[:, :-1], use_ckpt=False)
            lg1 = model.head(h[0, p1 : p1 + span - 1]).float()
            lg2 = model.head(h[0, p2 : p2 + span - 1]).float()
        t1 = vb[0, p1 + 1 : p1 + span]
        t2 = vb[0, p2 + 1 : p2 + span]
        l1 = F.cross_entropy(lg1, t1, reduction="none")
        l2 = F.cross_entropy(lg2, t2, reduction="none")
        nll1_all.append(float(l1.mean())); nll2_all.append(float(l2.mean()))
        # Tokens 8..63 (after 8-token trigger prefix, eliminates splice boundary artifact!)
        nll1_post.append(float(l1[8:].mean())); nll2_post.append(float(l2[8:].mean()))
    m1, m2 = sum(nll1_all) / len(nll1_all), sum(nll2_all) / len(nll2_all)
    p1m, p2m = sum(nll1_post) / len(nll1_post), sum(nll2_post) / len(nll2_post)
    return {
        "nll_first": round(m1, 4), "nll_repeat_12k": round(m2, 4), "retrieval_nll_drop": round(m1 - m2, 4),
        "post_trigger_first": round(p1m, 4), "post_trigger_repeat_12k": round(p2m, 4),
        "post_trigger_drop": round(p1m - p2m, 4),
    }


def main():
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    dense_bk, dense_bk_name = select_dense_backend(dev)
    tr_ids, val_ids, vocab = load_fineweb_32m()
    py_ids = load_python_stdlib_ood(200_000)

    N_tr = 16384
    val_16k = val_ids[: (len(val_ids) // (N_tr + 1)) * (N_tr + 1)].view(-1, N_tr + 1)[:16].long()
    val_32k = val_ids[: (len(val_ids) // (32769)) * 32769].view(-1, 32769)[:8].long()
    val_py = py_ids[: (len(py_ids) // 8193) * 8193].view(-1, 8193)[:16].long()

    dense_target = 4.8882
    if BASE_JSON.exists():
        base_d = json.loads(BASE_JSON.read_text())
        dense_target = float(base_d.get("arms", {}).get("dense_100", {}).get("final_val_16k", 4.8882))

    budget_s = 720.0
    eval_every_s = 60.0
    arms = [
        "hybrid_75_25_hlc_beta_m4",
        "hybrid_75_25_hlc_prog",
        "cflash_hlc_100_beta_m4",
        "cflash_hlc_100_beta_0",
    ]
    print(f"=== 139.3M HLC + BETA / PROGRESSIVE ABLATION on {gpu_name} | dense_target={dense_target:.4f} | budget={budget_s:.0f}s ===", flush=True)
    results = {"gpu": gpu_name, "dense_backend": dense_bk_name, "dense_target_16k": dense_target, "budget_s": budget_s, "arms": {}}

    for arch in arms:
        torch.manual_seed(42)
        torch.cuda.empty_cache()
        model = Scale140MHLC(vocab, max_pos=32768, arch=arch, dense_bk=dense_bk).to(dev)
        opt = MuonHybrid(model, lr_2d=1.5e-2, lr_1d=2.0e-3, wd=0.01)
        meter = NVMLPowerMeter(interval=0.05)
        meter.start()

        # Warmup 2 steps
        for _ in range(2):
            xb = tr_ids[: N_tr + 1].long().unsqueeze(0).to(dev)
            model.train()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(xb[:, :-1], use_ckpt=True)
            chunked_ce_backward(model, h, xb[:, 1:])
            opt.zero_grad()
        torch.cuda.synchronize()

        tr_len = tr_ids.numel() - (N_tr + 2)
        g = torch.Generator().manual_seed(42)
        train_sec = 0.0
        step = 0
        next_eval_s = eval_every_s
        curve = []
        time_to_dense = None

        while train_sec < budget_s:
            frac = min(1.0, train_sec / budget_s)
            if arch.endswith("_prog"):
                k_now = 0 if frac < 0.10 else (2 if frac < 0.20 else (4 if frac < 0.35 else (8 if frac < 0.50 else 14)))
                model.set_max_xor(k_now)
            sc = min(1.0, (step + 1) / 30.0) if step < 30 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.set_lr_scale(sc)
            pos = int(torch.randint(0, tr_len, (1,), generator=g).item())
            xb = tr_ids[pos : pos + N_tr + 1].long().unsqueeze(0).to(dev)

            model.train()
            meter.set_active(True)
            torch.cuda.synchronize(); ts0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(xb[:, :-1], use_ckpt=True)
            chunked_ce_backward(model, h, xb[:, 1:])
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            torch.cuda.synchronize()
            dt = time.perf_counter() - ts0
            meter.set_active(False)
            train_sec += dt
            step += 1

            if train_sec >= next_eval_s or train_sec >= budget_s:
                kj, mw = meter.snapshot()
                vl, tl = eval_corpus_loss(model, val_16k, dev)
                tok_m = step * N_tr / 1e6
                if time_to_dense is None and vl <= dense_target:
                    if curve:
                        p_t, p_v = curve[-1]["train_sec"], curve[-1]["val_loss"]
                        alpha = (p_v - dense_target) / max(1e-9, p_v - vl)
                        time_to_dense = p_t + alpha * (train_sec - p_t)
                    else:
                        time_to_dense = train_sec
                curve.append({
                    "train_sec": round(train_sec, 1), "tokens_m": round(tok_m, 2),
                    "val_loss": round(vl, 4), "tail_loss": round(tl, 4),
                    "energy_kj": round(kj, 1), "mean_watts": round(mw, 1),
                })
                b_str = ""
                bs = model.beta_stats()
                if bs:
                    b_str = f" | beta={bs['mean']:+.2f} [{bs['min']:+.2f},{bs['max']:+.2f}]"
                print(
                    f"  [{arch:24s} @{train_sec:5.1f}s | {kj:6.1f}kJ ({mw:5.1f}W) | {tok_m:5.2f}M tok] "
                    f"val={vl:.4f} (PPL={math.exp(vl):6.2f}) | tail={tl:.4f}{b_str}",
                    flush=True,
                )
                next_eval_s += eval_every_s

        tot_kj, tot_w = meter.stop()
        # Final evals at k=14 for progressive too
        if arch.endswith("_prog"):
            model.set_max_xor(14)
        v16, t16 = eval_corpus_loss(model, val_16k, dev)
        v32, t32 = eval_corpus_loss(model, val_32k, dev)
        vpy, _ = eval_corpus_loss(model, val_py, dev)
        ret12k = eval_12k_repeat_retrieval(model, val_ids, dev)
        t_spd = round(budget_s / time_to_dense, 2) if time_to_dense else None

        results["arms"][arch] = {
            "steps": step, "tokens_m": round(step * N_tr / 1e6, 2),
            "tok_per_sec": round(step * N_tr / train_sec, 1),
            "final_val_16k": round(v16, 4), "final_ppl_16k": round(math.exp(v16), 2), "final_tail_16k": round(t16, 4),
            "extrap_32k_loss": round(v32, 4), "extrap_32k_tail": round(t32, 4),
            "python_ood_loss": round(vpy, 4), "retrieval_12k": ret12k,
            "energy_kj": round(tot_kj, 1), "mean_watts": round(tot_w, 1),
            "time_speedup_vs_dense": t_spd,
            "beta_final": model.beta_stats(),
            "curve": curve,
        }
        print(
            f"[DONE {arch}] val16K={v16:.4f} (PPL={math.exp(v16):.2f}) | 32K={v32:.4f} | py_OOD={vpy:.4f} | "
            f"12K_drop={ret12k['retrieval_nll_drop']} (post={ret12k['post_trigger_drop']}) | "
            f"{tot_kj:.1f}kJ ({tot_w:.1f}W) | speedup={t_spd}x",
            flush=True,
        )
        OUT_PATH.write_text(json.dumps(results, indent=2))
        del model, opt
        torch.cuda.empty_cache()

    print(f"DONE_BETA_HLC_140M_4090 -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
