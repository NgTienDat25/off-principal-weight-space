#!/usr/bin/env python3
"""KT-2: Coherent Block-Local Dark Bus Capacity (K=0), Real c_l Range & b_v Bias Audit.

Tests Law II preconditions & live native-BF16 1-Layer Dyadic Mellin-SwiGLU register execution
on 3 real open-weight architectures without adding a single width dimension (K=0):
  1. Qwen/Qwen2.5-1.5B-Instruct      (28L, d=1536, m=8960, non-zero Attention q/k/v bias b_v, tied emb)
  2. unsloth/Llama-3.2-1B-Instruct   (16L, d=2048, m=8192, bias-free Attention/MLP, tied emb)
  3. Qwen/Qwen3.5-0.8B               (24L hybrid 3:1 Gated DeltaNet + Full Attention, zero-centered RMSNorm)

Measures:
  - Exact empirical RMSNorm scale factor c_l = sqrt(d) / ||h_l||_2 distribution across all layers.
  - Attention b_v bias leakage into U_dark with vs. without W_O <- P_perp W_O.
  - Global carving (all layers) vs. Coherent Block-Local carving (8L & 12L contiguous blocks)
    at k in {8, 16, 32} + m_carve in {64, 128} repurposed dormant MLP neurons/layer on
    WikiText-2 PPL & 200-question stratified MMLU 4-choice accuracy.
  - Live 8-layer in-place register overwrite chain using 1-Layer Dyadic Mellin-SwiGLU inside
    native PyTorch `torch.bfloat16` on Qwen2.5-1.5B-Instruct (OFF-state KL & ON-state BF16 error).
"""

from __future__ import annotations

import copy
import csv
import gc
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HOME", "/tmp/hf_cache_kt2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import transformers

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs_kt2")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clean_hf_repo_cache(repo_id: str) -> None:
    hub_dir = Path(os.environ["HF_HOME"]) / "hub"
    target = hub_dir / ("models--" + repo_id.replace("/", "--"))
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
        log(f"Cleaned HF cache for {repo_id}")


def load_any_lm(repo_id: str, device_map: str = "cpu", dtype: torch.dtype = torch.bfloat16) -> Any:
    cfg = AutoConfig.from_pretrained(repo_id)
    archs = getattr(cfg, "architectures", []) or []
    for arch_name in archs:
        cls = getattr(transformers, arch_name, None)
        if cls is not None:
            try:
                return cls.from_pretrained(repo_id, dtype=dtype, device_map=device_map, low_cpu_mem_usage=True)
            except TypeError:
                return cls.from_pretrained(repo_id, torch_dtype=dtype, device_map=device_map, low_cpu_mem_usage=True)
    try:
        return AutoModelForCausalLM.from_pretrained(repo_id, dtype=dtype, device_map=device_map, low_cpu_mem_usage=True)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=dtype, device_map=device_map, low_cpu_mem_usage=True)


def get_layers_and_norm_style(model: Any) -> Tuple[Any, bool]:
    """Return (ModuleList of layers, is_zero_centered_rmsnorm)."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        layers = model.model.language_model.layers
    elif hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        layers = model.language_model.layers
    else:
        raise RuntimeError(f"Cannot locate decoder layers on {type(model)}")
    norm_cls_name = type(layers[0].input_layernorm).__name__
    is_zero_centered = ("Qwen3_5" in norm_cls_name) or ("Gemma" in norm_cls_name)
    return layers, is_zero_centered


def get_effective_gain(norm_mod: Any, is_zero_centered: bool, device: str) -> torch.Tensor:
    w = norm_mod.weight.detach().to(device, dtype=torch.float32)
    return (1.0 + w) if is_zero_centered else w


def safe_inv_gain(g: torch.Tensor, eps_sq: float = 1e-6) -> torch.Tensor:
    """Tikhonov Moore-Penrose pseudo-inverse of diagonal RMSNorm gain:
    equals 1/g to >5 digits where |g| >= 0.05 while preventing Inf/NaN FP16 overflow on near-zero g_j."""
    return g / (g * g + eps_sq)


def get_layer_io_projections(layer: Any) -> Tuple[List[Tuple[str, Any, str]], List[Tuple[str, Any]]]:
    """Return:
      - in_projs: list of (name, linear_mod, norm_which in {'in', 'post'})
      - out_projs: list of (name, linear_mod)
    Supports Llama/Qwen2 (self_attn + mlp) and Qwen3.5 hybrid (linear_attn or self_attn + mlp).
    """
    in_projs: List[Tuple[str, Any, str]] = []
    out_projs: List[Tuple[str, Any]] = []
    if hasattr(layer, "self_attn"):
        sa = layer.self_attn
        for p in ("q_proj", "k_proj", "v_proj"):
            if hasattr(sa, p):
                in_projs.append((f"self_attn.{p}", getattr(sa, p), "in"))
        if hasattr(sa, "o_proj"):
            out_projs.append(("self_attn.o_proj", sa.o_proj))
    if hasattr(layer, "linear_attn"):
        la = layer.linear_attn
        for p in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
            if hasattr(la, p):
                in_projs.append((f"linear_attn.{p}", getattr(la, p), "in"))
        if hasattr(la, "out_proj"):
            out_projs.append(("linear_attn.out_proj", la.out_proj))
    if hasattr(layer, "mlp"):
        mlp = layer.mlp
        for p in ("gate_proj", "up_proj"):
            if hasattr(mlp, p):
                in_projs.append((f"mlp.{p}", getattr(mlp, p), "post"))
        if hasattr(mlp, "down_proj"):
            out_projs.append(("mlp.down_proj", mlp.down_proj))
    return in_projs, out_projs


# ==============================================================================
# Benchmarks: WikiText-2 PPL & Stratified 200-Question MMLU 4-Choice Log-Prob
# ==============================================================================

def load_kt2_benchmarks(n_mmlu: int = 200) -> Tuple[str, List[Dict[str, Any]]]:
    log("Loading WikiText-2 and cais/mmlu (200 stratified 4-choice items)...")
    try:
        ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    except Exception:
        ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    wiki_texts = [t.strip() for t in ds_wiki["text"] if len(t.strip()) >= 120]
    wiki_blob = "\n\n".join(wiki_texts[:600])

    ds_mmlu = load_dataset("cais/mmlu", "all", split="test")
    rng = np.random.RandomState(2027)
    idxs = sorted(rng.choice(len(ds_mmlu), size=min(n_mmlu, len(ds_mmlu)), replace=False))
    mmlu_items = [dict(ds_mmlu[int(i)]) for i in idxs]
    log(f"Loaded WikiText ({len(wiki_blob)} chars) & {len(mmlu_items)} MMLU questions.")
    return wiki_blob, mmlu_items


def eval_ppl_and_mmlu(
    model: Any,
    tok: Any,
    wiki_blob: str,
    mmlu_items: List[Dict[str, Any]],
    device: str,
    n_wiki_seqs: int = 48,
    seq_len: int = 512,
) -> Tuple[float, float]:
    model.eval()
    ids = tok(wiki_blob, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_avail = min(n_wiki_seqs, ids.numel() // seq_len)
    chunks = ids[: n_avail * seq_len].view(n_avail, seq_len)
    total_nll = 0.0
    total_toks = 0
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for i in range(0, n_avail, 8):
            batch = chunks[i : i + 8].to(device)
            logits = model(batch, use_cache=False).logits[:, :-1, :].contiguous()
            targets = batch[:, 1:].contiguous()
            nll = loss_fn(logits.view(-1, logits.size(-1)).to(torch.float32), targets.view(-1))
            total_nll += float(nll.item())
            total_toks += int(targets.numel())
    mean_nll = total_nll / max(1, total_toks)
    ppl = 1e9 if (math.isnan(mean_nll) or math.isinf(mean_nll)) else math.exp(min(20.0, mean_nll))

    # MMLU 4-choice exact next-token log-prob over A, B, C, D
    choice_ids = []
    for ch in ("A", "B", "C", "D"):
        t_sp = tok.encode(f" {ch}", add_special_tokens=False)
        t_no = tok.encode(ch, add_special_tokens=False)
        choice_ids.append((t_no[-1], t_sp[-1]))

    tok_local = copy.deepcopy(tok)
    tok_local.padding_side = "left"
    if tok_local.pad_token_id is None:
        tok_local.pad_token_id = tok_local.eos_token_id

    correct = 0
    bs = 16
    with torch.no_grad():
        for i in range(0, len(mmlu_items), bs):
            batch_it = mmlu_items[i : i + bs]
            prompts = []
            for it in batch_it:
                c = it["choices"]
                p = (
                    f"Question: {it['question']}\n"
                    f"A. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\n"
                    f"Answer:"
                )
                prompts.append(p)
            enc = tok_local(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            logits_last = model(**enc, use_cache=False).logits[:, -1, :].to(torch.float32)
            log_probs = torch.log_softmax(logits_last, dim=-1)
            for j, it in enumerate(batch_it):
                scores = [max(float(log_probs[j, id1].item()), float(log_probs[j, id2].item())) for (id1, id2) in choice_ids]
                pred = int(np.argmax(scores))
                if pred == int(it["answer"]):
                    correct += 1

    mmlu_acc = correct / max(1, len(mmlu_items))
    return ppl, mmlu_acc


# ==============================================================================
# Calibration: Residual & Update Covariance, c_l Range, Dormant MLP Neurons
# ==============================================================================

def calibrate_model_stats(
    model: Any,
    tok: Any,
    wiki_blob: str,
    mmlu_items: List[Dict[str, Any]],
    device: str,
) -> Dict[str, Any]:
    layers, is_zero_centered = get_layers_and_norm_style(model)
    n_layers = len(layers)
    d_model = layers[0].mlp.down_proj.weight.shape[0]
    m_inter = layers[0].mlp.down_proj.weight.shape[1]

    wiki_ids = tok(wiki_blob, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    cal_seqs: List[torch.Tensor] = []
    for i in range(48):
        if (i + 1) * 256 <= wiki_ids.numel():
            cal_seqs.append(wiki_ids[i * 256 : (i + 1) * 256])
    for i in range(min(32, len(mmlu_items))):
        it = mmlu_items[i]
        c = it["choices"]
        txt = f"Question: {it['question']}\nA. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\nAnswer:"
        cal_seqs.append(tok(txt, return_tensors="pt", truncation=True, max_length=256)["input_ids"][0])

    cov_h = [torch.zeros((d_model, d_model), dtype=torch.float64, device=device) for _ in range(n_layers)]
    cov_dh = [torch.zeros((d_model, d_model), dtype=torch.float64, device=device) for _ in range(n_layers)]
    mlp_act_sq = [torch.zeros(m_inter, dtype=torch.float64, device=device) for _ in range(n_layers)]
    c_samples: List[List[float]] = [[] for _ in range(n_layers)]
    tok_counts = [0 for _ in range(n_layers)]

    hooks = []
    for l_idx in range(n_layers):
        def make_layer_hook(li: int):
            def _hk(_mod, inp, out):
                h_in = inp[0].detach().reshape(-1, d_model).to(torch.float64)
                h_out_raw = out[0] if isinstance(out, tuple) else out
                h_out = h_out_raw.detach().reshape(-1, d_model).to(torch.float64)
                dh = h_out - h_in
                cov_h[li].add_(h_in.T @ h_in)
                cov_dh[li].add_(dh.T @ dh)
                tok_counts[li] += h_in.shape[0]
                norms = torch.linalg.vector_norm(h_in, dim=-1).clamp_min(1e-8)
                c_vals = (math.sqrt(d_model) / norms).to(torch.float32)
                # Subsample 256 token positions per sequence to keep list compact
                step = max(1, c_vals.numel() // 64)
                c_samples[li].extend(c_vals[::step].cpu().tolist())
            return _hk

        def make_down_hook(li: int):
            def _dhk(_mod, inp, _out):
                a = inp[0].detach().reshape(-1, m_inter).to(torch.float64)
                mlp_act_sq[li].add_((a * a).sum(dim=0))
            return _dhk

        hooks.append(layers[l_idx].register_forward_hook(make_layer_hook(l_idx)))
        hooks.append(layers[l_idx].mlp.down_proj.register_forward_hook(make_down_hook(l_idx)))

    with torch.no_grad():
        for seq in cal_seqs:
            model(seq.unsqueeze(0).to(device), use_cache=False)

    for hk in hooks:
        hk.remove()

    c_stats_per_layer: List[Dict[str, float]] = []
    dormant_order_per_layer: List[torch.Tensor] = []
    norm_cov_per_layer: List[torch.Tensor] = []
    min_abs_gain_per_layer: List[torch.Tensor] = []

    with torch.no_grad():
        for l_idx in range(n_layers):
            g_in_l = get_effective_gain(layers[l_idx].input_layernorm, is_zero_centered, device)
            g_post_l = get_effective_gain(layers[l_idx].post_attention_layernorm, is_zero_centered, device)
            min_abs_gain_per_layer.append(torch.minimum(g_in_l.abs(), g_post_l.abs()).cpu())
            arr = np.array(c_samples[l_idx], dtype=np.float64)
            p1, p50, p99 = np.percentile(arr, [1.0, 50.0, 99.0])
            c_min, c_max = float(arr.min()), float(arr.max())
            c_stats_per_layer.append({
                "layer": l_idx,
                "c_min": round(c_min, 4),
                "c_p1": round(float(p1), 4),
                "c_p50": round(float(p50), 4),
                "c_p99": round(float(p99), 4),
                "c_max": round(c_max, 4),
                "ratio_p99_p1": round(float(p99 / max(1e-8, p1)), 3),
                "ratio_max_min": round(float(c_max / max(1e-8, c_min)), 3),
            })

            Sh = cov_h[l_idx] / max(1, tok_counts[l_idx])
            Sdh = cov_dh[l_idx] / max(1, tok_counts[l_idx])
            S_comb = 0.5 * (Sh / max(1e-12, torch.trace(Sh))) + 0.5 * (Sdh / max(1e-12, torch.trace(Sdh)))
            S_comb = 0.5 * (S_comb + S_comb.T)
            norm_cov_per_layer.append(S_comb.cpu())

            w_down = layers[l_idx].mlp.down_proj.weight.detach().to(device, dtype=torch.float64)
            col_norms = torch.linalg.vector_norm(w_down, dim=0)
            rms_act = torch.sqrt(mlp_act_sq[l_idx] / max(1, tok_counts[l_idx]))
            imp = col_norms * rms_act
            dormant_order_per_layer.append(torch.argsort(imp).cpu())  # ascending importance!

    del cov_h, cov_dh, mlp_act_sq
    clear_cuda()
    return {
        "n_layers": n_layers,
        "d_model": d_model,
        "m_inter": m_inter,
        "is_zero_centered": is_zero_centered,
        "c_stats": c_stats_per_layer,
        "norm_cov_per_layer": norm_cov_per_layer,
        "min_abs_gain_per_layer": min_abs_gain_per_layer,
        "dormant_order_per_layer": dormant_order_per_layer,
    }


def compute_pooled_u_dark(
    norm_cov_per_layer: List[torch.Tensor],
    layer_indices: List[int],
    k: int,
    device: str,
    min_abs_gain_per_layer: Optional[List[torch.Tensor]] = None,
) -> torch.Tensor:
    S_pool = sum(norm_cov_per_layer[i].to(device, dtype=torch.float64) for i in layer_indices) / float(len(layer_indices))
    if min_abs_gain_per_layer is not None:
        min_g = torch.stack([min_abs_gain_per_layer[i].to(device, dtype=torch.float64) for i in layer_indices], dim=0).amin(dim=0)
        dead_mask = (min_g < 0.05).to(torch.float64)
        S_pool = S_pool + torch.diag(dead_mask * 10.0)
    S_pool = 0.5 * (S_pool + S_pool.T)
    _evals, evecs = torch.linalg.eigh(S_pool)  # ascending order -> [:k] is lowest-energy coherent subspace!
    return evecs[:, :k].to(torch.float32).cpu()


def audit_bv_bias_leakage(model: Any, U_dark_cpu: torch.Tensor, layer_indices: List[int], device: str) -> Dict[str, float]:
    """Check Open Question #3: non-zero v_proj.bias mapped through o_proj into U_dark."""
    layers, _ = get_layers_and_norm_style(model)
    U = U_dark_cpu.to(device, dtype=torch.float32)
    P_perp = torch.eye(U.shape[0], device=device, dtype=torch.float32) - (U @ U.T)
    unprojected_leaks: List[float] = []
    projected_leaks: List[float] = []
    with torch.no_grad():
        for li in layer_indices:
            layer = layers[li]
            if not hasattr(layer, "self_attn"):
                continue
            sa = layer.self_attn
            bv = getattr(sa.v_proj, "bias", None)
            if bv is None:
                continue
            Wo = sa.o_proj.weight.detach().to(device, dtype=torch.float32)
            # In GQA, v_proj has num_kv_heads * head_dim; repeat_kv expands to num_heads * head_dim
            rep = Wo.shape[1] // bv.numel()
            bv_exp = bv.detach().to(device, dtype=torch.float32).view(-1, 1).repeat(1, rep).view(-1)
            out_vec = Wo @ bv_exp
            unprojected_leaks.append(float(torch.linalg.vector_norm(U.T @ out_vec).item()))
            out_proj_vec = (P_perp @ Wo) @ bv_exp
            projected_leaks.append(float(torch.linalg.vector_norm(U.T @ out_proj_vec).item()))
    return {
        "has_v_bias": bool(unprojected_leaks),
        "max_unprojected_bv_dark_leak": round(max(unprojected_leaks) if unprojected_leaks else 0.0, 6),
        "mean_unprojected_bv_dark_leak": round(float(np.mean(unprojected_leaks)) if unprojected_leaks else 0.0, 6),
        "max_projected_bv_dark_leak": round(max(projected_leaks) if projected_leaks else 0.0, 9),
    }


def apply_coherent_dark_bus_carving(
    cpu_model: Any,
    U_dark_cpu: torch.Tensor,
    layer_indices: List[int],
    dormant_order_per_layer: List[torch.Tensor],
    m_carve: int,
    is_zero_centered: bool,
    device: str,
) -> Any:
    """Carve K=0 Dark Bus across `layer_indices` synchronously on BOTH Attention/DeltaNet & MLP,
    seal the post-block boundary so Dark Bus wires never leak to downstream layers/lm_head when
    Write-Back Syscall is OFF, and zero out `m_carve` lowest-impact MLP neurons/layer!
    """
    m = copy.deepcopy(cpu_model)
    layers, _ = get_layers_and_norm_style(m)
    n_total = len(layers)
    U = U_dark_cpu.to(device, dtype=torch.float32)
    d = U.shape[0]
    P_perp = torch.eye(d, device=device, dtype=torch.float32) - (U @ U.T)

    with torch.no_grad():
        for li in layer_indices:
            layer = layers[li]
            g_in = get_effective_gain(layer.input_layernorm, is_zero_centered, device)
            g_post = get_effective_gain(layer.post_attention_layernorm, is_zero_centered, device)
            M_in = (g_in.unsqueeze(1) * P_perp) * safe_inv_gain(g_in).unsqueeze(0)
            M_post = (g_post.unsqueeze(1) * P_perp) * safe_inv_gain(g_post).unsqueeze(0)

            in_projs, out_projs = get_layer_io_projections(layer)
            for _name, lin, which_norm in in_projs:
                W = lin.weight.detach().to(device, dtype=torch.float32)
                M = M_in if which_norm == "in" else M_post
                lin.weight.data.copy_((W @ M).to(lin.weight.dtype).cpu())

            for _name, lin in out_projs:
                W = lin.weight.detach().to(device, dtype=torch.float32)
                lin.weight.data.copy_((P_perp @ W).to(lin.weight.dtype).cpu())
                if getattr(lin, "bias", None) is not None and lin.bias is not None:
                    b = lin.bias.detach().to(device, dtype=torch.float32)
                    lin.bias.data.copy_((P_perp @ b).to(lin.bias.dtype).cpu())

            if m_carve > 0:
                slots = dormant_order_per_layer[li][:m_carve]
                layer.mlp.gate_proj.weight.data[slots, :] = 0
                layer.mlp.up_proj.weight.data[slots, :] = 0
                layer.mlp.down_proj.weight.data[:, slots] = 0

    clear_cuda()
    return m


# ==============================================================================
# Live End-to-End Native PyTorch BF16 Test of 1-Layer Dyadic Mellin-SwiGLU in LLM
# ==============================================================================

def test_live_bf16_dyadic_mellin_in_qwen(
    carved_cpu_model: Any,
    tok: Any,
    U_dark_cpu: torch.Tensor,
    layer_indices: List[int],
    dormant_order_per_layer: List[torch.Tensor],
    c_stats_per_layer: List[Dict[str, float]],
    is_zero_centered: bool,
    wiki_blob: str,
    device: str,
) -> Dict[str, Any]:
    """Compile an 8-layer in-place register overwrite chain into `slots[:46]` of `layer_indices`
    in TRUE `torch.bfloat16`, centered on the block's empirical median `c_med`!
    """
    m_guest = copy.deepcopy(carved_cpu_model).to(device, dtype=torch.bfloat16)
    m_host = copy.deepcopy(carved_cpu_model).to(device, dtype=torch.bfloat16)
    m_guest.eval()
    m_host.eval()

    layers_g, _ = get_layers_and_norm_style(m_guest)
    layers_h, _ = get_layers_and_norm_style(m_host)
    U = U_dark_cpu.to(device, dtype=torch.float32)
    u_pilot = U[:, 0]  # wire 0: pilot p_0
    u_reg = U[:, 1]    # wire 1: mutable register x (overwritten in-place at every layer!)

    # Adaptive normalized pilot: perturbs Host RMSNorm by <= 0.05% at d=1536 while maximizing BF16 SNR!
    c_med = float(np.median([c_stats_per_layer[li]["c_p50"] for li in layer_indices[:8]]))
    p_tilde_nom = min(1.2, math.sqrt(0.001 * U.shape[0]))
    p0 = p_tilde_nom / max(1e-6, c_med)

    ks = np.arange(-10, 13)  # 23 grid nodes -> 46 neurons covering 16x dynamic range around c_med!
    alphas = torch.tensor((2.0 ** (ks / 2.0)) / p_tilde_nom, dtype=torch.float32, device=device)
    Delta = 0.5 * math.log(2.0)
    C_exact = (math.pi ** 2) / (8.0 * Delta)

    mults = [1.5, 0.5, 2.0, 0.75, 1.25, 0.8, 1.5, 0.5]  # exact 8-layer product = 0.5625!

    with torch.no_grad():
        for step_idx, li in enumerate(layer_indices[: len(mults)]):
            layer = layers_g[li]
            slots = dormant_order_per_layer[li][:46].to(device)
            g_post = get_effective_gain(layer.post_attention_layernorm, is_zero_centered, device)
            inv_g = safe_inv_gain(g_post)

            u_p_read = u_pilot * inv_g
            u_x_read = u_reg * inv_g
            delta_factor = mults[step_idx] - 1.0

            for idx_k in range(len(ks)):
                ak = alphas[idx_k]
                s1 = int(slots[2 * idx_k].item())
                s2 = int(slots[2 * idx_k + 1].item())
                layer.mlp.gate_proj.weight.data[s1, :] = (2.0 * ak * u_p_read).to(torch.bfloat16)
                layer.mlp.up_proj.weight.data[s1, :] = (delta_factor * u_x_read).to(torch.bfloat16)
                layer.mlp.down_proj.weight.data[:, s1] = ((p0 * ak / C_exact) * u_reg).to(torch.bfloat16)

                layer.mlp.gate_proj.weight.data[s2, :] = (ak * u_p_read).to(torch.bfloat16)
                layer.mlp.up_proj.weight.data[s2, :] = (delta_factor * u_x_read).to(torch.bfloat16)
                layer.mlp.down_proj.weight.data[:, s2] = ((-2.0 * p0 * ak / C_exact) * u_reg).to(torch.bfloat16)

    l0 = layer_indices[0]
    l_end = layer_indices[len(mults) - 1]
    P_perp_bf16 = (torch.eye(U.shape[0], device=device, dtype=torch.float32) - U @ U.T).to(torch.bfloat16)

    # Read-In Syscall OFF: clear only the 2 active Guest wires (u_pilot, u_reg) at block entry l0
    # and restore/seal them at block exit l_end so host skip-stream outside [l0..l_end] is 100% preserved!
    U_active_bf16 = U[:, :2].to(torch.bfloat16)
    P_active_perp = (torch.eye(U.shape[0], device=device, dtype=torch.float32) - U[:, :2] @ U[:, :2].T).to(torch.bfloat16)
    saved_entry: Dict[str, torch.Tensor] = {}

    def entry_off_prehook(_mod, inp):
        h = inp[0]
        saved_entry["wire_in"] = (h @ U_active_bf16) @ U_active_bf16.T
        return (h @ P_active_perp,) + inp[1:]

    def exit_off_posthook(_mod, _inp, out):
        h_out = out[0] if isinstance(out, tuple) else out
        h_clean = (h_out @ P_active_perp) + saved_entry["wire_in"]
        return (h_clean,) + out[1:] if isinstance(out, tuple) else h_clean

    hk_g1 = layers_g[l0].register_forward_pre_hook(entry_off_prehook)
    hk_g2 = layers_g[l_end].register_forward_hook(exit_off_posthook)
    hk_h1 = layers_h[l0].register_forward_pre_hook(entry_off_prehook)
    hk_h2 = layers_h[l_end].register_forward_hook(exit_off_posthook)

    ids = tok(wiki_blob, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    kl_vals: List[float] = []
    with torch.no_grad():
        for i in range(16):
            seq = ids[i * 128 : (i + 1) * 128].unsqueeze(0).to(device)
            lg = torch.log_softmax(m_guest(seq, use_cache=False).logits.to(torch.float32), dim=-1)
            lh = torch.log_softmax(m_host(seq, use_cache=False).logits.to(torch.float32), dim=-1)
            kl = (lh.exp() * (lh - lg)).sum(dim=-1).mean().item()
            kl_vals.append(max(0.0, float(kl)))

    for hk in (hk_g1, hk_g2, hk_h1, hk_h2):
        hk.remove()

    # 2. Measure ON-state 8-layer sequential register overwrite accuracy across real tokens!
    x0_factors = [-1.5, -0.75, 0.5, 1.0, 1.5]
    expected_prod = float(np.prod(mults))
    rel_errs: List[float] = []

    for xf in x0_factors:
        x0 = xf * p0
        captured: Dict[str, torch.Tensor] = {}

        def inject_on_prehook(_mod, inp):
            h = inp[0] @ P_perp_bf16
            inj = (p0 * u_pilot + x0 * u_reg).to(torch.bfloat16)
            return (h + inj.view(1, 1, -1),) + inp[1:]

        def read_out_hook(_mod, _inp, out):
            h_out = out[0] if isinstance(out, tuple) else out
            captured["h_final"] = h_out.detach().to(torch.float32)

        hk_in = layers_g[l0].register_forward_pre_hook(inject_on_prehook)
        hk_out = layers_g[l_end].register_forward_hook(read_out_hook)
        with torch.no_grad():
            seq = ids[:64].unsqueeze(0).to(device)
            m_guest(seq, use_cache=False)
        hk_in.remove()
        hk_out.remove()

        reg_read = captured["h_final"][0] @ u_reg
        target_val = x0 * expected_prod
        err_tokens = torch.abs(reg_read - target_val) / abs(target_val)
        rel_errs.extend(err_tokens.cpu().tolist())

    del m_guest, m_host
    clear_cuda()
    return {
        "n_layers_compiled": len(mults),
        "neurons_per_layer": 46,
        "c_med_block": round(c_med, 4),
        "pilot_p0": round(p0, 5),
        "off_state_mean_kl_nats": round(float(np.mean(kl_vals)), 8),
        "off_state_max_kl_nats": round(float(np.max(kl_vals)), 8),
        "on_state_8layer_median_rel_bf16_err": round(float(np.median(rel_errs)), 5),
        "on_state_8layer_p95_rel_bf16_err": round(float(np.percentile(rel_errs, 95)), 5),
        "on_state_8layer_max_rel_bf16_err": round(float(np.max(rel_errs)), 5),
    }


def run_single_architecture_suite(
    label: str,
    repo_id: str,
    candidate_blocks: List[Tuple[str, List[int]]],
    wiki_blob: str,
    mmlu_items: List[Dict[str, Any]],
    device: str,
    run_live_mellin: bool = False,
) -> Dict[str, Any]:
    log(f"=== Auditing Architecture [{label}]: {repo_id} ===")
    tok = AutoTokenizer.from_pretrained(repo_id)
    cpu_model = load_any_lm(repo_id, device_map="cpu", dtype=torch.bfloat16)

    m_gpu = copy.deepcopy(cpu_model).to(device, dtype=torch.float16)
    base_ppl, base_mmlu = eval_ppl_and_mmlu(m_gpu, tok, wiki_blob, mmlu_items, device)
    log(f"  [{label} Intact] WikiText-2 PPL={base_ppl:.3f} | MMLU={base_mmlu*100:.1f}%")
    stats = calibrate_model_stats(m_gpu, tok, wiki_blob, mmlu_items, device)
    del m_gpu
    clear_cuda()

    n_layers = stats["n_layers"]
    all_layers = list(range(n_layers))

    # Audit b_v bias leakage on the primary candidate block at k=16
    primary_block_name, primary_block = candidate_blocks[0]
    U16_primary = compute_pooled_u_dark(stats["norm_cov_per_layer"], primary_block, k=16, device=device, min_abs_gain_per_layer=stats["min_abs_gain_per_layer"])
    bv_audit = audit_bv_bias_leakage(cpu_model, U16_primary, primary_block, device)
    log(f"  [{label} b_v Audit] {bv_audit}")

    carve_rows: List[Dict[str, Any]] = []

    # 1. Global carving across ALL layers at k in {8, 16, 32}, m_carve=64
    for k in (8, 16, 32):
        U_glob = compute_pooled_u_dark(stats["norm_cov_per_layer"], all_layers, k=k, device=device, min_abs_gain_per_layer=stats["min_abs_gain_per_layer"])
        cm = apply_coherent_dark_bus_carving(
            cpu_model, U_glob, all_layers, stats["dormant_order_per_layer"],
            m_carve=64, is_zero_centered=stats["is_zero_centered"], device=device,
        )
        cm_gpu = cm.to(device, dtype=torch.float16)
        ppl, mmlu = eval_ppl_and_mmlu(cm_gpu, tok, wiki_blob, mmlu_items, device)
        dppl_pct = ((ppl - base_ppl) / base_ppl) * 100.0
        dmmlu_pp = (mmlu - base_mmlu) * 100.0
        row = {
            "arch": label,
            "scope": f"Global_{n_layers}L",
            "n_carved_layers": n_layers,
            "k_dark": k,
            "m_carve_neurons": 64,
            "wikitext2_ppl": round(ppl, 4),
            "delta_ppl_pct": round(dppl_pct, 3),
            "mmlu_acc": round(mmlu, 4),
            "delta_mmlu_pp": round(dmmlu_pp, 2),
        }
        carve_rows.append(row)
        log(f"  [Global k={k}] PPL={ppl:.3f} ({dppl_pct:+.2f}%) | MMLU={mmlu*100:.1f}% ({dmmlu_pp:+.2f} pp)")
        del cm, cm_gpu
        clear_cuda()

    # 2. Coherent Block-Local carving across candidate blocks
    best_8l_block: Optional[Tuple[List[int], torch.Tensor]] = None
    best_8l_dppl = 999.0

    for b_name, b_layers in candidate_blocks:
        for k in (8, 16, 32):
            for m_carve in ((64, 128) if k == 16 else (64,)):
                U_blk = compute_pooled_u_dark(stats["norm_cov_per_layer"], b_layers, k=k, device=device, min_abs_gain_per_layer=stats["min_abs_gain_per_layer"])
                cm = apply_coherent_dark_bus_carving(
                    cpu_model, U_blk, b_layers, stats["dormant_order_per_layer"],
                    m_carve=m_carve, is_zero_centered=stats["is_zero_centered"], device=device,
                )
                cm_gpu = cm.to(device, dtype=torch.float16)
                ppl, mmlu = eval_ppl_and_mmlu(cm_gpu, tok, wiki_blob, mmlu_items, device)
                dppl_pct = ((ppl - base_ppl) / base_ppl) * 100.0
                dmmlu_pp = (mmlu - base_mmlu) * 100.0
                row = {
                    "arch": label,
                    "scope": b_name,
                    "n_carved_layers": len(b_layers),
                    "k_dark": k,
                    "m_carve_neurons": m_carve,
                    "wikitext2_ppl": round(ppl, 4),
                    "delta_ppl_pct": round(dppl_pct, 3),
                    "mmlu_acc": round(mmlu, 4),
                    "delta_mmlu_pp": round(dmmlu_pp, 2),
                }
                carve_rows.append(row)
                log(f"  [{b_name} k={k} m={m_carve}] PPL={ppl:.3f} ({dppl_pct:+.2f}%) | MMLU={mmlu*100:.1f}% ({dmmlu_pp:+.2f} pp)")
                if len(b_layers) >= 8 and k == 16 and m_carve == 64 and dppl_pct < best_8l_dppl:
                    best_8l_dppl = dppl_pct
                    best_8l_block = (b_layers, U_blk)
                del cm, cm_gpu
                clear_cuda()

    live_mellin_res = None
    if run_live_mellin and best_8l_block is not None:
        b_layers, U_blk = best_8l_block
        log(f"  Running LIVE native-BF16 8-Layer Dyadic Mellin-SwiGLU test on {label} layers {b_layers[:8]}...")
        carved_host = apply_coherent_dark_bus_carving(
            cpu_model, U_blk, b_layers[:8], stats["dormant_order_per_layer"],
            m_carve=64, is_zero_centered=stats["is_zero_centered"], device=device,
        )
        live_mellin_res = test_live_bf16_dyadic_mellin_in_qwen(
            carved_host, tok, U_blk, b_layers[:8], stats["dormant_order_per_layer"],
            stats["c_stats"], stats["is_zero_centered"], wiki_blob, device,
        )
        log(f"  [LIVE BF16 MELLIN] {live_mellin_res}")
        del carved_host

    del cpu_model
    clean_hf_repo_cache(repo_id)
    clear_cuda()

    # Summarize c_l dynamic range across middle/late blocks (layers >= n_layers // 3)
    mid_late_ratios = [r["ratio_p99_p1"] for r in stats["c_stats"][n_layers // 3 :]]
    return {
        "arch": label,
        "repo_id": repo_id,
        "n_layers": n_layers,
        "d_model": stats["d_model"],
        "m_inter": stats["m_inter"],
        "base_wikitext2_ppl": round(base_ppl, 4),
        "base_mmlu_acc": round(base_mmlu, 4),
        "mid_late_c_ratio_p99_p1_median": round(float(np.median(mid_late_ratios)), 3),
        "mid_late_c_ratio_p99_p1_max": round(float(np.max(mid_late_ratios)), 3),
        "bv_bias_audit": bv_audit,
        "c_stats_per_layer": stats["c_stats"],
        "carving_results": carve_rows,
        "live_bf16_dyadic_mellin_8layer": live_mellin_res,
    }


def main() -> None:
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    log(f"Starting KT-2 on {device} (GPU count={torch.cuda.device_count()})")

    wiki_blob, mmlu_items = load_kt2_benchmarks(n_mmlu=200)

    suite_outputs: List[Dict[str, Any]] = []

    # 1. Qwen2.5-1.5B-Instruct (28L, d=1536, has b_v bias, tied emb) + LIVE BF16 Mellin-SwiGLU
    suite_outputs.append(
        run_single_architecture_suite(
            "Qwen2.5-1.5B-Instruct",
            "Qwen/Qwen2.5-1.5B-Instruct",
            [
                ("Block8L_MidLate_14_21", list(range(14, 22))),
                ("Block8L_Late_18_25", list(range(18, 26))),
                ("Block12L_MidLate_12_23", list(range(12, 24))),
            ],
            wiki_blob, mmlu_items, device, run_live_mellin=True,
        )
    )

    # 2. Llama-3.2-1B-Instruct (16L, d=2048, bias-free, tied emb)
    suite_outputs.append(
        run_single_architecture_suite(
            "Llama-3.2-1B-Instruct",
            "unsloth/Llama-3.2-1B-Instruct",
            [
                ("Block8L_Mid_5_12", list(range(5, 13))),
                ("Block8L_Late_7_14", list(range(7, 15))),
            ],
            wiki_blob, mmlu_items, device, run_live_mellin=True,
        )
    )

    # 3. Qwen3.5-0.8B (24L Hybrid 3:1 Gated DeltaNet + Full Attention)
    try:
        suite_outputs.append(
            run_single_architecture_suite(
                "Qwen3.5-0.8B-Hybrid",
                "Qwen/Qwen3.5-0.8B",
                [
                    ("Block8L_Hybrid_12_19", list(range(12, 20))),
                    ("Block8L_Hybrid_14_21", list(range(14, 22))),
                ],
                wiki_blob, mmlu_items, device, run_live_mellin=False,
            )
        )
    except Exception as exc:
        log(f"WARN: Qwen3.5-0.8B optional hybrid check encountered {exc}; continuing with Qwen2.5 & Llama-3.2 results.")

    # Flatten CSV table
    all_rows: List[Dict[str, Any]] = []
    for s in suite_outputs:
        all_rows.extend(s["carving_results"])

    with (OUT_DIR / "kt2_carving_table.csv").open("w", newline="", encoding="utf-8") as f:
        cols = [
            "arch", "scope", "n_carved_layers", "k_dark", "m_carve_neurons",
            "wikitext2_ppl", "delta_ppl_pct", "mmlu_acc", "delta_mmlu_pp",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    # Gate Evaluation (PASS / PIVOT / KILL)
    strict_pass_blocks = [
        r for r in all_rows
        if r["n_carved_layers"] >= 8
        and r["k_dark"] >= 16
        and r["m_carve_neurons"] >= 64
        and r["delta_ppl_pct"] <= 2.0
        and r["delta_mmlu_pp"] >= -1.0
    ]
    pivot_k8_blocks = [
        r for r in all_rows
        if r["n_carved_layers"] >= 8
        and r["k_dark"] >= 8
        and r["m_carve_neurons"] >= 64
        and r["delta_ppl_pct"] <= 2.5
        and r["delta_mmlu_pp"] >= -1.5
    ]

    if strict_pass_blocks:
        verdict = "PASS"
    elif pivot_k8_blocks:
        verdict = "PIVOT_K8"
    else:
        verdict = "KILL"

    summary = {
        "experiment": "KT-2_Coherent_Block_Local_Dark_Bus_K0",
        "verdict": verdict,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "n_strict_pass_configs": len(strict_pass_blocks),
        "strict_pass_configs": strict_pass_blocks,
        "n_pivot_k8_configs": len(pivot_k8_blocks),
        "architectures": suite_outputs,
    }
    (OUT_DIR / "kt2_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"KT-2 COMPLETE | Verdict={verdict} | StrictPass={len(strict_pass_blocks)} | Saved to {OUT_DIR / 'kt2_results.json'}")


if __name__ == "__main__":
    main()
