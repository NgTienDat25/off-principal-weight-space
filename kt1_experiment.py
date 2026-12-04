#!/usr/bin/env python3
"""KT-1: Testing the Dark-Space RLVR Equivalence Hypothesis & Spectral Geometry (0-Backprop).

Compares 3 Pure RLVR checkpoints vs. 2 SFT/Distillation checkpoints on real 1.5B backbones:
  - RLVR #1: Qwen/Qwen2.5-1.5B       -> Open-Reasoner-Zero/Open-Reasoner-Zero-1.5B
  - RLVR #2: Qwen/Qwen2.5-1.5B       -> hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo
  - RLVR #3: Qwen/Qwen2.5-Math-1.5B  -> ypwang61/One-Shot-RLVR-Qwen2.5-Math-1.5B-pi1
  - SFT  #1: Qwen/Qwen2.5-Math-1.5B  -> deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
  - SFT  #2: Qwen/Qwen2.5-1.5B       -> Qwen/Qwen2.5-1.5B-Instruct

Includes exact dimension-matched 50%/50% Weight-SVD & Residual-PCA causal splits (zero
dimensionality confound) plus 70%/30% off-principal complement and 20%/30% dark-tail
surgical ablations on HuggingFaceH4/MATH-500 & WikiText-2 PPL.
"""

from __future__ import annotations

import copy
import csv
import gc
import json
import math
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HOME", "/tmp/hf_cache_kt1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs_kt1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LINEAR_MODULES = [
    ("self_attn", "q_proj", "in"),
    ("self_attn", "k_proj", "in"),
    ("self_attn", "v_proj", "in"),
    ("self_attn", "o_proj", "out"),
    ("mlp", "gate_proj", "in"),
    ("mlp", "up_proj", "in"),
    ("mlp", "down_proj", "out"),
]


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_causal_lm(repo_id: str, device_map: str = "cpu", dtype: torch.dtype = torch.float16) -> Any:
    try:
        return AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=dtype, device_map=device_map, low_cpu_mem_usage=True, attn_implementation="sdpa"
        )
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(
            repo_id, torch_dtype=dtype, device_map=device_map, low_cpu_mem_usage=True
        )


def clean_hf_repo_cache(repo_id: str) -> None:
    hub_dir = Path(os.environ["HF_HOME"]) / "hub"
    target = hub_dir / ("models--" + repo_id.replace("/", "--"))
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
        log(f"Cleaned HF disk cache for {repo_id}")


# ==============================================================================
# Robust MATH-500 Answer Extraction & Symbolic/Numeric Equivalence Checker
# ==============================================================================

def extract_last_boxed(text: str) -> Optional[str]:
    if not text:
        return None
    for marker in ("\\boxed{", "\\fbox{"):
        idx = text.rfind(marker)
        if idx != -1:
            start = idx + len(marker)
            depth = 1
            pos = start
            while pos < len(text) and depth > 0:
                if text[pos] == "{":
                    depth += 1
                elif text[pos] == "}":
                    depth -= 1
                pos += 1
            if depth == 0:
                ans = text[start : pos - 1].strip()
                if ans:
                    return ans
    m = re.findall(r"(?:final answer is|answer is)\s*[:$]?\s*([^\n\.]+)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().strip("$")
    nums = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", text[-300:])
    return nums[-1] if nums else None


def normalize_math_str(s: Optional[str]) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    for rm in (
        "\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\$", "$",
        "\\text{", "\\mathrm{", "\\mbox{", "\\mathbf{", "^{\\circ}", "\\circ", "\\%", "%",
    ):
        s = s.replace(rm, "")
    s = re.sub(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\(?:d|t)?frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"(\1)/(\2)", s)
    s = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace(",", "").replace(" ", "")
    while s.endswith("}") and s.count("}") > s.count("{"):
        s = s[:-1]
    return s.strip()


def try_float_eval(expr: str) -> Optional[float]:
    if not expr or len(expr) > 80:
        return None
    clean = expr.replace("^", "**")
    if not re.fullmatch(r"[0-9\.\+\-\*\/\(\)pisqrt]+", clean):
        return None
    clean = clean.replace("sqrt", "math.sqrt").replace("pi", "math.pi")
    try:
        val = float(eval(clean, {"__builtins__": {}}, {"math": math}))
        if math.isfinite(val):
            return val
    except Exception:
        return None
    return None


def check_math_equal(pred_raw: Optional[str], gold_raw: str) -> bool:
    if not pred_raw:
        return False
    p = normalize_math_str(pred_raw)
    g = normalize_math_str(gold_raw)
    if not p:
        return False
    if p == g or p.strip("()") == g.strip("()"):
        return True
    vp = try_float_eval(p)
    vg = try_float_eval(g)
    if vp is not None and vg is not None:
        if abs(vp - vg) <= 1e-4 * max(1.0, abs(vg)):
            return True
    return False


# ==============================================================================
# Dataset Loaders (Stratified MATH-500 & WikiText)
# ==============================================================================

def load_benchmarks(n_math: int = 100) -> Tuple[List[Dict[str, Any]], str]:
    log("Loading HuggingFaceH4/MATH-500 and Salesforce/wikitext...")
    ds_math = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_level: Dict[Any, List[Dict[str, Any]]] = {}
    for row in ds_math:
        lvl = row.get("level", 3)
        by_level.setdefault(lvl, []).append(dict(row))
    rng = np.random.RandomState(2027)
    selected: List[Dict[str, Any]] = []
    levels = sorted(by_level.keys())
    per_lvl = n_math // len(levels)
    rem = n_math % len(levels)
    for idx, lvl in enumerate(levels):
        pool = by_level[lvl]
        take = min(len(pool), per_lvl + (1 if idx < rem else 0))
        chosen_idx = rng.choice(len(pool), size=take, replace=False)
        for ci in sorted(chosen_idx):
            selected.append(pool[ci])

    try:
        ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    except Exception:
        ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")

    wiki_texts = [t.strip() for t in ds_wiki["text"] if len(t.strip()) >= 120]
    full_wiki_blob = "\n\n".join(wiki_texts[:600])
    log(f"Loaded {len(selected)} stratified MATH-500 problems & {len(full_wiki_blob)} chars of WikiText.")
    return selected, full_wiki_blob


# ==============================================================================
# Residual Covariance & Base SVD Extraction
# ==============================================================================

def compute_residual_pca_and_base_svd(
    base_repo: str,
    wiki_blob: str,
    math_items: List[Dict[str, Any]],
    device: str = "cuda:0",
) -> Tuple[Dict[str, torch.Tensor], List[torch.Tensor], List[torch.Tensor], Dict[Tuple[int, str, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    log(f"Loading base model {base_repo} onto {device} for Residual PCA + Weight SVD...")
    tok = AutoTokenizer.from_pretrained(base_repo)
    model = load_causal_lm(base_repo, device_map=device, dtype=torch.float16)
    model.eval()
    n_layers = model.config.num_hidden_layers
    d_model = model.config.hidden_size

    wiki_ids = tok(wiki_blob, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    cal_seqs: List[torch.Tensor] = []
    seq_len = 256
    for i in range(48):
        if (i + 1) * seq_len <= wiki_ids.numel():
            cal_seqs.append(wiki_ids[i * seq_len : (i + 1) * seq_len])
    for i in range(min(48, len(math_items))):
        q_txt = f"Problem: {math_items[i]['problem']}\nSolution: Let us solve this step by step. "
        ids = tok(q_txt, return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"][0]
        cal_seqs.append(ids)

    covs = [torch.zeros((d_model, d_model), dtype=torch.float64, device=device) for _ in range(n_layers)]
    counts = [0 for _ in range(n_layers)]

    hooks = []
    for l_idx in range(n_layers):
        def make_hook(li: int):
            def _hook(_mod, inp, _out):
                h = inp[0].detach().reshape(-1, d_model).to(torch.float64)
                covs[li].add_(h.T @ h)
                counts[li] += h.shape[0]
            return _hook
        hooks.append(model.model.layers[l_idx].register_forward_hook(make_hook(l_idx)))

    with torch.no_grad():
        for seq in cal_seqs:
            model(seq.unsqueeze(0).to(device), use_cache=False)

    for hk in hooks:
        hk.remove()

    Q_res_list: List[torch.Tensor] = []
    eigvals_list: List[torch.Tensor] = []
    for l_idx in range(n_layers):
        Sigma = covs[l_idx] / max(1, counts[l_idx])
        Sigma = 0.5 * (Sigma + Sigma.T)
        evals, evecs = torch.linalg.eigh(Sigma)  # ascending: [0..k-1] is darkest residual subspace!
        Q_res_list.append(evecs.to(torch.float32).cpu())
        eigvals_list.append(evals.to(torch.float32).cpu())
    del covs
    clear_cuda()

    base_sd_cpu: Dict[str, torch.Tensor] = {}
    svd_cache: Dict[Tuple[int, str, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    t_svd = time.time()
    with torch.no_grad():
        for l_idx in range(n_layers):
            layer = model.model.layers[l_idx]
            base_sd_cpu[f"L{l_idx}.in_norm"] = layer.input_layernorm.weight.detach().to(torch.float32).cpu()
            base_sd_cpu[f"L{l_idx}.post_norm"] = layer.post_attention_layernorm.weight.detach().to(torch.float32).cpu()
            for sub, proj, _kind in LINEAR_MODULES:
                W = getattr(getattr(layer, sub), proj).weight.detach()
                key = f"L{l_idx}.{sub}.{proj}"
                base_sd_cpu[key] = W.to(torch.float16).cpu()
                U, S, Vh = torch.linalg.svd(W.to(torch.float32), full_matrices=False)
                svd_cache[(l_idx, sub, proj)] = (
                    U.to(torch.float16).cpu(),
                    S.to(torch.float32).cpu(),
                    Vh.to(torch.float16).cpu(),
                )
    log(f"Computed 28 Residual PCAs + {len(svd_cache)} exact SVDs in {time.time() - t_svd:.1f}s.")
    del model
    clear_cuda()
    return base_sd_cpu, Q_res_list, eigvals_list, svd_cache


def audit_checkpoint_pair(
    pair_name: str,
    category: str,
    base_repo: str,
    tuned_repo: str,
    base_sd_cpu: Dict[str, torch.Tensor],
    Q_res_list: List[torch.Tensor],
    svd_cache: Dict[Tuple[int, str, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: str = "cuda:0",
    keep_cache: bool = False,
) -> Dict[str, Any]:
    log(f"Auditing pair [{pair_name}] ({category}): {base_repo} -> {tuned_repo}")
    model = load_causal_lm(tuned_repo, device_map="cpu", dtype=torch.float16)
    n_layers = model.config.num_hidden_layers
    d_model = model.config.hidden_size
    k20 = int(round(0.20 * d_model))
    k30 = int(round(0.30 * d_model))
    k50 = d_model // 2

    decile_energy_left = np.zeros(10, dtype=np.float64)
    decile_energy_right = np.zeros(10, dtype=np.float64)
    total_dw_sq = 0.0
    bilateral_top30_sq = 0.0
    off_prin70_sq = 0.0
    left_bot50_sq = 0.0
    left_top50_sq = 0.0

    res_out_total_sq = 0.0
    res_out_dark20_sq = 0.0
    res_out_dark30_sq = 0.0
    res_out_dark50_sq = 0.0
    res_out_top20_sq = 0.0

    res_in_total_sq = 0.0
    res_in_dark20_sq = 0.0
    res_in_dark30_sq = 0.0
    res_in_dark50_sq = 0.0

    spec_drift_num = 0.0
    spec_drift_den = 0.0
    subspace_rot_sines: List[float] = []
    subspace_overlaps_30: List[float] = []

    with torch.no_grad():
        for l_idx in range(n_layers):
            layer = model.model.layers[l_idx]
            Q_l = Q_res_list[l_idx].to(device)
            Q_dark20 = Q_l[:, :k20]
            Q_dark30 = Q_l[:, :k30]
            Q_dark50 = Q_l[:, :k50]
            Q_top20 = Q_l[:, d_model - k20 :]

            in_norm = base_sd_cpu[f"L{l_idx}.in_norm"].to(device)
            post_norm = base_sd_cpu[f"L{l_idx}.post_norm"].to(device)

            for sub, proj, kind in LINEAR_MODULES:
                key = f"L{l_idx}.{sub}.{proj}"
                W0 = base_sd_cpu[key].to(device, dtype=torch.float32)
                W1 = getattr(getattr(layer, sub), proj).weight.detach().to(device, dtype=torch.float32)
                dW = W1 - W0
                dw_sq = float((dW * dW).sum().item())
                if dw_sq < 1e-16:
                    continue
                total_dw_sq += dw_sq

                U_cpu, S0_cpu, Vh_cpu = svd_cache[(l_idx, sub, proj)]
                U = U_cpu.to(device, dtype=torch.float32)
                Vh = Vh_cpu.to(device, dtype=torch.float32)
                r = S0_cpu.numel()

                Ut_dW = U.T @ dW
                dW_V = dW @ Vh.T
                proj_left_sq = float((Ut_dW * Ut_dW).sum().item())
                proj_right_sq = float((dW_V * dW_V).sum().item())
                null_left_sq = max(0.0, dw_sq - proj_left_sq)
                null_right_sq = max(0.0, dw_sq - proj_right_sq)

                for dec in range(10):
                    a = (dec * r) // 10
                    b = ((dec + 1) * r) // 10
                    decile_energy_left[dec] += float((Ut_dW[a:b] ** 2).sum().item())
                    decile_energy_right[dec] += float((dW_V[:, a:b] ** 2).sum().item())
                decile_energy_left[9] += null_left_sq
                decile_energy_right[9] += null_right_sq

                r30 = int(round(0.30 * r))
                r50 = r // 2
                core_top30 = U[:, :r30].T @ dW @ Vh[:r30, :].T
                top30_sq = float((core_top30 * core_top30).sum().item())
                bilateral_top30_sq += top30_sq
                off_prin70_sq += max(0.0, dw_sq - top30_sq)

                t50 = float((Ut_dW[:r50] ** 2).sum().item())
                left_top50_sq += t50
                left_bot50_sq += max(0.0, dw_sq - t50)

                if proj in ("o_proj", "down_proj", "q_proj"):
                    U1, S1, _ = torch.linalg.svd(W1, full_matrices=False)
                    S0 = S0_cpu.to(device)
                    spec_drift_num += float(((S1 - S0) ** 2).sum().item())
                    spec_drift_den += float((S0 ** 2).sum().item())
                    k_rot = min(64, r)
                    cos_angles = torch.linalg.svdvals(U[:, :k_rot].T @ U1[:, :k_rot]).clamp(0.0, 1.0)
                    sin_rms = float(torch.sqrt(1.0 - (cos_angles ** 2).mean()).item())
                    subspace_rot_sines.append(sin_rms)

                if kind == "out":
                    res_out_total_sq += dw_sq
                    res_out_dark20_sq += float(((Q_dark20.T @ dW) ** 2).sum().item())
                    res_out_dark30_sq += float(((Q_dark30.T @ dW) ** 2).sum().item())
                    res_out_dark50_sq += float(((Q_dark50.T @ dW) ** 2).sum().item())
                    res_out_top20_sq += float(((Q_top20.T @ dW) ** 2).sum().item())
                    if r == d_model:
                        U_tail30 = U[:, d_model - k30 :]
                        ov = float(((Q_dark30.T @ U_tail30) ** 2).sum().item()) / float(k30)
                        subspace_overlaps_30.append(ov)
                else:
                    gamma = in_norm if sub == "self_attn" else post_norm
                    dW_eff = dW * gamma.unsqueeze(0)
                    eff_sq = float((dW_eff * dW_eff).sum().item())
                    res_in_total_sq += eff_sq
                    res_in_dark20_sq += float(((dW_eff @ Q_dark20) ** 2).sum().item())
                    res_in_dark30_sq += float(((dW_eff @ Q_dark30) ** 2).sum().item())
                    res_in_dark50_sq += float(((dW_eff @ Q_dark50) ** 2).sum().item())

    del model
    clear_cuda()
    if not keep_cache:
        clean_hf_repo_cache(tuned_repo)

    eps = 1e-16
    res = {
        "pair_name": pair_name,
        "category": category,
        "base_repo": base_repo,
        "tuned_repo": tuned_repo,
        "total_dw_frob_norm": math.sqrt(total_dw_sq),
        "off_principal_70_frac": off_prin70_sq / (total_dw_sq + eps),
        "bilateral_top30_prin_frac": bilateral_top30_sq / (total_dw_sq + eps),
        "equal50_left_bot50_frac": left_bot50_sq / (total_dw_sq + eps),
        "equal50_left_top50_frac": left_top50_sq / (total_dw_sq + eps),
        "decile_left_fracs": [round(float(x / (total_dw_sq + eps)), 5) for x in decile_energy_left],
        "decile_right_fracs": [round(float(x / (total_dw_sq + eps)), 5) for x in decile_energy_right],
        "spectral_drift_rel_frob": math.sqrt(spec_drift_num / (spec_drift_den + eps)),
        "top64_subspace_rot_rms_sin": float(np.mean(subspace_rot_sines)) if subspace_rot_sines else 0.0,
        "res_out_dark20_frac": res_out_dark20_sq / (res_out_total_sq + eps),
        "res_out_dark30_frac": res_out_dark30_sq / (res_out_total_sq + eps),
        "res_out_dark50_frac": res_out_dark50_sq / (res_out_total_sq + eps),
        "res_out_top20_frac": res_out_top20_sq / (res_out_total_sq + eps),
        "res_in_dark20_frac": res_in_dark20_sq / (res_in_total_sq + eps),
        "res_in_dark30_frac": res_in_dark30_sq / (res_in_total_sq + eps),
        "res_in_dark50_frac": res_in_dark50_sq / (res_in_total_sq + eps),
        "weight_tail30_vs_res_dark30_overlap": float(np.mean(subspace_overlaps_30)) if subspace_overlaps_30 else 0.0,
    }
    log(
        f"  -> [{pair_name}] ||dW||_F={res['total_dw_frob_norm']:.2f} | "
        f"Bot50={res['equal50_left_bot50_frac']*100:.2f}% | OffPrin70={res['off_principal_70_frac']*100:.2f}% | "
        f"SpecDrift={res['spectral_drift_rel_frob']*100:.3f}% | ResDark50(out)={res['res_out_dark50_frac']*100:.2f}%"
    )
    return res


# ==============================================================================
# Causal Subspace Surgery & Dual-GPU Fast Batched MATH-500 + WikiText-2 Evaluator
# ==============================================================================

def eval_wikitext_ppl(model: Any, tok: Any, wiki_blob: str, device: str, n_seqs: int = 48, seq_len: int = 512) -> float:
    ids = tok(wiki_blob, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_avail = min(n_seqs, ids.numel() // seq_len)
    chunks = ids[: n_avail * seq_len].view(n_avail, seq_len)
    total_nll = 0.0
    total_toks = 0
    bs = 8
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for i in range(0, n_avail, bs):
            batch = chunks[i : i + bs].to(device)
            logits = model(batch, use_cache=False).logits[:, :-1, :].contiguous()
            targets = batch[:, 1:].contiguous()
            nll = loss_fn(logits.view(-1, logits.size(-1)).to(torch.float32), targets.view(-1))
            total_nll += float(nll.item())
            total_toks += int(targets.numel())
    return math.exp(min(20.0, total_nll / max(1, total_toks)))


def format_math_prompt(tok: Any, problem: str, is_base: bool = False) -> str:
    user_msg = f"{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    if not is_base and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return f"Problem:\n{user_msg}\n\nSolution:\n"


def _eval_math_shard(
    model: Any,
    tok: Any,
    shard_items: List[Dict[str, Any]],
    device: str,
    is_base: bool,
    max_new_tokens: int,
    batch_size: int,
) -> Tuple[int, int]:
    tok_local = copy.deepcopy(tok)
    tok_local.padding_side = "left"
    if tok_local.pad_token_id is None:
        tok_local.pad_token_id = tok_local.eos_token_id

    if hasattr(model, "generation_config"):
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, len(shard_items), batch_size):
            batch_items = shard_items[i : i + batch_size]
            prompts = [format_math_prompt(tok_local, it["problem"], is_base=is_base) for it in batch_items]
            enc = tok_local(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok_local.pad_token_id,
                eos_token_id=tok_local.eos_token_id,
                use_cache=True,
            )
            for j, it in enumerate(batch_items):
                out_txt = tok_local.decode(gen[j, in_len:], skip_special_tokens=True)
                pred = extract_last_boxed(out_txt)
                if check_math_equal(pred, it["answer"]):
                    correct += 1
                total += 1
    return correct, total


def evaluate_model_condition(
    cond_name: str,
    cpu_model: Any,
    tok: Any,
    math_items: List[Dict[str, Any]],
    wiki_blob: str,
    devices: List[str],
    is_base: bool = False,
    max_new_tokens: int = 1152,
    batch_size: int = 25,
) -> Dict[str, Any]:
    t0 = time.time()
    m0 = copy.deepcopy(cpu_model).to(devices[0], dtype=torch.float16)
    m0.eval()
    ppl = eval_wikitext_ppl(m0, tok, wiki_blob, devices[0])

    if len(devices) >= 2:
        m1 = copy.deepcopy(cpu_model).to(devices[1], dtype=torch.float16)
        m1.eval()
        mid = len(math_items) // 2
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_eval_math_shard, m0, tok, math_items[:mid], devices[0], is_base, max_new_tokens, batch_size)
            f1 = ex.submit(_eval_math_shard, m1, tok, math_items[mid:], devices[1], is_base, max_new_tokens, batch_size)
            c0, t0_n = f0.result()
            c1, t1_n = f1.result()
        correct, total = c0 + c1, t0_n + t1_n
        del m1
    else:
        correct, total = _eval_math_shard(m0, tok, math_items, devices[0], is_base, max_new_tokens, batch_size)

    del m0
    clear_cuda()
    acc = correct / max(1, total)
    dt = time.time() - t0
    log(f"  [EVAL {cond_name}] MATH-500: {correct}/{total} ({acc*100:.1f}%) | WikiText-2 PPL: {ppl:.3f} | {dt:.1f}s")
    return {
        "condition": cond_name,
        "math500_correct": correct,
        "math500_total": total,
        "math500_acc": round(acc, 4),
        "wikitext2_ppl": round(ppl, 4),
        "elapsed_sec": round(dt, 1),
    }


def apply_subspace_surgery_to_cpu_model(
    tuned_cpu_model: Any,
    base_sd_cpu: Dict[str, torch.Tensor],
    svd_cache: Dict[Tuple[int, str, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    Q_res_list: List[torch.Tensor],
    mode: str,
    device: str = "cuda:0",
) -> Any:
    """Modes:
      - "zero_dw":            W = W0
      - "svd_off50":          Equal-dimension bottom-50% singular subspace of W0 (zero dimensionality confound!)
      - "svd_top50":          Equal-dimension top-50% singular subspace of W0 (exact 50/50 complement!)
      - "res_dark50_patch":   Equal-dimension bottom-50% Residual-PCA subspace projection of dW!
      - "res_prin50_patch":   Equal-dimension top-50% Residual-PCA subspace projection of dW!
      - "ablate_res_dark20":  Carve out bottom-20% Residual-PCA subspace on layers 12..25 (Gamma-absorbed)
    """
    m = copy.deepcopy(tuned_cpu_model)
    n_layers = m.config.num_hidden_layers
    d_model = m.config.hidden_size
    k20 = int(round(0.20 * d_model))
    k50 = d_model // 2

    with torch.no_grad():
        for l_idx in range(n_layers):
            layer = m.model.layers[l_idx]
            Q_l = Q_res_list[l_idx].to(device, dtype=torch.float32)

            if mode == "ablate_res_dark20":
                if not (12 <= l_idx <= 25):
                    continue
                U_dark = Q_l[:, :k20]
                P_perp = torch.eye(d_model, device=device, dtype=torch.float32) - (U_dark @ U_dark.T)
                in_g = layer.input_layernorm.weight.detach().to(device, dtype=torch.float32)
                post_g = layer.post_attention_layernorm.weight.detach().to(device, dtype=torch.float32)
                M_in_attn = (in_g.unsqueeze(1) * P_perp) / (in_g.unsqueeze(0) + 1e-12)
                M_in_mlp = (post_g.unsqueeze(1) * P_perp) / (post_g.unsqueeze(0) + 1e-12)

                for sub, proj, kind in LINEAR_MODULES:
                    lin = getattr(getattr(layer, sub), proj)
                    W = lin.weight.detach().to(device, dtype=torch.float32)
                    if kind == "in":
                        M_in = M_in_attn if sub == "self_attn" else M_in_mlp
                        W_new = W @ M_in
                    else:
                        W_new = P_perp @ W
                        if getattr(lin, "bias", None) is not None and lin.bias is not None:
                            lin.bias.data.copy_((P_perp @ lin.bias.detach().to(device, dtype=torch.float32)).to(lin.bias.dtype).cpu())
                    lin.weight.data.copy_(W_new.to(lin.weight.dtype).cpu())
                continue

            Q_dark50 = Q_l[:, :k50]
            Q_prin50 = Q_l[:, k50:]
            P_res_dark50 = Q_dark50 @ Q_dark50.T
            P_res_prin50 = Q_prin50 @ Q_prin50.T
            in_g = base_sd_cpu[f"L{l_idx}.in_norm"].to(device, dtype=torch.float32)
            post_g = base_sd_cpu[f"L{l_idx}.post_norm"].to(device, dtype=torch.float32)

            for sub, proj, kind in LINEAR_MODULES:
                key = f"L{l_idx}.{sub}.{proj}"
                lin = getattr(getattr(layer, sub), proj)
                W0 = base_sd_cpu[key].to(device, dtype=torch.float32)
                if mode == "zero_dw":
                    lin.weight.data.copy_(W0.to(lin.weight.dtype).cpu())
                    continue
                W1 = lin.weight.detach().to(device, dtype=torch.float32)
                dW = W1 - W0

                if mode in ("svd_off50", "svd_top50"):
                    U_cpu, S0_cpu, Vh_cpu = svd_cache[(l_idx, sub, proj)]
                    r = S0_cpu.numel()
                    r50 = r // 2
                    if kind == "out":
                        # Project in residual/output space (or input singular space V for 'in' modules)
                        U_top = U_cpu[:, :r50].to(device, dtype=torch.float32)
                        dW_top = U_top @ (U_top.T @ dW)
                    else:
                        Vh_top = Vh_cpu[:r50, :].to(device, dtype=torch.float32)
                        dW_top = (dW @ Vh_top.T) @ Vh_top
                    W_new = W0 + (dW_top if mode == "svd_top50" else (dW - dW_top))
                elif mode in ("res_dark50_patch", "res_prin50_patch"):
                    P_sel = P_res_dark50 if mode == "res_dark50_patch" else P_res_prin50
                    if kind == "out":
                        W_new = W0 + (P_sel @ dW)
                    else:
                        g = in_g if sub == "self_attn" else post_g
                        M_sel = (g.unsqueeze(1) * P_sel) / (g.unsqueeze(0) + 1e-12)
                        W_new = W0 + (dW @ M_sel)
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                lin.weight.data.copy_(W_new.to(lin.weight.dtype).cpu())

    clear_cuda()
    return m


def main() -> None:
    t_start = time.time()
    n_gpus = torch.cuda.device_count()
    devices = [f"cuda:{i}" for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]
    log(f"Starting KT-1 on {n_gpus} GPU(s): {devices}")
    for i in range(n_gpus):
        log(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB)")

    math_items, wiki_blob = load_benchmarks(n_math=100)

    # ------------------------------------------------------------------
    # PART A: Spectral & Residual-PCA Anatomy across 5 Real 1.5B Pairs
    # ------------------------------------------------------------------
    spectral_rows: List[Dict[str, Any]] = []

    base1_sd, base1_Q, _base1_eigs, base1_svd = compute_residual_pca_and_base_svd(
        "Qwen/Qwen2.5-1.5B", wiki_blob, math_items, device=devices[0]
    )
    spectral_rows.append(
        audit_checkpoint_pair(
            "ORZ-1.5B (RLVR)", "RLVR", "Qwen/Qwen2.5-1.5B",
            "Open-Reasoner-Zero/Open-Reasoner-Zero-1.5B",
            base1_sd, base1_Q, base1_svd, device=devices[0], keep_cache=True,
        )
    )
    spectral_rows.append(
        audit_checkpoint_pair(
            "SimpleRL-Zoo-1.5B (RLVR)", "RLVR", "Qwen/Qwen2.5-1.5B",
            "hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo",
            base1_sd, base1_Q, base1_svd, device=devices[0], keep_cache=False,
        )
    )
    spectral_rows.append(
        audit_checkpoint_pair(
            "Qwen2.5-1.5B-Instruct (SFT+DPO)", "SFT", "Qwen/Qwen2.5-1.5B",
            "Qwen/Qwen2.5-1.5B-Instruct",
            base1_sd, base1_Q, base1_svd, device=devices[0], keep_cache=False,
        )
    )

    base2_sd, base2_Q, _base2_eigs, base2_svd = compute_residual_pca_and_base_svd(
        "Qwen/Qwen2.5-Math-1.5B", wiki_blob, math_items, device=devices[0]
    )
    spectral_rows.append(
        audit_checkpoint_pair(
            "One-Shot-RLVR-1.5B (RLVR)", "RLVR", "Qwen/Qwen2.5-Math-1.5B",
            "ypwang61/One-Shot-RLVR-Qwen2.5-Math-1.5B-pi1",
            base2_sd, base2_Q, base2_svd, device=devices[0], keep_cache=False,
        )
    )
    spectral_rows.append(
        audit_checkpoint_pair(
            "DeepSeek-R1-Distill-1.5B (SFT-Distill)", "SFT", "Qwen/Qwen2.5-Math-1.5B",
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
            base2_sd, base2_Q, base2_svd, device=devices[0], keep_cache=True,
        )
    )

    with (OUT_DIR / "kt1_spectral_table.csv").open("w", newline="", encoding="utf-8") as f:
        cols = [
            "pair_name", "category", "total_dw_frob_norm", "equal50_left_bot50_frac",
            "equal50_left_top50_frac", "off_principal_70_frac", "bilateral_top30_prin_frac",
            "spectral_drift_rel_frob", "top64_subspace_rot_rms_sin", "res_out_dark20_frac",
            "res_out_dark30_frac", "res_out_dark50_frac", "res_in_dark30_frac",
            "weight_tail30_vs_res_dark30_overlap",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in spectral_rows:
            w.writerow({k: r[k] for k in cols})

    # ------------------------------------------------------------------
    # PART B: Causal Functional Interventions on MATH-500 & WikiText-2
    # ------------------------------------------------------------------
    causal_rows: List[Dict[str, Any]] = []

    log("Running Causal Evaluations on Base Qwen2.5-1.5B & ORZ-1.5B (Pure RLVR)...")
    tok_base1 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
    m_base1 = load_causal_lm("Qwen/Qwen2.5-1.5B", device_map="cpu", dtype=torch.float16)
    causal_rows.append(evaluate_model_condition("Base_Qwen2.5_1.5B_Intact", m_base1, tok_base1, math_items, wiki_blob, devices, is_base=True, max_new_tokens=768))
    causal_rows.append(evaluate_model_condition("Base_Qwen2.5_1.5B_AblateDarkRes20", apply_subspace_surgery_to_cpu_model(m_base1, base1_sd, base1_svd, base1_Q, "ablate_res_dark20", device=devices[0]), tok_base1, math_items, wiki_blob, devices, is_base=True, max_new_tokens=768))
    del m_base1
    clean_hf_repo_cache("Qwen/Qwen2.5-1.5B")

    tok_orz = AutoTokenizer.from_pretrained("Open-Reasoner-Zero/Open-Reasoner-Zero-1.5B")
    m_orz = load_causal_lm("Open-Reasoner-Zero/Open-Reasoner-Zero-1.5B", device_map="cpu", dtype=torch.float16)
    for cname, mode in [
        ("ORZ_RLVR_ZeroDW_BaseInternal", "zero_dw"),
        ("ORZ_RLVR_Full", None),
        ("ORZ_RLVR_SVD_Off50", "svd_off50"),
        ("ORZ_RLVR_SVD_Top50", "svd_top50"),
        ("ORZ_RLVR_ResPCA_Dark50", "res_dark50_patch"),
        ("ORZ_RLVR_ResPCA_Prin50", "res_prin50_patch"),
        ("ORZ_RLVR_AblateDarkRes20", "ablate_res_dark20"),
    ]:
        cm = m_orz if mode is None else apply_subspace_surgery_to_cpu_model(m_orz, base1_sd, base1_svd, base1_Q, mode, device=devices[0])
        causal_rows.append(evaluate_model_condition(cname, cm, tok_orz, math_items, wiki_blob, devices, max_new_tokens=1152))
        if mode is not None:
            del cm
    del m_orz, base1_sd, base1_svd, base1_Q
    clean_hf_repo_cache("Open-Reasoner-Zero/Open-Reasoner-Zero-1.5B")
    clean_hf_repo_cache("Qwen/Qwen2.5-Math-1.5B")
    clear_cuda()

    log("Running Causal Evaluations on DeepSeek-R1-Distill-Qwen-1.5B (SFT Distillation Control)...")
    tok_sft = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    m_sft = load_causal_lm("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", device_map="cpu", dtype=torch.float16)
    for cname, mode in [
        ("R1Distill_SFT_ZeroDW_BaseInternal", "zero_dw"),
        ("R1Distill_SFT_Full", None),
        ("R1Distill_SFT_SVD_Off50", "svd_off50"),
        ("R1Distill_SFT_SVD_Top50", "svd_top50"),
        ("R1Distill_SFT_ResPCA_Dark50", "res_dark50_patch"),
        ("R1Distill_SFT_ResPCA_Prin50", "res_prin50_patch"),
        ("R1Distill_SFT_AblateDarkRes20", "ablate_res_dark20"),
    ]:
        cm = m_sft if mode is None else apply_subspace_surgery_to_cpu_model(m_sft, base2_sd, base2_svd, base2_Q, mode, device=devices[0])
        causal_rows.append(evaluate_model_condition(cname, cm, tok_sft, math_items, wiki_blob, devices, max_new_tokens=1280))
        if mode is not None:
            del cm
    del m_sft
    clean_hf_repo_cache("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    clear_cuda()

    with (OUT_DIR / "kt1_causal_eval.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["condition", "math500_correct", "math500_total", "math500_acc", "wikitext2_ppl", "elapsed_sec"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in causal_rows:
            w.writerow(r)

    # ------------------------------------------------------------------
    # Automatic Gate Evaluation (PASS / PIVOT / KILL)
    # ------------------------------------------------------------------
    by_c = {r["condition"]: r for r in causal_rows}
    orz_full_gain = by_c["ORZ_RLVR_Full"]["math500_acc"] - by_c["ORZ_RLVR_ZeroDW_BaseInternal"]["math500_acc"]
    orz_svd_off50_ret = (by_c["ORZ_RLVR_SVD_Off50"]["math500_acc"] - by_c["ORZ_RLVR_ZeroDW_BaseInternal"]["math500_acc"]) / max(1e-4, orz_full_gain)
    orz_svd_top50_ret = (by_c["ORZ_RLVR_SVD_Top50"]["math500_acc"] - by_c["ORZ_RLVR_ZeroDW_BaseInternal"]["math500_acc"]) / max(1e-4, orz_full_gain)
    orz_res_dark50_ret = (by_c["ORZ_RLVR_ResPCA_Dark50"]["math500_acc"] - by_c["ORZ_RLVR_ZeroDW_BaseInternal"]["math500_acc"]) / max(1e-4, orz_full_gain)

    sft_full_gain = by_c["R1Distill_SFT_Full"]["math500_acc"] - by_c["R1Distill_SFT_ZeroDW_BaseInternal"]["math500_acc"]
    sft_svd_off50_ret = (by_c["R1Distill_SFT_SVD_Off50"]["math500_acc"] - by_c["R1Distill_SFT_ZeroDW_BaseInternal"]["math500_acc"]) / max(1e-4, sft_full_gain)
    sft_svd_top50_ret = (by_c["R1Distill_SFT_SVD_Top50"]["math500_acc"] - by_c["R1Distill_SFT_ZeroDW_BaseInternal"]["math500_acc"]) / max(1e-4, sft_full_gain)
    sft_res_dark50_ret = (by_c["R1Distill_SFT_ResPCA_Dark50"]["math500_acc"] - by_c["R1Distill_SFT_ZeroDW_BaseInternal"]["math500_acc"]) / max(1e-4, sft_full_gain)

    orz_dark20_drop_pp = (by_c["ORZ_RLVR_Full"]["math500_acc"] - by_c["ORZ_RLVR_AblateDarkRes20"]["math500_acc"]) * 100.0
    orz_dark20_ppl_pct = (
        (by_c["ORZ_RLVR_AblateDarkRes20"]["wikitext2_ppl"] - by_c["ORZ_RLVR_Full"]["wikitext2_ppl"])
        / max(1e-6, by_c["ORZ_RLVR_Full"]["wikitext2_ppl"])
    ) * 100.0

    rlvr_drifts = [r["spectral_drift_rel_frob"] for r in spectral_rows if r["category"] == "RLVR"]
    sft_drifts = [r["spectral_drift_rel_frob"] for r in spectral_rows if r["category"] == "SFT"]
    sft_to_rlvr_drift_ratio = float(np.mean(sft_drifts) / max(1e-8, np.mean(rlvr_drifts)))

    rlvr_bot50 = float(np.mean([r["equal50_left_bot50_frac"] for r in spectral_rows if r["category"] == "RLVR"]))
    sft_bot50 = float(np.mean([r["equal50_left_bot50_frac"] for r in spectral_rows if r["category"] == "SFT"]))

    pass_criterion_1 = (
        (orz_svd_off50_ret >= 2.0 * max(0.01, sft_svd_off50_ret))
        or (orz_res_dark50_ret >= 2.0 * max(0.01, sft_res_dark50_ret))
        or (sft_to_rlvr_drift_ratio >= 2.0 and orz_svd_off50_ret > sft_svd_off50_ret)
    )
    pass_criterion_2 = (orz_dark20_drop_pp >= 15.0) and (abs(orz_dark20_ppl_pct) < 5.0)

    if pass_criterion_1 or pass_criterion_2:
        verdict = "PASS"
    elif orz_svd_off50_ret > orz_svd_top50_ret or sft_to_rlvr_drift_ratio >= 1.5:
        verdict = "PIVOT_SPECTRAL_BAND"
    else:
        verdict = "KILL"

    summary = {
        "experiment": "KT-1_Dark_Space_RLVR_Equivalence",
        "verdict": verdict,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        "headline_metrics": {
            "sft_to_rlvr_spectral_drift_ratio": round(sft_to_rlvr_drift_ratio, 3),
            "rlvr_mean_bot50_energy_frac": round(rlvr_bot50, 4),
            "sft_mean_bot50_energy_frac": round(sft_bot50, 4),
            "orz_rlvr_full_gain": round(orz_full_gain, 4),
            "orz_rlvr_svd_off50_retention": round(orz_svd_off50_ret, 4),
            "orz_rlvr_svd_top50_retention": round(orz_svd_top50_ret, 4),
            "orz_rlvr_res_dark50_retention": round(orz_res_dark50_ret, 4),
            "sft_distill_full_gain": round(sft_full_gain, 4),
            "sft_distill_svd_off50_retention": round(sft_svd_off50_ret, 4),
            "sft_distill_svd_top50_retention": round(sft_svd_top50_ret, 4),
            "sft_distill_res_dark50_retention": round(sft_res_dark50_ret, 4),
            "orz_ablate_dark_res20_drop_pp": round(orz_dark20_drop_pp, 2),
            "orz_ablate_dark_res20_ppl_change_pct": round(orz_dark20_ppl_pct, 2),
        },
        "spectral_anatomy": spectral_rows,
        "causal_evaluations": causal_rows,
    }
    (OUT_DIR / "kt1_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"KT-1 COMPLETE | Verdict={verdict} | Saved to {OUT_DIR / 'kt1_results.json'}")


if __name__ == "__main__":
    main()
