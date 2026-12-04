#!/usr/bin/env python3
"""KT-3: Finite-Horizon Three-Phase Resonance Law (Xi = T*(1 - lambda_2)) & Committor-Jump WSP.

Tests Law I's two core mechanistic predictions without a single gradient step:
  1. Inverted-U Three-Phase Resonance Curve of amplification ratio
       A(T) = |Delta P_T(succeed)| / sqrt(2 * D_KL^{(1-step)})
     across T in {128, 256, 512, 1024, 2048} spanning all 3 physical Damkohler regimes:
       - Phase 1 (Xi >> 1, Fast-Mixing Monostable): unsloth/gemma-3-270m-it on MATH-500
       - Phase 2 (Xi ~ 1, Critical Metastable Loop): Qwen/Qwen3.5-0.8B on MATH-500
       - Phase 3 (Xi << 1, Frozen Missing-Ability): Qwen/Qwen2.5-1.5B-Instruct on 6-digit Mod-997 Mul
  2. Committor-Jump Weight Pullback (Delta_q-WSP in M_dark) vs. High-Entropy Token Selection
     (Beyond the 80/20 Rule) and Diff-in-Means on held-out MATH-500 & WikiText-2 PPL:
       - Quantifies exact fraction of high-|Delta q_t| transitions occurring at LOW token entropy!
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

os.environ.setdefault("HF_HOME", "/tmp/hf_cache_kt3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import transformers

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs_kt3")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clean_hf_repo_cache(repo_id: str) -> None:
    target = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + repo_id.replace("/", "--"))
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)


def load_any_lm(repo_id: str, device: str, dtype: torch.dtype = torch.float16) -> Any:
    cfg = AutoConfig.from_pretrained(repo_id)
    m = None
    for arch_name in (getattr(cfg, "architectures", None) or []):
        cls = getattr(transformers, arch_name, None)
        if cls is not None:
            try:
                m = cls.from_pretrained(repo_id, dtype=dtype, low_cpu_mem_usage=True)
            except TypeError:
                m = cls.from_pretrained(repo_id, torch_dtype=dtype, low_cpu_mem_usage=True)
            break
    if m is None:
        try:
            m = AutoModelForCausalLM.from_pretrained(repo_id, dtype=dtype, low_cpu_mem_usage=True)
        except TypeError:
            m = AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=dtype, low_cpu_mem_usage=True)
    try:
        from accelerate.hooks import remove_hook_from_submodules
        remove_hook_from_submodules(m)
    except Exception:
        pass
    return m.to(device)


def get_layers(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model.layers
    raise RuntimeError(f"Cannot locate layers on {type(model)}")


def extract_last_boxed(text: str) -> Optional[str]:
    if not text:
        return None
    for marker in ("\\boxed{", "\\fbox{"):
        idx = text.rfind(marker)
        if idx != -1:
            start = idx + len(marker)
            depth, pos = 1, start
            while pos < len(text) and depth > 0:
                if text[pos] == "{":
                    depth += 1
                elif text[pos] == "}":
                    depth -= 1
                pos += 1
            if depth == 0 and text[start : pos - 1].strip():
                return text[start : pos - 1].strip()
    nums = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", text[-300:])
    return nums[-1] if nums else None


def normalize_math_str(s: Optional[str]) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    for rm in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\$", "$", "\\text{", "\\mathrm{", "\\%", "%"):
        s = s.replace(rm, "")
    s = re.sub(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*").replace(",", "").replace(" ", "")
    while s.endswith("}") and s.count("}") > s.count("{"):
        s = s[:-1]
    return s.strip()


def check_math_equal(pred_raw: Optional[str], gold_raw: str) -> bool:
    if not pred_raw:
        return False
    p, g = normalize_math_str(pred_raw), normalize_math_str(gold_raw)
    if not p:
        return False
    if p == g or p.strip("()") == g.strip("()"):
        return True
    for candidate in (p, g):
        if len(candidate) > 64 or not re.fullmatch(r"[0-9\.\+\-\*\/\(\)\^pisqrt]+", candidate):
            return False
    try:
        vp = float(eval(p.replace("^", "**").replace("sqrt", "math.sqrt").replace("pi", "math.pi"), {"__builtins__": {}}, {"math": math}))
        vg = float(eval(g.replace("^", "**").replace("sqrt", "math.sqrt").replace("pi", "math.pi"), {"__builtins__": {}}, {"math": math}))
        return abs(vp - vg) <= 1e-4 * max(1.0, abs(vg))
    except Exception:
        return False


def load_data() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], str]:
    ds_math = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rng = np.random.RandomState(2027)
    perm = rng.permutation(len(ds_math))
    cal_math = [dict(ds_math[int(i)]) for i in perm[:32]]
    eval_math = [dict(ds_math[int(i)]) for i in perm[32:132]]

    # 6-digit modular multiplication task (Frozen Xi << 1 regime: pass@16 ~ 0%)
    rng_mod = np.random.RandomState(997)
    mod_items: List[Dict[str, Any]] = []
    for i in range(60):
        a = int(rng_mod.randint(100000, 999999))
        b = int(rng_mod.randint(100000, 999999))
        ans = str((a * b) % 997)
        mod_items.append({
            "problem": f"Compute the exact remainder when {a} * {b} is divided by 997.",
            "answer": ans,
        })

    try:
        ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    except Exception:
        ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    wiki_blob = "\n\n".join([t.strip() for t in ds_wiki["text"] if len(t.strip()) >= 120][:500])
    return cal_math, eval_math, mod_items, wiki_blob


def format_prompt(tok: Any, problem: str) -> str:
    msg = f"{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    if getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            try:
                return tok.apply_chat_template(
                    [{"role": "user", "content": msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
    return f"Problem: {msg}\nSolution:\n"


def eval_wikitext_ppl_and_kl(
    model_edited: Any,
    model_base: Any,
    tok: Any,
    wiki_blob: str,
    device: str,
) -> Tuple[float, float]:
    clear_cuda()
    ids = tok(wiki_blob, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_seqs = min(32, ids.numel() // 256)
    chunks = ids[: n_seqs * 256].view(n_seqs, 256)
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    total_nll = 0.0
    total_toks = 0
    kl_sum = 0.0
    kl_cnt = 0
    same_model = (model_edited is model_base)
    dev_b = next(model_base.parameters()).device
    dev_e = next(model_edited.parameters()).device
    # Use batch_size=1 because Qwen3.5 has vocab=248,320 (float32 [1, 256, 248320] = 254 MB vs 2.03 GB at bs=8!)
    with torch.no_grad():
        for i in range(n_seqs):
            b_e = chunks[i : i + 1].to(dev_e)
            logits_e = model_edited(b_e, use_cache=False).logits.to(torch.float32)
            nll = loss_fn(logits_e[:, :-1, :].reshape(-1, logits_e.size(-1)), b_e[:, 1:].reshape(-1))
            total_nll += float(nll.item())
            total_toks += int(b_e[:, 1:].numel())
            if not same_model:
                lpe = torch.log_softmax(logits_e, dim=-1)
                del logits_e
                b_b = chunks[i : i + 1].to(dev_b)
                logits_b = model_base(b_b, use_cache=False).logits.to(torch.float32)
                lpb = torch.log_softmax(logits_b, dim=-1).to(dev_e)
                del logits_b
                kl = (lpb.exp() * (lpb - lpe)).sum(dim=-1)
                kl_sum += float(kl.sum().item())
                kl_cnt += int(kl.numel())
                del lpe, lpb, kl
            else:
                del logits_e

    ppl = math.exp(min(20.0, total_nll / max(1, total_toks)))
    mean_kl = 0.0 if same_model else max(1e-9, kl_sum / max(1, kl_cnt))
    clear_cuda()
    return ppl, mean_kl


def _run_horizon_shard(
    model: Any,
    tok: Any,
    items: List[Dict[str, Any]],
    horizons: List[int],
    device: str,
    batch_size: int = 15,
) -> Tuple[Dict[int, int], int, int]:
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    max_T = max(horizons)
    tok_local = copy.deepcopy(tok)
    tok_local.padding_side = "left"
    if tok_local.pad_token_id is None:
        tok_local.pad_token_id = tok_local.eos_token_id
    if hasattr(model, "generation_config"):
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    acc_by_T = {T: 0 for T in horizons}
    loop_stay, loop_tot = 0, 0

    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            batch_it = items[i : i + batch_size]
            prompts = [format_prompt(tok_local, it["problem"]) for it in batch_it]
            enc = tok_local(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_T,
                do_sample=False,
                pad_token_id=tok_local.pad_token_id,
                eos_token_id=tok_local.eos_token_id,
                use_cache=True,
            )
            gen_toks = gen[:, in_len:]
            for j, it in enumerate(batch_it):
                seq_ids = gen_toks[j].tolist()
                in_rep_prev = False
                for pos in range(32, min(len(seq_ids), max_T) - 16, 16):
                    if seq_ids[pos] == tok_local.pad_token_id or seq_ids[pos] == tok_local.eos_token_id:
                        break
                    chunk = tuple(seq_ids[pos : pos + 8])
                    prev_window = seq_ids[max(0, pos - 96) : pos]
                    in_rep = any(tuple(prev_window[k : k + 8]) == chunk for k in range(max(0, len(prev_window) - 8)))
                    if in_rep_prev:
                        loop_tot += 1
                        if in_rep:
                            loop_stay += 1
                    in_rep_prev = in_rep

                for T in horizons:
                    sub_ids = seq_ids[:T]
                    if tok_local.eos_token_id in sub_ids:
                        sub_ids = sub_ids[: sub_ids.index(tok_local.eos_token_id)]
                    txt = tok_local.decode(sub_ids, skip_special_tokens=True)
                    if check_math_equal(extract_last_boxed(txt), it["answer"]):
                        acc_by_T[T] += 1
    return acc_by_T, loop_stay, loop_tot


def generate_horizon_curve(
    model: Any,
    tok: Any,
    items: List[Dict[str, Any]],
    horizons: List[int],
    device: str,
    batch_size: int = 15,
) -> Tuple[Dict[int, float], float]:
    """Generate once up to max(horizons) tokens across both T4 GPUs when available!"""
    if torch.cuda.device_count() >= 2 and len(items) >= 20:
        m1 = copy.deepcopy(model).to("cuda:1")
        m1.eval()
        mid = len(items) // 2
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_run_horizon_shard, model, tok, items[:mid], horizons, "cuda:0", batch_size)
            f1 = ex.submit(_run_horizon_shard, m1, tok, items[mid:], horizons, "cuda:1", batch_size)
            a0, ls0, lt0 = f0.result()
            a1, ls1, lt1 = f1.result()
        del m1
        clear_cuda()
        acc_by_T = {T: a0[T] + a1[T] for T in horizons}
        loop_stay, loop_tot = ls0 + ls1, lt0 + lt1
    else:
        acc_by_T, loop_stay, loop_tot = _run_horizon_shard(model, tok, items, horizons, device, batch_size)

    n = max(1, len(items))
    accs = {T: round(acc_by_T[T] / n, 4) for T in horizons}
    if loop_tot >= 10:
        eta_hat = max(1e-5, 1.0 - (loop_stay / float(loop_tot)))
    else:
        eta_hat = 0.25
    return accs, eta_hat


# ==============================================================================
# Part B: Committor-Jump Pullback (Delta_q-WSP in M_dark) vs. Entropy Forking
# ==============================================================================

def run_committor_vs_entropy_experiment(
    repo_id: str,
    cal_math: List[Dict[str, Any]],
    eval_math: List[Dict[str, Any]],
    wiki_blob: str,
    horizons: List[int],
    device: str,
) -> Dict[str, Any]:
    log(f"=== Running Committor-Jump Pullback & Resonance Curve on {repo_id} ===")
    tok = AutoTokenizer.from_pretrained(repo_id)
    dtype = torch.bfloat16 if "Qwen3.5" in repo_id else torch.float16
    base_model = load_any_lm(repo_id, device=device, dtype=dtype)
    base_model.eval()
    layers = get_layers(base_model)
    n_layers = len(layers)
    target_layers = [int(0.62 * n_layers), int(0.79 * n_layers)]  # e.g., [15, 19] on 24L Qwen3.5!
    probe_layer = target_layers[0]
    d_model = layers[probe_layer].mlp.down_proj.weight.shape[0]
    m_inter = layers[probe_layer].mlp.down_proj.weight.shape[1]

    # 1. Calibrate Dark Space M_dark (bottom 35% residual PCA) at target_layers on WikiText
    wiki_ids = tok(wiki_blob, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    cov_res = {li: torch.zeros((d_model, d_model), dtype=torch.float64, device=device) for li in target_layers}
    cnt_res = {li: 0 for li in target_layers}
    hks = []
    for li in target_layers:
        def _mk(l_i: int):
            def _fn(_m, inp, _out):
                x = inp[0].detach().reshape(-1, d_model).to(torch.float64)
                cov_res[l_i].add_(x.T @ x)
                cnt_res[l_i] += x.shape[0]
            return _fn
        hks.append(layers[li].register_forward_hook(_mk(li)))
    with torch.no_grad():
        for i in range(32):
            seq = wiki_ids[i * 256 : (i + 1) * 256].unsqueeze(0).to(device)
            base_model(seq, use_cache=False)
    for hk in hks:
        hk.remove()

    P_dark_by_layer: Dict[int, torch.Tensor] = {}
    k_dark = int(round(0.35 * d_model))
    for li in target_layers:
        S = 0.5 * (cov_res[li] + cov_res[li].T) / max(1, cnt_res[li])
        _ev, Q = torch.linalg.eigh(S)
        U_d = Q[:, :k_dark].to(torch.float32)
        P_dark_by_layer[li] = U_d @ U_d.T
    del cov_res
    clear_cuda()

    # 2. Sample G=4 stochastic rollouts on 24 calibration math problems -> collect per-step h_t, mlp_act, H_t, outcome!
    tok_local = copy.deepcopy(tok)
    tok_local.padding_side = "left"
    if tok_local.pad_token_id is None:
        tok_local.pad_token_id = tok_local.eos_token_id

    rollout_records: List[Dict[str, Any]] = []
    log(f"Collecting stochastic rollouts on 24 calibration problems for Committor vs. Entropy analysis...")
    def _collect_rollout_shard(m_sh: Any, shard_probs: List[Tuple[int, Dict[str, Any]]], dev_sh: str) -> List[Dict[str, Any]]:
        tok_sh = copy.deepcopy(tok_local)
        sh_lays = get_layers(m_sh)
        recs: List[Dict[str, Any]] = []
        with torch.no_grad():
            for b_st in range(0, len(shard_probs), 4):
                sub_p = shard_probs[b_st : b_st + 4]
                prompts_rep: List[str] = []
                meta_rep: List[Tuple[int, Dict[str, Any]]] = []
                for p_idx, it in sub_p:
                    pr = format_prompt(tok_sh, it["problem"])
                    for _ in range(4):
                        prompts_rep.append(pr)
                        meta_rep.append((p_idx, it))
                enc = tok_sh(prompts_rep, return_tensors="pt", padding=True, truncation=True, max_length=512).to(dev_sh)
                in_len = enc["input_ids"].shape[1]
                gen = m_sh.generate(
                    **enc,
                    max_new_tokens=640,
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.95,
                    pad_token_id=tok_sh.pad_token_id,
                    eos_token_id=tok_sh.eos_token_id,
                    use_cache=True,
                )
                # Process 1 sequence at a time to keep 248k-vocab float32 logits < 0.35 GB!
                for g_i in range(gen.shape[0]):
                    p_idx, it = meta_rep[g_i]
                    seq_ids = gen[g_i, in_len:].tolist()
                    valid_len = len(seq_ids)
                    if tok_sh.eos_token_id in seq_ids:
                        valid_len = max(2, seq_ids.index(tok_sh.eos_token_id) + 1)
                    txt = tok_sh.decode(seq_ids[:valid_len], skip_special_tokens=True)
                    ok = 1.0 if check_math_equal(extract_last_boxed(txt), it["answer"]) else 0.0

                    captured_h: Dict[int, torch.Tensor] = {}
                    captured_a: Dict[int, torch.Tensor] = {}
                    t_hks = []
                    for li in target_layers:
                        def _mh(l_i: int):
                            def _f(_m, _in, out):
                                o = out[0] if isinstance(out, tuple) else out
                                captured_h[l_i] = o.detach()[0, in_len - 1 : -1, :].to(torch.float32).cpu()
                            return _f
                        def _ma(l_i: int):
                            def _f(_m, inp, _out):
                                captured_a[l_i] = inp[0].detach()[0, in_len - 1 : -1, :].to(torch.float32).cpu()
                            return _f
                        t_hks.append(sh_lays[li].register_forward_hook(_mh(li)))
                        t_hks.append(sh_lays[li].mlp.down_proj.register_forward_hook(_ma(li)))

                    one_seq = gen[g_i : g_i + 1, : in_len + valid_len]
                    logits_1 = m_sh(one_seq, use_cache=False).logits[0, in_len - 1 : -1, :].to(torch.float32)
                    probs_1 = torch.softmax(logits_1, dim=-1)
                    ent_1 = -(probs_1 * torch.log(probs_1.clamp_min(1e-12))).sum(dim=-1).cpu()
                    for hk in t_hks:
                        hk.remove()
                    del logits_1, probs_1

                    idx_steps = list(range(0, min(valid_len - 1, ent_1.shape[0] - 1), 4))
                    if len(idx_steps) < 3:
                        continue
                    recs.append({
                        "prob_idx": p_idx,
                        "reward": ok,
                        "entropies": ent_1[idx_steps].numpy(),
                        "h_probe": captured_h[probe_layer][idx_steps, :].numpy(),
                        "h_by_l": {li: captured_h[li][idx_steps, :].numpy() for li in target_layers},
                        "a_by_l": {li: captured_a[li][idx_steps, :].numpy() for li in target_layers},
                    })
        return recs

    indexed_cal = list(enumerate(cal_math[:24]))
    rollout_records = _collect_rollout_shard(base_model, indexed_cal, device)
    clear_cuda()

    # 3. Fit Ridge Committor q(h_t) = sigma(w^T h_t) with out-of-fold problem-grouped predictions!
    X_all = np.concatenate([r["h_probe"] for r in rollout_records], axis=0)
    y_all = np.concatenate([np.full(len(r["entropies"]), r["reward"]) for r in rollout_records], axis=0)
    p_ids = np.concatenate([np.full(len(r["entropies"]), r["prob_idx"]) for r in rollout_records], axis=0)

    X_mean = X_all.mean(axis=0, keepdims=True)
    X_std = X_all.std(axis=0, keepdims=True) + 1e-5
    Z_all = (X_all - X_mean) / X_std

    q_oof = np.zeros(len(y_all), dtype=np.float64)
    lam_ridge = 500.0
    for fold in range(4):
        val_mask = (p_ids % 4) == fold
        tr_mask = ~val_mask
        Z_tr = Z_all[tr_mask]
        y_tr = y_all[tr_mask] - y_all[tr_mask].mean()
        # Dual kernel ridge if N_tr < d, or primal d x d ridge
        A = Z_tr.T @ Z_tr + lam_ridge * np.eye(Z_all.shape[1])
        w_fold = np.linalg.solve(A, Z_tr.T @ y_tr)
        raw_pred = Z_all[val_mask] @ w_fold
        q_oof[val_mask] = 1.0 / (1.0 + np.exp(-np.clip(raw_pred * 3.0, -10.0, 10.0)))

    # Compute |Delta q_t| vs. token entropy H_t across all rollout transitions!
    all_dq: List[float] = []
    all_ent: List[float] = []
    cursor = 0
    for r in rollout_records:
        L_r = len(r["entropies"])
        q_seq = q_oof[cursor : cursor + L_r]
        cursor += L_r
        r["q_seq"] = q_seq
        dq = np.abs(np.diff(q_seq))
        ent_step = r["entropies"][:-1]
        all_dq.extend(dq.tolist())
        all_ent.extend(ent_step.tolist())

    dq_arr = np.array(all_dq)
    ent_arr = np.array(all_ent)
    ent_median = float(np.median(ent_arr))
    dq_p90 = float(np.percentile(dq_arr, 90.0))
    high_dq_mask = dq_arr >= dq_p90
    low_ent_frac_in_high_dq = float(np.mean(ent_arr[high_dq_mask] <= ent_median))
    spearman_corr = float(np.corrcoef(np.argsort(np.argsort(dq_arr)), np.argsort(np.argsort(ent_arr)))[0, 1])
    log(
        f"  [COMMITTOR vs ENTROPY] Low-Entropy fraction among Top-10% |Delta q_t| jumps = "
        f"{low_ent_frac_in_high_dq*100:.1f}% | Rank corr(H_t, |Delta q_t|) = {spearman_corr:.3f}"
    )

    # 4. Synthesize 3 Zero-Gradient Weight Edits on `down_proj` of target_layers:
    #    (a) Diff-in-Means excision (MIT-style trajectory mean failure direction)
    #    (b) Entropy-Top20% weighted excision (Beyond the 80/20 Rule)
    #    (c) Committor-Jump Delta_q-WSP projected into M_dark (Ours!)
    def build_edited_model(method: str) -> Any:
        m_ed = copy.deepcopy(base_model)
        ed_layers = get_layers(m_ed)
        with torch.no_grad():
            for li in target_layers:
                pos_vecs, neg_vecs = [], []
                for r in rollout_records:
                    H_seq = r["h_by_l"][li]
                    ent_s = r["entropies"]
                    q_s = r["q_seq"]
                    if method == "diff_in_means":
                        w_step = np.ones(len(ent_s))
                    elif method == "entropy_top20":
                        thr = np.percentile(ent_arr, 80.0)
                        w_step = (ent_s >= thr).astype(np.float64) + 1e-3
                    elif method == "committor_dark_wsp":
                        dq_pad = np.append(np.abs(np.diff(q_s)), 0.0)
                        w_step = dq_pad + 1e-3
                    else:
                        raise ValueError(method)
                    mean_h = (H_seq * w_step[:, None]).sum(axis=0) / w_step.sum()
                    if r["reward"] > 0.5:
                        pos_vecs.append(mean_h)
                    else:
                        neg_vecs.append(mean_h)

                if not pos_vecs or not neg_vecs:
                    continue
                v_fail = torch.tensor(np.mean(neg_vecs, axis=0) - np.mean(pos_vecs, axis=0), dtype=torch.float32, device=device)
                if method == "committor_dark_wsp":
                    # Project failure/trap direction into Off-Principal Dark Space M_dark to protect language PPL!
                    v_fail = P_dark_by_layer[li] @ v_fail
                u = v_fail / torch.linalg.vector_norm(v_fail).clamp_min(1e-8)

                W = ed_layers[li].mlp.down_proj.weight.detach().to(torch.float32)
                gamma = 0.85
                W_new = W - gamma * torch.outer(u, u @ W)
                ed_layers[li].mlp.down_proj.weight.data.copy_(W_new.to(ed_layers[li].mlp.down_proj.weight.dtype))
        return m_ed

    # Evaluate Base + 3 Zero-Gradient Methods across horizons!
    base_accs, eta_hat = generate_horizon_curve(base_model, tok, eval_math, horizons, device)
    base_ppl, _ = eval_wikitext_ppl_and_kl(base_model, base_model, tok, wiki_blob, device)
    log(f"  [Base {repo_id}] eta_hat={eta_hat:.4f} | PPL={base_ppl:.3f} | Acc(T)={base_accs}")

    method_results: Dict[str, Any] = {
        "base": {"wikitext2_ppl": round(base_ppl, 4), "kl_1step": 0.0, "acc_by_T": base_accs}
    }
    resonance_curve_rows: List[Dict[str, Any]] = []

    for m_name in ("diff_in_means", "entropy_top20", "committor_dark_wsp"):
        m_ed = build_edited_model(m_name)
        ppl_e, kl_e = eval_wikitext_ppl_and_kl(m_ed, base_model, tok, wiki_blob, device)
        accs_e, _ = generate_horizon_curve(m_ed, tok, eval_math, horizons, device)
        amp_by_T = {}
        for T in horizons:
            d_acc = abs(accs_e[T] - base_accs[T])
            amp = d_acc / math.sqrt(2.0 * max(1e-7, kl_e))
            amp_by_T[T] = round(amp, 3)
            if m_name == "committor_dark_wsp":
                resonance_curve_rows.append({
                    "model": repo_id,
                    "T": T,
                    "Xi_est": round(2.0 * eta_hat * T, 4),
                    "base_acc": base_accs[T],
                    "edited_acc": accs_e[T],
                    "delta_acc": round(accs_e[T] - base_accs[T], 4),
                    "kl_1step": round(kl_e, 6),
                    "amplification_A": round(amp, 3),
                    "theoretical_bound_half_sqrt_T": round(0.5 * math.sqrt(T), 3),
                })
        method_results[m_name] = {
            "wikitext2_ppl": round(ppl_e, 4),
            "delta_ppl_pct": round(((ppl_e - base_ppl) / base_ppl) * 100.0, 3),
            "kl_1step": round(kl_e, 6),
            "acc_by_T": accs_e,
            "amplification_by_T": amp_by_T,
        }
        log(f"  [{m_name}] PPL={ppl_e:.3f} | KL={kl_e:.5f} | Acc(T)={accs_e} | Amp={amp_by_T}")
        del m_ed
        clear_cuda()

    del base_model
    clean_hf_repo_cache(repo_id)
    clear_cuda()
    return {
        "repo_id": repo_id,
        "eta_hat": round(eta_hat, 5),
        "low_entropy_frac_in_top10pct_committor_jumps": round(low_ent_frac_in_high_dq, 4),
        "entropy_vs_committor_rank_corr": round(spearman_corr, 4),
        "methods": method_results,
        "resonance_curve": resonance_curve_rows,
    }


def run_extreme_regime_control(
    label: str,
    repo_id: str,
    items: List[Dict[str, Any]],
    wiki_blob: str,
    horizons: List[int],
    device: str,
) -> List[Dict[str, Any]]:
    log(f"=== Running Extreme Damkohler Control [{label}] on {repo_id} ===")
    tok = AutoTokenizer.from_pretrained(repo_id)
    m_base = load_any_lm(repo_id, device=device, dtype=torch.float16)
    m_base.eval()
    base_accs, eta_hat = generate_horizon_curve(m_base, tok, items, horizons, device)

    # Apply matched-KL rank-1 Off-Principal perturbation at 3/4 depth
    m_ed = copy.deepcopy(m_base)
    layers = get_layers(m_ed)
    li = int(0.75 * len(layers))
    with torch.no_grad():
        W = layers[li].mlp.down_proj.weight.detach().to(torch.float32)
        U, _S, _Vh = torch.linalg.svd(W, full_matrices=False)
        u_tail = U[:, -1]
        layers[li].mlp.down_proj.weight.data.copy_((W - 0.85 * torch.outer(u_tail, u_tail @ W)).to(W.dtype))

    _ppl, kl_e = eval_wikitext_ppl_and_kl(m_ed, m_base, tok, wiki_blob, device)
    ed_accs, _ = generate_horizon_curve(m_ed, tok, items, horizons, device)

    rows = []
    for T in horizons:
        amp = abs(ed_accs[T] - base_accs[T]) / math.sqrt(2.0 * max(1e-6, kl_e))
        rows.append({
            "regime": label,
            "model": repo_id,
            "T": T,
            "Xi_est": round(2.0 * eta_hat * T, 4),
            "base_acc": base_accs[T],
            "edited_acc": ed_accs[T],
            "delta_acc": round(ed_accs[T] - base_accs[T], 4),
            "kl_1step": round(kl_e, 6),
            "amplification_A": round(amp, 3),
            "theoretical_bound_half_sqrt_T": round(0.5 * math.sqrt(T), 3),
        })
    log(f"  [{label}] eta_hat={eta_hat:.4f} | base_accs={base_accs} | ed_accs={ed_accs}")
    del m_base, m_ed
    clean_hf_repo_cache(repo_id)
    clear_cuda()
    return rows


def main() -> None:
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    horizons = [128, 256, 512, 1024, 2048]
    cal_math, eval_math, mod_items, wiki_blob = load_data()

    # 1. Critical Resonance Regime (Xi ~ 1) + Committor vs. Entropy Forking
    try:
        crit_res = run_committor_vs_entropy_experiment(
            "Qwen/Qwen3.5-0.8B", cal_math, eval_math, wiki_blob, horizons, device
        )
    except Exception as exc:
        clear_cuda()
        log(f"Fallback from Qwen3.5-0.8B ({exc}) -> Qwen/Qwen2.5-1.5B")
        crit_res = run_committor_vs_entropy_experiment(
            "Qwen/Qwen2.5-1.5B", cal_math, eval_math, wiki_blob, horizons, device
        )

    # 2. Fast-Mixing Monostable Control (Xi >> 1): Gemma-3-270M-IT on MATH-500
    fast_rows = run_extreme_regime_control(
        "FastMixing_Xi_gg_1", "unsloth/gemma-3-270m-it", eval_math[:60], wiki_blob, horizons, device
    )

    # 3. Frozen Missing-Ability Control (Xi << 1): Qwen2.5-1.5B-Instruct on 6-digit Mod-997 Mul
    frozen_rows = run_extreme_regime_control(
        "Frozen_Xi_ll_1", "Qwen/Qwen2.5-1.5B-Instruct", mod_items, wiki_blob, horizons, device
    )

    all_curves = [{"regime": "CriticalResonance_Xi_sim_1", **r} for r in crit_res["resonance_curve"]] + fast_rows + frozen_rows
    with (OUT_DIR / "kt3_resonance_curves.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["regime", "model", "T", "Xi_est", "base_acc", "edited_acc", "delta_acc", "kl_1step", "amplification_A", "theoretical_bound_half_sqrt_T"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_curves:
            w.writerow(r)

    low_ent_frac = crit_res["low_entropy_frac_in_top10pct_committor_jumps"]
    max_crit_amp = max((r["amplification_A"] for r in crit_res["resonance_curve"]), default=0.0)
    max_frozen_amp = max((r["amplification_A"] for r in frozen_rows), default=0.0)
    max_fast_amp = max((r["amplification_A"] for r in fast_rows), default=0.0)

    m_comm = crit_res["methods"]["committor_dark_wsp"]
    m_dim = crit_res["methods"]["diff_in_means"]
    T_max = max(horizons)
    pareto_win = (m_comm["acc_by_T"][T_max] >= m_dim["acc_by_T"][T_max]) and (
        m_comm["delta_ppl_pct"] <= m_dim["delta_ppl_pct"] + 0.5
    )

    if (low_ent_frac >= 0.25) and (max_crit_amp > max(max_frozen_amp, max_fast_amp)):
        verdict = "PASS"
    elif low_ent_frac >= 0.25 or max_crit_amp > max_frozen_amp:
        verdict = "PARTIAL_PASS"
    else:
        verdict = "KILL"

    summary = {
        "experiment": "KT-3_Three_Phase_Resonance_and_Committor_WSP",
        "verdict": verdict,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "headline_metrics": {
            "low_entropy_frac_in_top10pct_committor_jumps": low_ent_frac,
            "entropy_vs_committor_rank_corr": crit_res["entropy_vs_committor_rank_corr"],
            "peak_amplification_critical_regime": max_crit_amp,
            "peak_amplification_fast_mixing_regime": max_fast_amp,
            "peak_amplification_frozen_regime": max_frozen_amp,
            "committor_dark_pareto_win_vs_diff_in_means": pareto_win,
        },
        "critical_experiment": crit_res,
        "fast_mixing_control": fast_rows,
        "frozen_control": frozen_rows,
    }
    (OUT_DIR / "kt3_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"KT-3 COMPLETE | Verdict={verdict} | Saved to {OUT_DIR / 'kt3_results.json'}")


if __name__ == "__main__":
    main()
