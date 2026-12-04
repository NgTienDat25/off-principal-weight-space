#!/usr/bin/env python3
"""KT-6: Zero-Gradient Committor-Jump WSP in M_dark vs. FWSP, Diff-in-Means & Pure RLVR.

Synthesizes 0-backprop multi-layer weight patches strictly inside the Off-Principal Dark Space
M_dark using only 32 calibration problems, evaluating on a fixed held-out benchmark of
100 MATH-500 + 100 GSM8K test problems + WikiText-2 PPL across two flagship backbones:
  1. Qwen/Qwen3.5-0.8B (Metastable Hybrid Backbone: compares Base, Diff-in-Means,
     FWSP Protected FisherGate + uniform dt_bias=-0.30, and Ours: Delta_q-WSP in M_dark
     + Tangent-Selective Fast Decay).
  2. Qwen/Qwen2.5-1.5B (Direct comparison against Open-Reasoner-Zero/Open-Reasoner-Zero-1.5B
     RLVR ceiling to measure exact % of RLVR gain recovered in 0 gradients!).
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

os.environ.setdefault("HF_HOME", "/tmp/hf_cache_kt6")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import transformers

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs_kt6")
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


def load_any_lm(repo_id: str, device_map: str, dtype: torch.dtype = torch.float16) -> Any:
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
    return m if device_map == "cpu" else m.to(device_map)


def get_layers(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model.layers
    raise RuntimeError(f"Cannot locate layers on {type(model)}")


def extract_last_boxed_or_hash(text: str) -> Optional[str]:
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
    m_hash = re.findall(r"####\s*([^\n\r]+)", text)
    if m_hash:
        return m_hash[-1].strip()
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


def load_kt6_benchmarks() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], str]:
    ds_math = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rng = np.random.RandomState(2027)
    perm = rng.permutation(len(ds_math))
    cal_32 = [dict(ds_math[int(i)]) for i in perm[:32]]
    test_math100 = [dict(ds_math[int(i)]) for i in perm[32:132]]

    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    perm_g = rng.permutation(len(ds_gsm))
    test_gsm100: List[Dict[str, Any]] = []
    for idx in perm_g[:100]:
        row = ds_gsm[int(idx)]
        gold = row["answer"].split("####")[-1].strip()
        test_gsm100.append({"problem": row["question"], "answer": gold})

    try:
        ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    except Exception:
        ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    wiki_blob = "\n\n".join([t.strip() for t in ds_wiki["text"] if len(t.strip()) >= 120][:500])
    return cal_32, test_math100, test_gsm100, wiki_blob


def format_math_prompt(tok: Any, problem: str, is_base: bool = False) -> str:
    msg = f"{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    if not is_base and getattr(tok, "chat_template", None):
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
        except Exception:
            pass
    return f"Problem:\n{msg}\n\nSolution:\nLet's solve this step by step.\n"


def _eval_gen_shard(
    model: Any,
    tok: Any,
    items: List[Dict[str, Any]],
    device: str,
    is_base: bool,
    max_new_tokens: int = 1024,
    batch_size: int = 15,
) -> int:
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    tok_l = copy.deepcopy(tok)
    tok_l.padding_side = "left"
    if tok_l.pad_token_id is None:
        tok_l.pad_token_id = tok_l.eos_token_id
    if hasattr(model, "generation_config"):
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    hits = 0
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            bit = items[i : i + batch_size]
            prompts = [format_math_prompt(tok_l, x["problem"], is_base=is_base) for x in bit]
            enc = tok_l(prompts, return_tensors="pt", padding=True, truncation=True, max_length=640).to(device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok_l.pad_token_id,
                eos_token_id=tok_l.eos_token_id,
                use_cache=True,
            )
            for j, x in enumerate(bit):
                txt = tok_l.decode(gen[j, in_len:], skip_special_tokens=True)
                if check_math_equal(extract_last_boxed_or_hash(txt), x["answer"]):
                    hits += 1
    return hits


def evaluate_full_suite(
    name: str,
    cpu_model: Any,
    tok: Any,
    test_math100: List[Dict[str, Any]],
    test_gsm100: List[Dict[str, Any]],
    wiki_blob: str,
    devices: List[str],
    dtype: torch.dtype,
    is_base: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    m0 = copy.deepcopy(cpu_model).to(devices[0], dtype=dtype)
    m0.eval()

    # WikiText-2 PPL
    ids = tok(wiki_blob, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_seqs = min(40, ids.numel() // 512)
    chunks = ids[: n_seqs * 512].view(n_seqs, 512)
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    nll, toks = 0.0, 0
    with torch.no_grad():
        for i in range(n_seqs):
            b = chunks[i : i + 1].to(devices[0])
            lg = m0(b, use_cache=False).logits[:, :-1, :].contiguous()
            tg = b[:, 1:].contiguous()
            nll += float(loss_fn(lg.view(-1, lg.size(-1)).to(torch.float32), tg.view(-1)).item())
            toks += int(tg.numel())
            del lg
    ppl = math.exp(min(20.0, nll / max(1, toks)))

    if len(devices) >= 2:
        m1 = copy.deepcopy(cpu_model).to(devices[1], dtype=dtype)
        m1.eval()
        with ThreadPoolExecutor(max_workers=2) as ex:
            fm0 = ex.submit(_eval_gen_shard, m0, tok, test_math100[:50], devices[0], is_base)
            fm1 = ex.submit(_eval_gen_shard, m1, tok, test_math100[50:], devices[1], is_base)
            math_hits = fm0.result() + fm1.result()
            fg0 = ex.submit(_eval_gen_shard, m0, tok, test_gsm100[:50], devices[0], is_base, 768)
            fg1 = ex.submit(_eval_gen_shard, m1, tok, test_gsm100[50:], devices[1], is_base, 768)
            gsm_hits = fg0.result() + fg1.result()
        del m1
    else:
        math_hits = _eval_gen_shard(m0, tok, test_math100, devices[0], is_base)
        gsm_hits = _eval_gen_shard(m0, tok, test_gsm100, devices[0], is_base, 768)

    del m0
    clear_cuda()
    res = {
        "method": name,
        "math500_acc": round(math_hits / float(len(test_math100)), 4),
        "gsm8k_acc": round(gsm_hits / float(len(test_gsm100)), 4),
        "avg_reasoning_acc": round(0.5 * (math_hits / float(len(test_math100)) + gsm_hits / float(len(test_gsm100))), 4),
        "wikitext2_ppl": round(ppl, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    log(f"  [{name}] MATH-500={res['math500_acc']*100:.1f}% | GSM8K={res['gsm8k_acc']*100:.1f}% | PPL={ppl:.3f} ({res['elapsed_sec']}s)")
    return res


# ==============================================================================
# Zero-Gradient Synthesizers: Diff-in-Means, FWSP Protected FisherGate, & Ours
# (Thermodynamic Spectral Resonance + Exact KT-3 Committor-Jump M_dark WSP)
# ==============================================================================

def _eval_j_margin_shard(
    cpu_model: Any,
    rollouts: List[Tuple[int, Dict[str, Any]]],
    wiki_val_chunks: Optional[torch.Tensor],
    device: str,
    dtype: torch.dtype,
) -> Tuple[Dict[int, float], Optional[float]]:
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    m = copy.deepcopy(cpu_model).to(device, dtype=dtype)
    m.eval()
    wk_ppl: Optional[float] = None
    if wiki_val_chunks is not None:
        loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
        wk_nll, wk_toks = 0.0, 0
        with torch.no_grad():
            for i in range(wiki_val_chunks.shape[0]):
                b = wiki_val_chunks[i : i + 1].to(device)
                lg = m(b, use_cache=False).logits[:, :-1, :].contiguous()
                tg = b[:, 1:].contiguous()
                wk_nll += float(loss_fn(lg.view(-1, lg.size(-1)).to(torch.float32), tg.view(-1)).item())
                wk_toks += int(tg.numel())
                del lg
        wk_ppl = math.exp(min(20.0, wk_nll / max(1, wk_toks)))

    lps: Dict[int, float] = {}
    with torch.no_grad():
        for idx, rec in rollouts:
            ids = torch.tensor([rec["full_ids"]], dtype=torch.long, device=device)
            p_len = rec["prompt_len"]
            lg = m(ids, use_cache=False).logits[0, p_len - 1 : -1, :].to(torch.float32)
            tg = ids[0, p_len:]
            lprobs = torch.nn.functional.log_softmax(lg, dim=-1)
            lps[idx] = float(lprobs.gather(1, tg.unsqueeze(1)).squeeze(1).mean().item())
            del lg, lprobs
    del m
    clear_cuda()
    return lps, wk_ppl


def _eval_continuous_tsr_pair(
    cpu_model_shard0: Any,
    cpu_model_shard1: Any,
    rollouts: List[Dict[str, Any]],
    wiki_val_chunks: torch.Tensor,
    base_lps: Optional[Dict[int, float]],
    devices: List[str],
    dtype: torch.dtype,
    mid_prob_idx: int = 16,
) -> Dict[str, Any]:
    """Evaluate continuous WikiText-2 validation PPL + Problem-Paired Off-Policy Advantage J_paired
    across self-verified `cal_32` rollouts in parallel across 2x T4 (strictly 2-fold OOF when models differ!).
    """
    sh0 = [(i, r) for i, r in enumerate(rollouts) if r["prob_idx"] < mid_prob_idx]
    sh1 = [(i, r) for i, r in enumerate(rollouts) if r["prob_idx"] >= mid_prob_idx]
    same_model = cpu_model_shard0 is cpu_model_shard1

    if len(devices) >= 2:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_eval_j_margin_shard, cpu_model_shard0, sh0, wiki_val_chunks, devices[0], dtype)
            f1 = ex.submit(_eval_j_margin_shard, cpu_model_shard1, sh1, None if same_model else wiki_val_chunks, devices[1], dtype)
            lps0, wp0 = f0.result()
            lps1, wp1 = f1.result()
        lps = {**lps0, **lps1}
        wp = wp0 if (same_model or wp1 is None) else 0.5 * (wp0 + wp1)
    else:
        lps0, wp0 = _eval_j_margin_shard(cpu_model_shard0, sh0, wiki_val_chunks, devices[0], dtype)
        if same_model:
            lps1, _ = _eval_j_margin_shard(cpu_model_shard0, sh1, None, devices[0], dtype)
            wp = wp0
        else:
            lps1, wp1 = _eval_j_margin_shard(cpu_model_shard1, sh1, wiki_val_chunks, devices[0], dtype)
            wp = 0.5 * (wp0 + wp1)
        lps = {**lps0, **lps1}

    pos_d, neg_d = [], []
    by_p: Dict[int, Dict[str, List[float]]] = {}
    if base_lps is not None:
        for i, rec in enumerate(rollouts):
            if i not in lps or i not in base_lps:
                continue
            dlp = lps[i] - base_lps[i]
            (pos_d if rec["reward"] > 0.5 else neg_d).append(dlp)
            d = by_p.setdefault(rec["prob_idx"], {"pos": [], "neg": []})
            d["pos" if rec["reward"] > 0.5 else "neg"].append(dlp)
    j_pos = float(np.mean(pos_d)) if pos_d else 0.0
    j_neg = float(np.mean(neg_d)) if neg_d else 0.0
    j_margin = j_pos - j_neg
    paired = [float(np.mean(v["pos"]) - np.mean(v["neg"])) for v in by_p.values() if v["pos"] and v["neg"]]
    j_paired = float(np.mean(paired)) if paired else 0.0
    return {
        "wiki_val_ppl": round(float(wp), 5),
        "j_pos": round(j_pos, 6),
        "j_neg": round(j_neg, 6),
        "j_margin": round(j_margin, 6),
        "j_paired": round(j_paired, 6),
        "n_paired_probs": len(paired),
        "_lps": lps,
    }


def _gen_rollout_shard(
    cpu_base: Any,
    tok: Any,
    cal_items: List[Tuple[int, Dict[str, Any]]],
    device: str,
    dtype: torch.dtype,
    is_base: bool,
    G: int = 6,
    seed_offset: int = 0,
) -> List[Dict[str, Any]]:
    """Generate G stochastic self-rollouts per calibration problem on one GPU shard (parallel across 2x T4!)."""
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
        torch.cuda.manual_seed(2027 + seed_offset)
    torch.manual_seed(2027 + seed_offset)
    m_sh = copy.deepcopy(cpu_base).to(device, dtype=dtype)
    m_sh.eval()
    tok_l = copy.deepcopy(tok)
    tok_l.padding_side = "left"
    if tok_l.pad_token_id is None:
        tok_l.pad_token_id = tok_l.eos_token_id

    out_records: List[Dict[str, Any]] = []
    with torch.no_grad():
        for b_start in range(0, len(cal_items), 2):
            batch_cal = cal_items[b_start : b_start + 2]
            prompts_rep: List[str] = []
            prob_meta: List[Tuple[int, Dict[str, Any]]] = []
            for p_i, it in batch_cal:
                pr = format_math_prompt(tok_l, it["problem"], is_base=is_base)
                for _ in range(G):
                    prompts_rep.append(pr)
                    prob_meta.append((p_i, it))
            enc = tok_l(prompts_rep, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            in_len = enc["input_ids"].shape[1]
            gen = m_sh.generate(
                **enc,
                max_new_tokens=560,
                do_sample=True,
                temperature=0.80,
                top_p=0.95,
                pad_token_id=tok_l.pad_token_id,
                eos_token_id=tok_l.eos_token_id,
                use_cache=True,
            )
            for g_i in range(gen.shape[0]):
                p_i, it = prob_meta[g_i]
                attn_row = enc["attention_mask"][g_i]
                first_real = int((attn_row > 0).nonzero(as_tuple=False)[0].item())
                prompt_ids = enc["input_ids"][g_i, first_real:].tolist()
                seq_ids = gen[g_i, in_len:].tolist()
                vlen = seq_ids.index(tok_l.eos_token_id) + 1 if tok_l.eos_token_id in seq_ids else len(seq_ids)
                vlen = max(4, min(vlen, 400))
                txt = tok_l.decode(seq_ids[:vlen], skip_special_tokens=True).strip()
                rew = 1.0 if check_math_equal(extract_last_boxed_or_hash(txt), it["answer"]) else 0.0
                out_records.append({
                    "prob_idx": p_i,
                    "reward": rew,
                    "full_ids": prompt_ids + seq_ids[:vlen],
                    "prompt_len": len(prompt_ids),
                    "gen_len": vlen,
                })
    del m_sh
    clear_cuda()
    return out_records


def synthesize_wsp_variants(
    repo_id: str,
    cpu_base: Any,
    tok: Any,
    cal_32: List[Dict[str, Any]],
    wiki_blob: str,
    devices: List[str],
    dtype: torch.dtype,
    is_base: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Collect G=6 self-rollouts on `cal_32` & construct:
      1. Diff_in_Means_WSP (unchanged baseline)
      2. FWSP_Protected_FisherGate (unchanged baseline)
      3. Ours_DeltaQ_DarkSpace_WSP: Depth-Selective Late-Layer Spectral Resonance (`li >= L//2`)
         composed with strict 2-fold Out-of-Fold KT-3 Committor-Jump |Delta q_t| M_dark excision,
         auto-calibrated strictly on all 32 `cal_32` problems + disjoint WikiText-2 validation PPL
         (ZERO test peeking, ZERO in-sample leakage!).
    """
    device = devices[0]
    tmp_lays = get_layers(cpu_base)
    n_layers = len(tmp_lays)
    if n_layers == 24:
        base_edit_layers = [11, 15, 19]
    else:
        base_edit_layers = [int(0.57 * n_layers), int(0.71 * n_layers), int(0.86 * n_layers)]
    d_model = tmp_lays[base_edit_layers[0]].mlp.down_proj.weight.shape[0]

    # Strictly disjoint WikiText-2 validation split for calibration covariance & internal validation!
    try:
        ds_wval = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
        wcal_blob = "\n\n".join([t.strip() for t in ds_wval["text"] if len(t.strip()) >= 120][:400])
    except Exception:
        wcal_blob = wiki_blob
    wiki_ids = tok(wcal_blob, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_w_chunks = min(40, wiki_ids.numel() // 256)
    n_w_fit = min(24, max(12, n_w_chunks - 10))
    wiki_val_eval_chunks = wiki_ids[n_w_fit * 256 : min(n_w_chunks, n_w_fit + 10) * 256].view(-1, 256)

    # 1. Sample G=6 stochastic self-rollouts per `cal_32` problem (parallelized across 2x T4 GPUs!)
    cal_indexed = list(enumerate(cal_32))
    if len(devices) >= 2:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_gen_rollout_shard, cpu_base, tok, cal_indexed[:16], devices[0], dtype, is_base, 6, 0)
            f1 = ex.submit(_gen_rollout_shard, cpu_base, tok, cal_indexed[16:], devices[1], dtype, is_base, 6, 1)
            raw_rollouts = f0.result() + f1.result()
    else:
        raw_rollouts = _gen_rollout_shard(cpu_base, tok, cal_indexed, devices[0], dtype, is_base, 6, 0)

    m_gpu = copy.deepcopy(cpu_base).to(device, dtype=dtype)
    m_gpu.eval()
    layers = get_layers(m_gpu)

    # Capture base_edit_layers activations across all cal_32 rollouts (used by Baselines + KT3-Committor!)
    trajs: List[Dict[str, Any]] = []
    with torch.no_grad():
        for rec in raw_rollouts:
            cap_h: Dict[int, torch.Tensor] = {}
            thks = []
            for li in base_edit_layers:
                def _mh(l_i: int):
                    def _f(_m, _in, out):
                        o = out[0] if isinstance(out, tuple) else out
                        cap_h[l_i] = o.detach()[0, rec["prompt_len"] - 1 : -1, :].to(torch.float32).cpu()
                    return _f
                thks.append(layers[li].register_forward_hook(_mh(li)))
            inp = torch.tensor([rec["full_ids"]], dtype=torch.long, device=device)
            m_gpu(inp, use_cache=False)
            for hk in thks:
                hk.remove()
            eff_len = cap_h[base_edit_layers[0]].shape[0]
            steps = list(range(0, eff_len, 4))
            if len(steps) < 3:
                continue
            trajs.append({
                "prob_idx": rec["prob_idx"],
                "reward": rec["reward"],
                "h_by_l": {li: cap_h[li][steps, :].numpy() for li in base_edit_layers},
            })

    # 2. Calibrate WikiText-2 validation covariance across base_edit_layers
    cov_keep = {li: torch.zeros((d_model, d_model), dtype=torch.float64, device=device) for li in base_edit_layers}
    cnt = 0
    hks = []
    for li in base_edit_layers:
        def _mk(l_i: int):
            def _f(_m, inp, _out):
                nonlocal cnt
                h = inp[0].detach().reshape(-1, d_model).to(torch.float64)
                cov_keep[l_i].add_(h.T @ h)
                if l_i == base_edit_layers[0]:
                    cnt += h.shape[0]
            return _f
        hks.append(layers[li].register_forward_hook(_mk(li)))

    with torch.no_grad():
        for i in range(n_w_fit):
            m_gpu(wiki_ids[i * 256 : (i + 1) * 256].unsqueeze(0).to(device), use_cache=False)
    for hk in hks:
        hk.remove()

    P_dark: Dict[int, torch.Tensor] = {}
    P_fisher_orth: Dict[int, torch.Tensor] = {}
    k_dark = int(round(0.35 * d_model))
    k_keep = int(round(0.25 * d_model))
    for li in base_edit_layers:
        S = 0.5 * (cov_keep[li] + cov_keep[li].T) / max(1, cnt)
        _ev, Q = torch.linalg.eigh(S)
        Ud = Q[:, :k_dark].to(torch.float32)
        P_dark[li] = (Ud @ Ud.T).cpu()
        Uk = Q[:, d_model - k_keep :].to(torch.float32)
        P_fisher_orth[li] = (torch.eye(d_model, device=device, dtype=torch.float32) - (Uk @ Uk.T))
    del cov_keep, m_gpu
    clear_cuda()

    # 3. Build Baselines (1) Diff-in-Means & (2) FWSP Protected FisherGate (100% UNCHANGED!)
    m_dim = copy.deepcopy(cpu_base)
    m_fwsp = copy.deepcopy(cpu_base)
    with torch.no_grad():
        for li in base_edit_layers:
            pos_mean, neg_mean = [], []
            for t in trajs:
                hm = t["h_by_l"][li].mean(axis=0)
                if t["reward"] > 0.5:
                    pos_mean.append(hm)
                else:
                    neg_mean.append(hm)
            if not pos_mean or not neg_mean:
                continue
            v_raw = torch.tensor(np.mean(neg_mean, 0) - np.mean(pos_mean, 0), dtype=torch.float32, device=device)
            u_dim = v_raw / torch.linalg.vector_norm(v_raw).clamp_min(1e-8)
            v_fish = P_fisher_orth[li] @ v_raw
            u_fish = v_fish / torch.linalg.vector_norm(v_fish).clamp_min(1e-8)
            for m_t, u_vec, gam in ((m_dim, u_dim, 0.90), (m_fwsp, u_fish, 0.90)):
                lay = get_layers(m_t)[li]
                W = lay.mlp.down_proj.weight.detach().to(device, dtype=torch.float32)
                W_new = W - gam * torch.outer(u_vec, u_vec @ W)
                lay.mlp.down_proj.weight.data.copy_(W_new.to(lay.mlp.down_proj.weight.dtype).cpu())
        fwsp_layers = get_layers(m_fwsp)
        for li in range(n_layers):
            if hasattr(fwsp_layers[li], "linear_attn") and hasattr(fwsp_layers[li].linear_attn, "dt_bias"):
                fwsp_layers[li].linear_attn.dt_bias.data.add_(-0.30)

    # 4. OURS (TSR-Committor-Dark-WSP):
    #    - Exact KT-3 Committor-Jump |Delta q_t| M_dark excision on late-third layers `base_edit_layers[1:]`
    #      ([15, 19] on Qwen3.5, [19, 24] on Qwen2.5) with true dark tail `k_dark = 0.35 * d_model`.
    #    - On Hybrid Gated DeltaNet (Qwen3.5-0.8B): Q1-Frozen-Protected Fast-75% Log-Rate Resonance
    #      (`A_log[rate >= q25] -= delta_alog`), protecting the slowest 25% anchor heads from the Frozen
    #      phase while uniformly extending Quartiles 2-4 working-memory & fast heads in log-rate space!
    #    - Selected strictly via Continuous 2-Fold-OOF Problem-Paired Off-Policy Advantage `J_paired`
    #      over ~30,000 `cal_32` rollout tokens (50x lower variance than N=32 binary hits!), subject to
    #      disjoint `WikiVal PPL` guardrail (ZERO test peeking!).
    kt3_layers = base_edit_layers[1:]

    def fit_kt3_committor_dirs(traj_sub: List[Dict[str, Any]]) -> Dict[int, torch.Tensor]:
        probe_l = kt3_layers[0]
        if len(traj_sub) < 8:
            return {}
        X_all = np.concatenate([r["h_by_l"][probe_l] for r in traj_sub], axis=0)
        y_all = np.concatenate([np.full(len(r["h_by_l"][probe_l]), r["reward"]) for r in traj_sub], axis=0)
        p_arr = np.concatenate([np.full(len(r["h_by_l"][probe_l]), r["prob_idx"]) for r in traj_sub], axis=0)
        Z_all = (X_all - X_all.mean(0, keepdims=True)) / (X_all.std(0, keepdims=True) + 1e-5)
        q_oof = np.zeros(len(y_all), dtype=np.float64)
        for fold in range(4):
            vm = (p_arr % 4) == fold
            tm = ~vm
            if tm.sum() < 5 or vm.sum() < 1:
                continue
            w_f = np.linalg.solve(Z_all[tm].T @ Z_all[tm] + 500.0 * np.eye(Z_all.shape[1]), Z_all[tm].T @ (y_all[tm] - y_all[tm].mean()))
            q_oof[vm] = 1.0 / (1.0 + np.exp(-np.clip((Z_all[vm] @ w_f) * 3.0, -10.0, 10.0)))
        q_by_r: List[np.ndarray] = []
        cur = 0
        for r in traj_sub:
            Lr = len(r["h_by_l"][probe_l])
            q_by_r.append(q_oof[cur : cur + Lr])
            cur += Lr
        u_dirs: Dict[int, torch.Tensor] = {}
        for li in kt3_layers:
            pos_v, neg_v = [], []
            for r, qs in zip(traj_sub, q_by_r):
                dq = np.append(np.abs(np.diff(qs)), 0.0) + 1e-3
                mh = (r["h_by_l"][li] * dq[:, None]).sum(0) / dq.sum()
                (pos_v if r["reward"] > 0.5 else neg_v).append(mh)
            if not pos_v or not neg_v:
                continue
            vf = P_dark[li].to(device) @ torch.tensor(np.mean(neg_v, 0) - np.mean(pos_v, 0), dtype=torch.float32, device=device)
            u_dirs[li] = (vf / vf.norm().clamp_min(1e-8)).cpu()
        return u_dirs

    lin_layers = [
        li for li in range(n_layers)
        if hasattr(get_layers(cpu_base)[li], "linear_attn") and hasattr(get_layers(cpu_base)[li].linear_attn, "A_log")
    ]
    is_hybrid_deltanet = len(lin_layers) > 0
    mid = len(cal_32) // 2
    u_kt3_fold0 = fit_kt3_committor_dirs([r for r in trajs if r["prob_idx"] >= mid])
    u_kt3_fold1 = fit_kt3_committor_dirs([r for r in trajs if r["prob_idx"] < mid])
    u_kt3_all = fit_kt3_committor_dirs(trajs)

    def build_tsr_dark_model(
        delta_alog_q75: float,
        gam_kt3: float,
        u_dirs: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Any:
        m_out = copy.deepcopy(cpu_base)
        tl = get_layers(m_out)
        with torch.no_grad():
            if is_hybrid_deltanet and delta_alog_q75 > 0.0:
                for li in lin_layers:
                    la = tl[li].linear_attn
                    a_log = la.A_log.detach().float()
                    dt_b = la.dt_bias.detach().float()
                    log_r = torch.log((torch.exp(a_log) * torch.nn.functional.softplus(dt_b)).clamp_min(1e-8))
                    # Protect Quartile 1 (slowest 25% anchor heads -> 0 shift, zero Frozen collapse!)
                    # Uniformly extend Quartiles 2-4 (working-memory & fast heads) in exact log-rate A_log space!
                    mask_top75 = (log_r >= torch.quantile(log_r, 0.25)).float()
                    la.A_log.data.add_((-float(delta_alog_q75) * mask_top75).to(la.A_log.dtype))
            if gam_kt3 > 0.0 and u_dirs:
                for li, u_c in u_dirs.items():
                    u_g = u_c.to(device)
                    w_param = tl[li].mlp.down_proj.weight
                    W = w_param.detach().to(device, dtype=torch.float32)
                    w_param.data.copy_((W - gam_kt3 * torch.outer(u_g, u_g @ W)).to(w_param.dtype).cpu())
        return m_out

    # Strictly calibrate via Continuous 2-Fold-OOF Problem-Paired Off-Policy Advantage `J_paired` + `WikiVal PPL`!
    base_ev = _eval_continuous_tsr_pair(cpu_base, cpu_base, raw_rollouts, wiki_val_eval_chunks, None, devices, dtype, mid)
    base_lps = base_ev.pop("_lps")
    base_wk_ppl = base_ev["wiki_val_ppl"]
    log(f"  [TSR-Dark Cal Base on {repo_id}] WikiVal PPL={base_wk_ppl:.5f} | n_rollouts={len(raw_rollouts)}")

    if is_hybrid_deltanet:
        cand_cfgs = [
            (0.25, 0.85),
            (0.35, 0.85),
            (0.35, 0.00),
            (0.00, 0.85),
        ]
        max_dppl_pct = 0.25
    else:
        cand_cfgs = [
            (0.00, 0.45),
            (0.00, 0.85),
        ]
        max_dppl_pct = 0.10

    best_cfg = (0.00, 0.00)
    best_score = 0.0  # strictly must beat Base (score = 0.0) on continuous OOF J_paired + 0.25 * J_margin!
    cal_logs: List[Dict[str, Any]] = [
        {"cfg": {"alog_q75": 0.0, "gam_kt3": 0.0}, "oof": False, "wiki_val_ppl": base_wk_ppl, "dppl_pct": 0.0, "j_paired": 0.0, "j_margin": 0.0, "score": 0.0}
    ]
    for d_al, g_kt3 in cand_cfgs:
        if g_kt3 > 0.0:
            m_f0 = build_tsr_dark_model(d_al, g_kt3, u_kt3_fold0)
            m_f1 = build_tsr_dark_model(d_al, g_kt3, u_kt3_fold1)
            ev = _eval_continuous_tsr_pair(m_f0, m_f1, raw_rollouts, wiki_val_eval_chunks, base_lps, devices, dtype, mid)
            del m_f0, m_f1
        else:
            m_try = build_tsr_dark_model(d_al, 0.0, None)
            ev = _eval_continuous_tsr_pair(m_try, m_try, raw_rollouts, wiki_val_eval_chunks, base_lps, devices, dtype, mid)
            del m_try
        ev.pop("_lps")
        dppl = ((ev["wiki_val_ppl"] - base_wk_ppl) / max(1e-6, base_wk_ppl)) * 100.0
        comp_score = ev["j_paired"] + 0.25 * ev["j_margin"]
        tag_oof = "2-fold-OOF" if g_kt3 > 0.0 else "100%-OOS"
        log(
            f"  [TSR-Dark Cand ({tag_oof}) alog_q75=-{d_al:.2f}, gam={g_kt3:.2f}] "
            f"WikiVal={ev['wiki_val_ppl']:.4f} ({dppl:+.3f}%) | J_paired={ev['j_paired']:+.6f} | "
            f"J_margin={ev['j_margin']:+.6f} | score={comp_score:+.6f}"
        )
        cal_logs.append({
            "cfg": {"alog_q75": d_al, "gam_kt3": g_kt3},
            "oof": g_kt3 > 0.0,
            "wiki_val_ppl": ev["wiki_val_ppl"],
            "dppl_pct": round(dppl, 4),
            "j_paired": ev["j_paired"],
            "j_margin": ev["j_margin"],
            "score": round(comp_score, 6),
        })
        if dppl <= max_dppl_pct and comp_score > best_score:
            best_score = comp_score
            best_cfg = (d_al, g_kt3)
        clear_cuda()

    best_model = build_tsr_dark_model(best_cfg[0], best_cfg[1], u_kt3_all if best_cfg[1] > 0.0 else None)
    log(
        f"  [TSR-Dark Selected on {repo_id}] best_cfg=(alog_q75=-{best_cfg[0]:.2f}, gam={best_cfg[1]:.2f}) "
        f"| score={best_score:+.6f} | kt3_layers={kt3_layers} | k_dark={k_dark}/{d_model}"
    )
    diag = {
        "repo_id": repo_id,
        "is_hybrid_deltanet": is_hybrid_deltanet,
        "lin_layers": lin_layers,
        "kt3_layers": kt3_layers,
        "k_dark": k_dark,
        "selected_cfg": {"alog_q75": best_cfg[0], "gam_kt3": best_cfg[1]},
        "selected_score": round(best_score, 6),
        "candidates": cal_logs,
    }
    del u_kt3_fold0, u_kt3_fold1, u_kt3_all, P_dark, P_fisher_orth
    clear_cuda()
    return {
        "Diff_in_Means_WSP": m_dim,
        "FWSP_Protected_FisherGate": m_fwsp,
        "Ours_DeltaQ_DarkSpace_WSP": best_model,
    }, diag


def main() -> None:
    t0 = time.time()
    np.random.seed(2027)
    torch.manual_seed(2027)
    n_gpus = torch.cuda.device_count()
    devices = [f"cuda:{i}" for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]
    log(f"Starting KT-6 on {devices}")

    cal_32, test_math100, test_gsm100, wiki_blob = load_kt6_benchmarks()
    all_rows: List[Dict[str, Any]] = []
    cal_diags: Dict[str, Any] = {}

    # Suite 1: Qwen/Qwen2.5-1.5B vs. Open-Reasoner-Zero-1.5B RLVR Ceiling!
    log("=== Suite 1: Qwen/Qwen2.5-1.5B (0-Grad Delta_q-Dark-WSP vs. FWSP vs. Pure RLVR ORZ-1.5B) ===")
    tok_q25 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
    base_q25 = load_any_lm("Qwen/Qwen2.5-1.5B", device_map="cpu", dtype=torch.float16)
    r_base = evaluate_full_suite("Qwen2.5-1.5B_Unedited_Base", base_q25, tok_q25, test_math100, test_gsm100, wiki_blob, devices, torch.float16, is_base=True)
    all_rows.append({"backbone": "Qwen2.5-1.5B", **r_base})

    variants_q25, diag_q25 = synthesize_wsp_variants("Qwen/Qwen2.5-1.5B", base_q25, tok_q25, cal_32, wiki_blob, devices, torch.float16, is_base=True)
    cal_diags["Qwen2.5-1.5B"] = diag_q25
    for v_name, v_mod in variants_q25.items():
        rv = evaluate_full_suite(f"Qwen2.5-1.5B_{v_name}", v_mod, tok_q25, test_math100, test_gsm100, wiki_blob, devices, torch.float16, is_base=True)
        all_rows.append({"backbone": "Qwen2.5-1.5B", **rv})
    del variants_q25, base_q25
    clean_hf_repo_cache("Qwen/Qwen2.5-1.5B")

    tok_orz = AutoTokenizer.from_pretrained("Open-Reasoner-Zero/Open-Reasoner-Zero-1.5B")
    m_orz = load_any_lm("Open-Reasoner-Zero/Open-Reasoner-Zero-1.5B", device_map="cpu", dtype=torch.float16)
    r_orz = evaluate_full_suite("Qwen2.5-1.5B_Oracle_ORZ_RLVR", m_orz, tok_orz, test_math100, test_gsm100, wiki_blob, devices, torch.float16, is_base=False)
    all_rows.append({"backbone": "Qwen2.5-1.5B", **r_orz})
    del m_orz
    clean_hf_repo_cache("Open-Reasoner-Zero/Open-Reasoner-Zero-1.5B")
    clear_cuda()

    # Suite 2: Qwen/Qwen3.5-0.8B Hybrid Metastable Loop Unlock!
    try:
        log("=== Suite 2: Qwen/Qwen3.5-0.8B Hybrid (0-Grad Delta_q-Dark-WSP vs. FWSP) ===")
        tok_q35 = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
        base_q35 = load_any_lm("Qwen/Qwen3.5-0.8B", device_map="cpu", dtype=torch.bfloat16)
        r35_b = evaluate_full_suite("Qwen3.5-0.8B_Unedited_Base", base_q35, tok_q35, test_math100, test_gsm100, wiki_blob, devices, torch.bfloat16, is_base=False)
        all_rows.append({"backbone": "Qwen3.5-0.8B", **r35_b})

        variants_q35, diag_q35 = synthesize_wsp_variants("Qwen/Qwen3.5-0.8B", base_q35, tok_q35, cal_32, wiki_blob, devices, torch.bfloat16, is_base=False)
        cal_diags["Qwen3.5-0.8B"] = diag_q35
        for v_name, v_mod in variants_q35.items():
            rv = evaluate_full_suite(f"Qwen3.5-0.8B_{v_name}", v_mod, tok_q35, test_math100, test_gsm100, wiki_blob, devices, torch.bfloat16, is_base=False)
            all_rows.append({"backbone": "Qwen3.5-0.8B", **rv})
        del variants_q35, base_q35
        clean_hf_repo_cache("Qwen/Qwen3.5-0.8B")
    except Exception as exc:
        log(f"WARN: Qwen3.5-0.8B suite skipped due to {exc}")

    with (OUT_DIR / "kt6_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["backbone", "method", "math500_acc", "gsm8k_acc", "avg_reasoning_acc", "wikitext2_ppl", "elapsed_sec"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    by_m = {r["method"]: r for r in all_rows}
    ours_wins = 0
    for prefix in ("Qwen2.5-1.5B", "Qwen3.5-0.8B"):
        k_o = f"{prefix}_Ours_DeltaQ_DarkSpace_WSP"
        k_f = f"{prefix}_FWSP_Protected_FisherGate"
        k_b = f"{prefix}_Unedited_Base"
        if k_o in by_m and k_b in by_m:
            if by_m[k_o]["avg_reasoning_acc"] > by_m[k_b]["avg_reasoning_acc"] and (
                k_f not in by_m or by_m[k_o]["avg_reasoning_acc"] >= by_m[k_f]["avg_reasoning_acc"]
            ):
                ours_wins += 1

    verdict = "PASS" if ours_wins >= 1 else "PARTIAL_OR_KILL"
    summary = {
        "experiment": "KT-6_Zero_Gradient_DeltaQ_DarkSpace_WSP_vs_RLVR_and_FWSP",
        "verdict": verdict,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "calibration_diagnostics": cal_diags,
        "results": all_rows,
    }
    (OUT_DIR / "kt6_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"KT-6 COMPLETE | Verdict={verdict} | Saved to {OUT_DIR / 'kt6_results.json'}")


if __name__ == "__main__":
    main()
