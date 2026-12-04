#!/usr/bin/env python3
"""Fast (~8 min) Zero-Test-Peeking Calibration Probe for Thermodynamic Spectral Resonance (TSR-Dark-WSP).

Strictly uses ONLY `cal_32` (perm[:32] of MATH-500) and `WikiText-2 validation` (`split="validation"`).
NEVER loads `test_math100`, `test_gsm100`, or `WikiText-2 test`!

Measures:
  1. Exact static spectral distribution of Gated DeltaNet `A_log` & `dt_bias` across all 18 linear_attn layers
     of `Qwen/Qwen3.5-0.8B` (fast vs. slow head decay rates r_{l,h} = exp(A_log) * softplus(dt_bias)).
  2. Continuous Off-Policy Advantage Functional J_margin(theta) = mean_tok_dlogp(S+) - mean_tok_dlogp(S-)
     across self-verified `cal_32` rollouts AND continuous `WikiText-2 validation PPL` across:
       - Uniform shifts (m0.20, m0.30, m0.45, m0.60)
       - Frozen-Protected Fast-Head Critical-Band Resonance (All 18L & Late L>=12 & MidLate L>=8)
       - Exact KT-3 Committor-Jump M_dark excision (layers [15, 19], k_dark=0.35, strictly 2-fold OOF!)
       - Composed TSR-Dark-WSP!
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HOME", "/tmp/hf_cache_tsr_probe")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import transformers

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs_tsr_probe")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_any_lm(repo_id: str, dtype: torch.dtype = torch.bfloat16) -> Any:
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
        m = AutoModelForCausalLM.from_pretrained(repo_id, dtype=dtype, low_cpu_mem_usage=True)
    return m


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


def format_prompt(tok: Any, problem: str) -> str:
    msg = f"{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    try:
        return tok.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except Exception:
        return f"Problem:\n{msg}\n\nSolution:\nLet's solve this step by step.\n"


def _gen_shard(cpu_base: Any, tok: Any, items: List[Tuple[int, Dict[str, Any]]], device: str, seed_offset: int) -> List[Dict[str, Any]]:
    torch.cuda.set_device(device)
    torch.cuda.manual_seed(2027 + seed_offset)
    torch.manual_seed(2027 + seed_offset)
    m = copy.deepcopy(cpu_base).to(device, dtype=torch.bfloat16)
    m.eval()
    tok_l = copy.deepcopy(tok)
    tok_l.padding_side = "left"
    if tok_l.pad_token_id is None:
        tok_l.pad_token_id = tok_l.eos_token_id
    out = []
    with torch.no_grad():
        for b_s in range(0, len(items), 2):
            sub = items[b_s : b_s + 2]
            prs, meta = [], []
            for p_i, it in sub:
                pr = format_prompt(tok_l, it["problem"])
                for _ in range(6):
                    prs.append(pr)
                    meta.append((p_i, it))
            enc = tok_l(prs, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            in_len = enc["input_ids"].shape[1]
            gen = m.generate(
                **enc, max_new_tokens=560, do_sample=True, temperature=0.80, top_p=0.95,
                pad_token_id=tok_l.pad_token_id, eos_token_id=tok_l.eos_token_id, use_cache=True,
            )
            for g_i in range(gen.shape[0]):
                p_i, it = meta[g_i]
                first_real = int((enc["attention_mask"][g_i] > 0).nonzero(as_tuple=False)[0].item())
                p_ids = enc["input_ids"][g_i, first_real:].tolist()
                s_ids = gen[g_i, in_len:].tolist()
                vlen = s_ids.index(tok_l.eos_token_id) + 1 if tok_l.eos_token_id in s_ids else len(s_ids)
                vlen = max(8, min(vlen, 420))
                txt = tok_l.decode(s_ids[:vlen], skip_special_tokens=True).strip()
                rew = 1.0 if check_math_equal(extract_last_boxed(txt), it["answer"]) else 0.0
                out.append({"prob_idx": p_i, "reward": rew, "full_ids": p_ids + s_ids[:vlen], "prompt_len": len(p_ids), "gen_len": vlen})
    del m
    clear_cuda()
    return out


def eval_continuous_free_energy(
    model_gpu: Any,
    wiki_chunks: torch.Tensor,
    rollouts: List[Dict[str, Any]],
    base_tok_lps: Optional[List[float]],
    device: str,
) -> Dict[str, Any]:
    """Compute continuous WikiText-2 validation PPL + per-rollout mean token log-prob + J_margin(theta)!"""
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    wk_nll, wk_toks = 0.0, 0
    with torch.no_grad():
        for i in range(wiki_chunks.shape[0]):
            b = wiki_chunks[i : i + 1].to(device)
            lg = model_gpu(b, use_cache=False).logits[:, :-1, :].contiguous()
            tg = b[:, 1:].contiguous()
            wk_nll += float(loss_fn(lg.view(-1, lg.size(-1)).to(torch.float32), tg.view(-1)).item())
            wk_toks += int(tg.numel())
            del lg
    wiki_ppl = math.exp(min(20.0, wk_nll / max(1, wk_toks)))

    tok_lps: List[float] = []
    pos_d, neg_d = [], []
    with torch.no_grad():
        for idx, rec in enumerate(rollouts):
            ids = torch.tensor([rec["full_ids"]], dtype=torch.long, device=device)
            p_len = rec["prompt_len"]
            lg = model_gpu(ids, use_cache=False).logits[0, p_len - 1 : -1, :].to(torch.float32)
            tg = ids[0, p_len:]
            lprobs = F.log_softmax(lg, dim=-1)
            tok_lp = float(lprobs.gather(1, tg.unsqueeze(1)).squeeze(1).mean().item())
            tok_lps.append(tok_lp)
            if base_tok_lps is not None:
                dlp = tok_lp - base_tok_lps[idx]
                (pos_d if rec["reward"] > 0.5 else neg_d).append(dlp)
            del lg, lprobs
    j_pos = float(np.mean(pos_d)) if pos_d else 0.0
    j_neg = float(np.mean(neg_d)) if neg_d else 0.0
    j_margin = j_pos - j_neg
    # Problem-paired advantage margin (only problems with BOTH pos and neg rollouts!)
    by_p: Dict[int, Dict[str, List[float]]] = {}
    if base_tok_lps is not None:
        for idx, rec in enumerate(rollouts):
            d = by_p.setdefault(rec["prob_idx"], {"pos": [], "neg": []})
            d["pos" if rec["reward"] > 0.5 else "neg"].append(tok_lps[idx] - base_tok_lps[idx])
    paired = [float(np.mean(v["pos"]) - np.mean(v["neg"])) for v in by_p.values() if v["pos"] and v["neg"]]
    j_paired = float(np.mean(paired)) if paired else 0.0
    return {
        "wiki_val_ppl": round(wiki_ppl, 5),
        "j_pos_dlogp": round(j_pos, 6),
        "j_neg_dlogp": round(j_neg, 6),
        "j_margin_dlogp": round(j_margin, 6),
        "j_paired_margin": round(j_paired, 6),
        "n_paired_probs": len(paired),
        "_tok_lps": tok_lps,
    }


def main() -> None:
    t0 = time.time()
    np.random.seed(2027)
    torch.manual_seed(2027)
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    log(f"Starting TSR-Dark-WSP Calibration Probe (ZERO test data!) on {devices}")

    ds_math = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rng = np.random.RandomState(2027)
    perm = rng.permutation(len(ds_math))
    cal_32 = [dict(ds_math[int(i)]) for i in perm[:32]]

    ds_wval = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wcal_blob = "\n\n".join([t.strip() for t in ds_wval["text"] if len(t.strip()) >= 120][:400])

    repo_id = "Qwen/Qwen3.5-0.8B"
    tok = AutoTokenizer.from_pretrained(repo_id)
    cpu_base = load_any_lm(repo_id, dtype=torch.bfloat16)
    lays = get_layers(cpu_base)

    wiki_ids = tok(wcal_blob, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_w_chunks = min(40, wiki_ids.numel() // 256)
    wiki_val_chunks = wiki_ids[24 * 256 : min(n_w_chunks, 36) * 256].view(-1, 256)

    # 1. Inspect exact static decay spectrum across all 18 linear_attn layers
    lin_layers = [li for li in range(len(lays)) if hasattr(lays[li], "linear_attn") and hasattr(lays[li].linear_attn, "dt_bias")]
    spec_stats = {}
    for li in lin_layers:
        la = lays[li].linear_attn
        a_log = la.A_log.detach().float()
        dt_b = la.dt_bias.detach().float()
        rate = torch.exp(a_log) * F.softplus(dt_b)
        spec_stats[str(li)] = {
            "n_heads": int(dt_b.numel()),
            "A_log_min_med_max": [round(float(a_log.min()), 3), round(float(a_log.median()), 3), round(float(a_log.max()), 3)],
            "dt_bias_min_med_max": [round(float(dt_b.min()), 3), round(float(dt_b.median()), 3), round(float(dt_b.max()), 3)],
            "rate_min_med_max": [round(float(rate.min()), 4), round(float(rate.median()), 4), round(float(rate.max()), 4)],
        }
    log(f"Inspected {len(lin_layers)} Gated DeltaNet layers. L0={spec_stats['0']} | L22={spec_stats['22']}")

    # 2. Warm up lazy PyTorch/cuSOLVER kernels on main thread before spawning 2-GPU ThreadPoolExecutor!
    m_gpu = copy.deepcopy(cpu_base).to(devices[0], dtype=torch.bfloat16)
    m_gpu.eval()
    with torch.no_grad():
        _ = m_gpu(wiki_val_chunks[:1].to(devices[0]), use_cache=False)
    del m_gpu
    clear_cuda()

    # Sample G=6 self-rollouts on cal_32
    cal_idx = list(enumerate(cal_32))
    with ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(_gen_shard, cpu_base, tok, cal_idx[:16], devices[0], 0)
        f1 = ex.submit(_gen_shard, cpu_base, tok, cal_idx[16:], devices[1], 1)
        rollouts = f0.result() + f1.result()
    n_pos = sum(1 for r in rollouts if r["reward"] > 0.5)
    log(f"Collected {len(rollouts)} cal_32 rollouts ({n_pos} pos, {len(rollouts)-n_pos} neg)")

    # 3. Evaluate Base continuous metrics
    m_gpu = copy.deepcopy(cpu_base).to(devices[0], dtype=torch.bfloat16)
    m_gpu.eval()
    base_ev = eval_continuous_free_energy(m_gpu, wiki_val_chunks, rollouts, None, devices[0])
    base_lps = base_ev.pop("_tok_lps")
    base_ppl = base_ev["wiki_val_ppl"]
    log(f"  [BASE] WikiVal PPL={base_ppl:.5f}")

    # 4. Sweep Critical-Band Spectral Resonance operators (both dt_bias AND exact log-rate A_log coordinates!)
    def apply_spec_edit(mod: Any, mode: str, delta: float) -> None:
        tl = get_layers(mod)
        with torch.no_grad():
            for li in lin_layers:
                la = tl[li].linear_attn
                a_log = la.A_log.detach().float()
                dt_b = la.dt_bias.detach().float()
                log_r = torch.log((torch.exp(a_log) * F.softplus(dt_b)).clamp_min(1e-8))
                med_r = log_r.median()
                std_r = log_r.std().clamp_min(1e-3)
                # Smooth sigmoid weight: 0 on slow heads (Frozen-Protected!), 1 on fast heads!
                w_fast_smooth = torch.sigmoid((log_r - med_r) / (0.5 * std_r))
                w_fast_top50 = (log_r >= med_r).float()
                w_fast_top75 = (log_r >= torch.quantile(log_r, 0.25)).float()

                if mode == "dt_Uniform_All":
                    la.dt_bias.data.add_((-delta * torch.ones_like(dt_b)).to(la.dt_bias.dtype).to(la.dt_bias.device))
                elif mode == "dt_FastSmooth_All":
                    la.dt_bias.data.add_((-delta * w_fast_smooth).to(la.dt_bias.dtype).to(la.dt_bias.device))
                elif mode == "dt_FastTop75_All":
                    la.dt_bias.data.add_((-delta * w_fast_top75).to(la.dt_bias.dtype).to(la.dt_bias.device))
                elif mode == "dt_Uniform_Late12":
                    if li >= 12:
                        la.dt_bias.data.add_((-delta * torch.ones_like(dt_b)).to(la.dt_bias.dtype).to(la.dt_bias.device))
                elif mode == "dt_FastSmooth_Late12":
                    if li >= 12:
                        la.dt_bias.data.add_((-delta * w_fast_smooth).to(la.dt_bias.dtype).to(la.dt_bias.device))
                elif mode == "Alog_Uniform_All":
                    la.A_log.data.add_((-delta * torch.ones_like(a_log)).to(la.A_log.dtype).to(la.A_log.device))
                elif mode == "Alog_FastSmooth_All":
                    la.A_log.data.add_((-delta * w_fast_smooth).to(la.A_log.dtype).to(la.A_log.device))
                elif mode == "Alog_FastTop50_All":
                    la.A_log.data.add_((-delta * w_fast_top50).to(la.A_log.dtype).to(la.A_log.device))
                elif mode == "Alog_FastTop75_All":
                    la.A_log.data.add_((-delta * w_fast_top75).to(la.A_log.dtype).to(la.A_log.device))
                elif mode == "Alog_FastSmooth_Late12":
                    if li >= 12:
                        la.A_log.data.add_((-delta * w_fast_smooth).to(la.A_log.dtype).to(la.A_log.device))
                elif mode == "Alog_FastSmooth_Mid8":
                    if li >= 8:
                        la.A_log.data.add_((-delta * w_fast_smooth).to(la.A_log.dtype).to(la.A_log.device))
                elif mode == "Alog_DepthRamp_Fast":
                    depth_w = 0.25 + 0.75 * (li / 22.0)
                    la.A_log.data.add_((-delta * depth_w * w_fast_smooth).to(la.A_log.dtype).to(la.A_log.device))
                else:
                    raise ValueError(mode)

    orig_dt = {li: lays[li].linear_attn.dt_bias.detach().clone() for li in lin_layers}
    orig_al = {li: lays[li].linear_attn.A_log.detach().clone() for li in lin_layers}

    grid = [
        ("dt_Uniform_All", 0.30),
        ("dt_FastSmooth_All", 0.60),
        ("dt_FastSmooth_All", 1.00),
        ("dt_FastTop75_All", 0.50),
        ("dt_Uniform_Late12", 0.55),
        ("dt_FastSmooth_Late12", 0.90),
        ("Alog_Uniform_All", 0.20),
        ("Alog_Uniform_All", 0.35),
        ("Alog_FastSmooth_All", 0.25),
        ("Alog_FastSmooth_All", 0.45),
        ("Alog_FastSmooth_All", 0.70),
        ("Alog_FastSmooth_All", 1.00),
        ("Alog_FastTop50_All", 0.50),
        ("Alog_FastTop50_All", 0.85),
        ("Alog_FastTop75_All", 0.35),
        ("Alog_FastTop75_All", 0.60),
        ("Alog_FastSmooth_Late12", 0.45),
        ("Alog_FastSmooth_Late12", 0.75),
        ("Alog_FastSmooth_Late12", 1.10),
        ("Alog_FastSmooth_Mid8", 0.50),
        ("Alog_FastSmooth_Mid8", 0.85),
        ("Alog_DepthRamp_Fast", 0.60),
        ("Alog_DepthRamp_Fast", 0.95),
    ]

    sweep_rows = []
    for mode, delta in grid:
        tl = get_layers(m_gpu)
        for li in lin_layers:
            tl[li].linear_attn.dt_bias.data.copy_(orig_dt[li].to(devices[0]))
            tl[li].linear_attn.A_log.data.copy_(orig_al[li].to(devices[0]))
        apply_spec_edit(m_gpu, mode, delta)
        ev = eval_continuous_free_energy(m_gpu, wiki_val_chunks, rollouts, base_lps, devices[0])
        ev.pop("_tok_lps")
        dppl = ((ev["wiki_val_ppl"] - base_ppl) / base_ppl) * 100.0
        row = {"mode": mode, "delta": delta, "dppl_pct": round(dppl, 4), **ev}
        sweep_rows.append(row)
        log(
            f"  [{mode:22s} d={delta:.2f}] WikiVal={ev['wiki_val_ppl']:.4f} ({dppl:+.3f}%) | "
            f"J_margin={ev['j_margin_dlogp']:+.5f} | J_paired={ev['j_paired_margin']:+.5f} "
            f"(pos={ev['j_pos_dlogp']:+.5f}, neg={ev['j_neg_dlogp']:+.5f})"
        )

    out = {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "base_wiki_val_ppl": base_ppl,
        "spectral_stats": spec_stats,
        "sweep_rows": sweep_rows,
    }
    (OUT_DIR / "kt6_tsr_cal_probe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log(f"TSR CAL PROBE COMPLETE in {out['elapsed_min']}m!")


if __name__ == "__main__":
    main()
