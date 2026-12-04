#!/usr/bin/env python3
"""KT-6 Mechanistic Probe (2-Part Fast Scientific Audit on 2x T4):
  Part A: Exact SVD Rank-Capacity & Layer/Module Localization Law of Pure RLVR
          (Open-Reasoner-Zero-1.5B - Qwen2.5-1.5B) on fixed `test_math100` + WikiText-2:
          Ranks r in {1, 4, 16, 64, 256, Full} + Module Ablations (MLP-only, Attn-only, Last-4-only)!
  Part B: Depth-Selective Gated DeltaNet Spectral Resonance Calibration on `Qwen/Qwen3.5-0.8B`
          STRICTLY on `cal_32` (32 MATH-500 calibration problems) + WikiText-2 validation
          (ZERO test peeking!) to test our KT-3 Three-Phase Metastable Resonance Law!
"""

from __future__ import annotations

import copy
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

os.environ.setdefault("HF_HOME", "/tmp/hf_cache_probe")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import transformers
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs_kt6_probe")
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


def load_any_lm(repo_id: str, device_map: str, dtype: torch.dtype) -> Any:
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


def format_math_prompt(tok: Any, problem: str, is_base: bool) -> str:
    msg = f"{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    if not is_base and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            try:
                return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
    return f"Problem:\n{msg}\n\nSolution:\nLet's solve this step by step.\n"


def _eval_shard(model: Any, tok: Any, items: List[Dict[str, Any]], device: str, is_base: bool, max_new: int = 896) -> int:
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
        for i in range(0, len(items), 16):
            bit = items[i : i + 16]
            prs = [format_math_prompt(tok_l, x["problem"], is_base=is_base) for x in bit]
            enc = tok_l(prs, return_tensors="pt", padding=True, truncation=True, max_length=640).to(device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok_l.pad_token_id, eos_token_id=tok_l.eos_token_id, use_cache=True)
            for j, x in enumerate(bit):
                txt = tok_l.decode(gen[j, in_len:], skip_special_tokens=True)
                if check_math_equal(extract_last_boxed_or_hash(txt), x["answer"]):
                    hits += 1
    return hits


def eval_parallel_acc_and_ppl(
    cpu_model: Any,
    tok: Any,
    items: List[Dict[str, Any]],
    wiki_chunks: torch.Tensor,
    devices: List[str],
    dtype: torch.dtype,
    is_base: bool,
    max_new: int = 896,
) -> Tuple[float, int, float]:
    m0 = copy.deepcopy(cpu_model).to(devices[0], dtype=dtype)
    m0.eval()
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    nll, toks = 0.0, 0
    with torch.no_grad():
        for i in range(wiki_chunks.shape[0]):
            b = wiki_chunks[i : i + 1].to(devices[0])
            lg = m0(b, use_cache=False).logits[:, :-1, :].contiguous()
            tg = b[:, 1:].contiguous()
            nll += float(loss_fn(lg.view(-1, lg.size(-1)).to(torch.float32), tg.view(-1)).item())
            toks += int(tg.numel())
            del lg
    ppl = math.exp(min(20.0, nll / max(1, toks)))

    mid = len(items) // 2
    if len(devices) >= 2 and mid > 0:
        m1 = copy.deepcopy(cpu_model).to(devices[1], dtype=dtype)
        m1.eval()
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_eval_shard, m0, tok, items[:mid], devices[0], is_base, max_new)
            f1 = ex.submit(_eval_shard, m1, tok, items[mid:], devices[1], is_base, max_new)
            hits = f0.result() + f1.result()
        del m1
    else:
        hits = _eval_shard(m0, tok, items, devices[0], is_base, max_new)
    del m0
    clear_cuda()
    return hits / max(1, len(items)), hits, ppl


def run_part_a_orz_rank_capacity(test_math100: List[Dict[str, Any]], wiki_test_blob: str, devices: List[str]) -> Dict[str, Any]:
    log("====== PART A: ORZ-1.5B - Qwen2.5-1.5B Exact SVD Rank-Capacity & Module Localization Law ======")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
    m_base = load_any_lm("Qwen/Qwen2.5-1.5B", device_map="cpu", dtype=torch.float16)
    m_orz = load_any_lm("Open-Reasoner-Zero/Open-Reasoner-Zero-1.5B", device_map="cpu", dtype=torch.float16)

    ids = tok(wiki_test_blob, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    w_chunks = ids[: 24 * 512].view(24, 512)

    # Precompute exact SVD of every 2D transformer block weight diff dW = W_ORZ - W_Base on GPU!
    sd_b = m_base.state_dict()
    sd_o = m_orz.state_dict()
    svd_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    eff_ranks: List[float] = []
    frob_by_mod = {"attn": 0.0, "mlp": 0.0, "other": 0.0}
    with torch.no_grad():
        for k, wb in sd_b.items():
            wo = sd_o[k]
            if wb.shape != wo.shape:
                continue
            dw = (wo.float() - wb.float())
            fn2 = float((dw * dw).sum().item())
            if ".self_attn." in k:
                frob_by_mod["attn"] += fn2
            elif ".mlp." in k:
                frob_by_mod["mlp"] += fn2
            else:
                frob_by_mod["other"] += fn2
            if wb.ndim == 2 and ".layers." in k:
                U, S, Vh = torch.linalg.svd(dw.to(devices[0]), full_matrices=False)
                p = (S * S) / max(1e-12, float((S * S).sum().item()))
                erank = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())
                eff_ranks.append(erank)
                # Keep top-256 singular components on CPU for exact rank-r reconstructions
                k_keep = min(256, S.shape[0])
                svd_cache[k] = (U[:, :k_keep].cpu(), S[:k_keep].cpu(), Vh[:k_keep, :].cpu())
    tot_fn2 = max(1e-12, sum(frob_by_mod.values()))
    mod_fracs = {m_k: round(v / tot_fn2, 4) for m_k, v in frob_by_mod.items()}
    log(f"  [ORZ-Base Diff Geometry] mean_eff_rank={np.mean(eff_ranks):.1f} (median={np.median(eff_ranks):.1f}) | energy_by_mod={mod_fracs}")

    def build_orz_variant(rank_cap: Optional[int], mod_filter: str = "all", layer_min: int = 0) -> Any:
        m_v = copy.deepcopy(m_base)
        sd_v = m_v.state_dict()
        with torch.no_grad():
            for k in sd_v.keys():
                if sd_b[k].shape != sd_o[k].shape:
                    continue
                if ".layers." not in k:
                    if mod_filter == "all" and rank_cap is None:
                        sd_v[k].copy_(sd_o[k])
                    continue
                li = int(k.split(".layers.")[1].split(".")[0])
                if li < layer_min:
                    continue
                if mod_filter == "mlp" and ".mlp." not in k:
                    continue
                if mod_filter == "attn" and ".self_attn." not in k:
                    continue
                if rank_cap is None or k not in svd_cache:
                    sd_v[k].copy_(sd_o[k])
                else:
                    U, S, Vh = svd_cache[k]
                    r = min(rank_cap, S.shape[0])
                    dw_r = (U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]
                    sd_v[k].copy_((sd_b[k].float() + dw_r).to(sd_b[k].dtype))
        return m_v

    part_a_res: Dict[str, Any] = {
        "mean_effective_rank_per_matrix": round(float(np.mean(eff_ranks)), 2),
        "median_effective_rank_per_matrix": round(float(np.median(eff_ranks)), 2),
        "delta_energy_fraction_by_module": mod_fracs,
        "ablations": {},
    }
    configs = [
        ("Base_Rank0", 0, "none", 0),
        ("ORZ_Rank1_All28", 1, "all", 0),
        ("ORZ_Rank4_All28", 4, "all", 0),
        ("ORZ_Rank16_All28", 16, "all", 0),
        ("ORZ_Rank64_All28", 64, "all", 0),
        ("ORZ_Rank256_All28", 256, "all", 0),
        ("ORZ_FullRank_All28", None, "all", 0),
        ("ORZ_FullRank_MLP_Only", None, "mlp", 0),
        ("ORZ_FullRank_Attn_Only", None, "attn", 0),
        ("ORZ_FullRank_Last4_Only", None, "all", 24),
    ]
    for name, r_cap, m_filt, l_min in configs:
        if m_filt == "none":
            mv = m_base
        else:
            mv = build_orz_variant(r_cap, m_filt, l_min)
        acc, hits, ppl = eval_parallel_acc_and_ppl(mv, tok, test_math100, w_chunks, devices, torch.float16, is_base=True, max_new=896)
        part_a_res["ablations"][name] = {"math500_acc": round(acc, 4), "hits": hits, "wiki_ppl": round(ppl, 4)}
        log(f"  [Part A: {name}] MATH-500={acc*100:.1f}% ({hits}/100) | PPL={ppl:.3f}")
        if mv is not m_base:
            del mv
        clear_cuda()

    del m_base, m_orz, svd_cache
    clean_hf_repo_cache("Qwen/Qwen2.5-1.5B")
    clean_hf_repo_cache("Open-Reasoner-Zero/Open-Reasoner-Zero-1.5B")
    clear_cuda()
    return part_a_res


def run_part_b_deltanet_depth_resonance(cal_32: List[Dict[str, Any]], wval_blob: str, devices: List[str]) -> Dict[str, Any]:
    log("====== PART B: Qwen3.5-0.8B Depth-Selective Gated DeltaNet Spectral Resonance (STRICTLY cal_32 + WikiVal!) ======")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    cpu_base = load_any_lm("Qwen/Qwen3.5-0.8B", device_map="cpu", dtype=torch.bfloat16)
    ids = tok(wval_blob, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    w_chunks = ids[: 16 * 512].view(16, 512)

    base_lays = get_layers(cpu_base)
    n_layers = len(base_lays)
    lin_layers = [li for li in range(n_layers) if hasattr(base_lays[li], "linear_attn") and hasattr(base_lays[li].linear_attn, "dt_bias")]
    log(f"  [Qwen3.5-0.8B] Found {len(lin_layers)} Gated DeltaNet recurrent layers: {lin_layers}")

    # Test clean physically motivated depth/head decay shifts strictly on cal_32 + WikiText-2 validation!
    # Also test combining with a clean 1-step temperature/norm-invariant head scaling if helpful.
    specs = [
        ("Base_0.00", lambda li, A_log: 0.0),
        ("Uniform_m0.30", lambda li, A_log: -0.30),
        ("Uniform_m0.50", lambda li, A_log: -0.50),
        ("Uniform_m0.75", lambda li, A_log: -0.75),
        ("MidLate_L8_m0.40", lambda li, A_log: -0.40 if li >= 8 else 0.0),
        ("MidLate_L8_m0.65", lambda li, A_log: -0.65 if li >= 8 else 0.0),
        ("Late_L12_m0.60", lambda li, A_log: -0.60 if li >= 12 else 0.0),
        ("Late_L12_m0.90", lambda li, A_log: -0.90 if li >= 12 else 0.0),
        ("LinearRamp_0_to_m0.80", lambda li, A_log: -0.80 * (li / max(1, n_layers - 1))),
        ("FastHeadsOnly_m0.60", lambda li, A_log: (-0.60 * (A_log >= torch.median(A_log)).to(A_log.dtype))),
        ("SlowHeadsOnly_m0.60", lambda li, A_log: (-0.60 * (A_log <= torch.median(A_log)).to(A_log.dtype))),
    ]

    part_b_res: Dict[str, Any] = {"lin_layers": lin_layers, "cal32_configs": {}}
    for name, fn in specs:
        mv = copy.deepcopy(cpu_base)
        lays = get_layers(mv)
        with torch.no_grad():
            for li in lin_layers:
                A_log = lays[li].linear_attn.A_log.detach().float()
                shift = fn(li, A_log)
                if isinstance(shift, torch.Tensor):
                    lays[li].linear_attn.dt_bias.data.add_(shift.to(lays[li].linear_attn.dt_bias.dtype))
                elif shift != 0.0:
                    lays[li].linear_attn.dt_bias.data.add_(float(shift))
        acc, hits, ppl = eval_parallel_acc_and_ppl(mv, tok, cal_32, w_chunks, devices, torch.bfloat16, is_base=False, max_new=896)
        part_b_res["cal32_configs"][name] = {"cal32_acc": round(acc, 4), "hits": hits, "wiki_val_ppl": round(ppl, 4)}
        log(f"  [Part B: {name}] cal_32={acc*100:.1f}% ({hits}/32) | WikiVal PPL={ppl:.3f}")
        del mv
        clear_cuda()

    del cpu_base
    clean_hf_repo_cache("Qwen/Qwen3.5-0.8B")
    clear_cuda()
    return part_b_res


def main() -> None:
    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    devices = [f"cuda:{i}" for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]
    log(f"Starting KT-6 Mechanistic Probe on {devices}")

    ds_math = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rng = np.random.RandomState(2027)
    perm = rng.permutation(len(ds_math))
    cal_32 = [dict(ds_math[int(i)]) for i in perm[:32]]
    test_math100 = [dict(ds_math[int(i)]) for i in perm[32:132]]

    ds_wtest = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ds_wval = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wtest_blob = "\n\n".join([t.strip() for t in ds_wtest["text"] if len(t.strip()) >= 120][:400])
    wval_blob = "\n\n".join([t.strip() for t in ds_wval["text"] if len(t.strip()) >= 120][:400])

    part_a = run_part_a_orz_rank_capacity(test_math100, wtest_blob, devices)
    part_b = run_part_b_deltanet_depth_resonance(cal_32, wval_blob, devices)

    out = {
        "part_a_orz_rank_capacity_law": part_a,
        "part_b_deltanet_depth_resonance_cal32": part_b,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (OUT_DIR / "kt6_mechanistic_probe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log(f"PROBE COMPLETE in {out['elapsed_min']}m! Saved to {OUT_DIR / 'kt6_mechanistic_probe.json'}")


if __name__ == "__main__":
    main()
