"""Kaggle Notebook (.ipynb) Builder & Safe Runner for Exclusive Account `anhtu2222`.

Rules enforced:
  - Authenticates strictly via `KAGGLE_API_TOKEN` in child process environment
    (NEVER reads/writes `~/.kaggle/kaggle.json`).
  - Always packages experiments as valid `.ipynb` (`kernel_type="notebook"`),
    `machine_shape="NvidiaTeslaT4"`, `enable_gpu=True`, `enable_internet=True`,
    `is_private=True`.
  - Redacts any `KGAT_*` token from stdout/stderr.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple


ROOT_DIR = Path(__file__).resolve().parent
JOBS_DIR = ROOT_DIR / "jobs"
OUTPUTS_DIR = ROOT_DIR / "outputs"
KAGGLE_USER = "anhtu2222"


def resolve_kaggle_exe() -> str:
    candidates = [
        Path(r"d:\idea2\icml2027_pilot\.venv\Scripts\kaggle.exe"),
        Path(r"d:\idea2\.venv\Scripts\kaggle.exe"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    found = shutil.which("kaggle")
    if found:
        return found
    raise FileNotFoundError("Cannot find `kaggle` executable.")


def redact(text: str, token: str) -> str:
    out = text
    if token:
        out = out.replace(token, "<REDACTED_TOKEN>")
    return re.sub(r"KGAT_[A-Za-z0-9_\-]+", "<REDACTED_TOKEN>", out)


def run_kaggle_cmd(args: List[str], token: str, timeout: int = 300) -> Tuple[int, str, str]:
    exe = resolve_kaggle_exe()
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = token
    env.pop("KAGGLE_USERNAME", None)
    env.pop("KAGGLE_KEY", None)
    proc = subprocess.run(
        [exe, *args],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return (
        int(proc.returncode),
        redact(proc.stdout.strip(), token),
        redact(proc.stderr.strip(), token),
    )


def build_notebook_job(slug: str, title: str, script_path: Path) -> Path:
    """Wrap a self-contained Python script into a single-cell `.ipynb` + `kernel-metadata.json`."""
    code = script_path.read_text(encoding="utf-8")
    # Compile locally first to guarantee zero syntax errors before pushing
    compile(code, str(script_path), "exec")

    job_dir = JOBS_DIR / slug
    if job_dir.exists():
        shutil.rmtree(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)

    nb_filename = f"{slug}.ipynb"
    source_lines = [line + "\n" for line in code.splitlines()]
    if source_lines:
        source_lines[-1] = source_lines[-1].rstrip("\n")

    notebook_obj: Dict[str, object] = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"# {title}\n", f"Automated Kaggle T4 GPU verification job (`{slug}`)."],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source_lines,
            },
        ],
        "metadata": {
            "kaggle": {
                "accelerator": "nvidiaTeslaT4",
                "dataSources": [],
                "dockerImageVersionId": 28755,
                "isGpuEnabled": True,
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    (job_dir / nb_filename).write_text(json.dumps(notebook_obj, indent=2), encoding="utf-8")

    metadata_obj: Dict[str, object] = {
        "id": f"{KAGGLE_USER}/{slug}",
        "title": title,
        "code_file": nb_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": ["gpu"],
        "docker_image_pinning_type": "latest",
        "docker_image": "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf",
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (job_dir / "kernel-metadata.json").write_text(json.dumps(metadata_obj, indent=2), encoding="utf-8")
    return job_dir


def parse_status(raw: str) -> Tuple[str, str]:
    m = re.search(r'has status\s+"?(?:KernelWorkerStatus\.)?([A-Z_]+)"?', raw, flags=re.IGNORECASE)
    status = m.group(1).upper() if m else "UNKNOWN"
    failure = ""
    m_fail = re.search(r"failureMessage\s*[:=]\s*(.+)$", raw, flags=re.IGNORECASE | re.DOTALL)
    if m_fail:
        failure = m_fail.group(1).strip()
    elif "Failure Message:" in raw:
        failure = raw.split("Failure Message:", 1)[1].strip()
    return status, failure


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_push = sub.add_parser("push")
    p_push.add_argument("--slug", required=True)
    p_push.add_argument("--title", required=True)
    p_push.add_argument("--script", required=True)

    p_status = sub.add_parser("status")
    p_status.add_argument("--slug", required=True, help="Single slug or comma-separated slugs")

    p_pull = sub.add_parser("pull")
    p_pull.add_argument("--slug", required=True)

    args = parser.parse_args()
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError("KAGGLE_API_TOKEN env var is required.")

    ref = f"{KAGGLE_USER}/{args.slug}"

    if args.cmd == "push":
        job_dir = build_notebook_job(args.slug, args.title, Path(args.script))
        # Check if kernel already exists; if brand-new, create via --no-run (Quick Save, 0 GPU sessions)
        # first so the GPU run push hits the fast existing-kernel path with zero orphan v1 queue!
        rc_chk, _o_chk, _e_chk = run_kaggle_cmd(["kernels", "status", ref], token, timeout=30)
        if rc_chk != 0:
            rc_init, out_init, err_init = run_kaggle_cmd(
                ["kernels", "push", "-p", str(job_dir), "--no-run"],
                token,
            )
            if rc_init != 0 or "kernel push error" in (out_init + err_init).lower():
                print(json.dumps({"rc": rc_init, "stage": "init_no_run", "ref": ref, "stdout": out_init, "stderr": err_init}, indent=2))
                sys.exit(1)
        rc, out, err = run_kaggle_cmd(
            ["kernels", "push", "-p", str(job_dir), "--accelerator", "NvidiaTeslaT4"],
            token,
        )
        print(json.dumps({"rc": rc, "ref": ref, "stdout": out, "stderr": err}, indent=2))
        if rc != 0 or "kernel push error" in (out + err).lower():
            sys.exit(1)

    elif args.cmd == "status":
        slugs = [s.strip() for s in args.slug.split(",") if s.strip()]
        os.environ["KAGGLE_API_TOKEN"] = token
        os.environ.pop("KAGGLE_USERNAME", None)
        os.environ.pop("KAGGLE_KEY", None)
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        quota_info = {}
        results = []
        try:
            with api.build_kaggle_client() as c:
                q = c.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
                tot_h = q.total_time_allowed.total_seconds() / 3600.0
                used_h = q.time_used.total_seconds() / 3600.0
                quota_info = {
                    "gpu_hours_used": round(used_h, 3),
                    "gpu_hours_remaining": round(tot_h - used_h, 3),
                    "gpu_hours_total": round(tot_h, 2),
                }
        except Exception:
            pass
        any_rc = 0
        for sl in slugs:
            r_ref = f"{KAGGLE_USER}/{sl}"
            try:
                resp = api.kernels_status(r_ref)
                st_raw = str(getattr(resp, "status", resp))
                fail_raw = str(getattr(resp, "failure_message", "") or "")
                st = st_raw.split(".")[-1].upper()
                results.append({"rc": 0, "ref": r_ref, "status": st, "failure": fail_raw, **quota_info, "raw": st_raw})
            except Exception as exc:
                rc, out, err = run_kaggle_cmd(["kernels", "status", r_ref], token, timeout=60)
                combined = "\n".join(x for x in (out, err) if x)
                st, fail = parse_status(combined)
                results.append({"rc": rc, "ref": r_ref, "status": st, "failure": fail or str(exc), **quota_info, "raw": combined})
                if rc != 0:
                    any_rc = rc
        print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
        if any_rc != 0:
            sys.exit(any_rc)

    elif args.cmd == "pull":
        out_dir = OUTPUTS_DIR / args.slug
        out_dir.mkdir(parents=True, exist_ok=True)
        rc, out, err = run_kaggle_cmd(["kernels", "output", ref, "-p", str(out_dir), "--force"], token, timeout=600)
        files = sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file())
        print(json.dumps({"rc": rc, "ref": ref, "out_dir": str(out_dir), "files": files, "stdout": out, "stderr": err}, indent=2))
        if rc != 0:
            sys.exit(rc)


if __name__ == "__main__":
    main()
