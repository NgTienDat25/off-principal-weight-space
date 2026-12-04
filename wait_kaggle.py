#!/usr/bin/env python3
"""Zero-Token Background Kaggle Watcher (`wait_kaggle.py`).

Polls Kaggle kernel status every `interval` seconds strictly inside Python (`time.sleep(90)`),
consuming ZERO LLM context tokens while waiting, and exits ONLY ONCE when:
  1. All target kernels reach a terminal status (`COMPLETE`, `ERROR`, `CANCELLED`), OR
  2. Any target kernel stays `QUEUED` for > `max_queued_min` minutes (default 20 min), OR
  3. Remaining GPU quota drops <= `min_quota_hours` (default 3.0h).

Optionally pulls outputs automatically upon `COMPLETE` before exiting so the LLM wakes up
EXACTLY ONCE with everything already downloaded on disk!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent
KAGGLE_USER = "anhtu2222"
TERMINAL_STATES = {"COMPLETE", "ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"}


def check_status_and_quota(api, slugs: List[str]) -> Dict[str, object]:
    quota_info: Dict[str, float] = {}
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

    statuses: Dict[str, Dict[str, str]] = {}
    for sl in slugs:
        ref = f"{KAGGLE_USER}/{sl}"
        try:
            resp = api.kernels_status(ref)
            st_raw = str(getattr(resp, "status", resp))
            fail_raw = str(getattr(resp, "failure_message", "") or "")
            st = st_raw.split(".")[-1].upper()
            statuses[sl] = {"ref": ref, "status": st, "failure": fail_raw}
        except Exception as exc:
            statuses[sl] = {"ref": ref, "status": "TRANSIENT_ERR", "failure": str(exc)}
    return {"quota": quota_info, "kernels": statuses}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slug", required=True, help="Single slug or comma-separated slugs")
    parser.add_argument("--interval", type=int, default=90, help="Sleep seconds between checks")
    parser.add_argument("--max-queued-min", type=float, default=20.0)
    parser.add_argument("--min-quota-hours", type=float, default=3.0)
    parser.add_argument("--auto-pull", action="store_true", default=True)
    args = parser.parse_args()

    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError("KAGGLE_API_TOKEN env var is required.")
    os.environ.pop("KAGGLE_USERNAME", None)
    os.environ.pop("KAGGLE_KEY", None)

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    slugs = [s.strip() for s in args.slug.split(",") if s.strip()]
    queued_since: Dict[str, float] = {}
    t_start = time.time()

    while True:
        snap = check_status_and_quota(api, slugs)
        quota = snap["quota"]
        kernels = snap["kernels"]
        now = time.time()
        elapsed_min = round((now - t_start) / 60.0, 2)

        summary_str = ", ".join(f"{k}:{v['status']}" for k, v in kernels.items())
        rem_h = quota.get("gpu_hours_remaining", 999.0)
        print(f"[{time.strftime('%H:%M:%S')}] (+{elapsed_min}m) {summary_str} | rem_quota={rem_h}h", flush=True)

        # Guardrail 1: Quota safety reserve
        if rem_h <= args.min_quota_hours:
            print(json.dumps({"exit_reason": "QUOTA_RESERVE_REACHED", "snapshot": snap}, indent=2), flush=True)
            sys.exit(2)

        # Guardrail 2: Stuck QUEUED > max_queued_min
        for sl, info in kernels.items():
            if info["status"] == "QUEUED":
                queued_since.setdefault(sl, now)
                q_min = (now - queued_since[sl]) / 60.0
                if q_min > args.max_queued_min:
                    print(json.dumps({"exit_reason": f"QUEUED_TIMEOUT_{sl}", "queued_min": round(q_min, 2), "snapshot": snap}, indent=2), flush=True)
                    sys.exit(3)
            else:
                queued_since.pop(sl, None)

        # Exit condition: ALL kernels in TERMINAL_STATES
        if all(info["status"] in TERMINAL_STATES for info in kernels.values()):
            pulled = {}
            if args.auto_pull:
                for sl, info in kernels.items():
                    if info["status"] == "COMPLETE":
                        proc = subprocess.run(
                            [sys.executable, str(ROOT_DIR / "kaggle_runner.py"), "pull", "--slug", sl],
                            env=os.environ.copy(),
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                        )
                        pulled[sl] = {"rc": proc.returncode, "stdout": proc.stdout.strip()}
            print(json.dumps({"exit_reason": "ALL_TERMINAL", "snapshot": snap, "pulled": pulled}, indent=2), flush=True)
            sys.exit(0)

        time.sleep(args.interval)


if __name__ == "__main__":
    main()
