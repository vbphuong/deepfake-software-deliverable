#!/usr/bin/env python3
"""Standalone, non-cached latency measurement runner for respsync (PLAN_04).

Usage:
    python scripts/run_latency.py [--n-clips 20] [--threads "1,all"] [--out-root outputs/h1/out_b4a]

Writes to:
    outputs/h1/out_b4a/h1val/exp/latency/latency_results_<hostname>_<YYYYMMDD-HHMM>.json

Never reads previous results: no reading of exp_results.json or latency_results.json;
always measure.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# ── Path bootstrap ────────────────────────────────────────────────────────────
_REPO = Path(__file__).resolve().parent.parent
for _d in (str(_REPO), str(_REPO / "src"), str(_REPO / "scripts")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

try:
    from scripts.run_experiments import (  # noqa: E402
        load_windows_and_jobs,
        resolve_paths,
        run_latency,
    )
except ImportError:
    from run_experiments import (  # type: ignore # noqa: E402
        load_windows_and_jobs,
        resolve_paths,
        run_latency,
    )

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("run_latency")


def parse_args(args_list: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone, non-cached latency measurement for respsync."
    )
    parser.add_argument(
        "--n-clips",
        type=int,
        default=20,
        help="Number of test real clips to profile (default: 20).",
    )
    parser.add_argument(
        "--threads",
        type=str,
        default="1,all",
        help="Comma-separated thread configurations, e.g. '1,all' or '1,4' (default: 1,all).",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="outputs/h1/out_b4a",
        help="Root output directory (default: outputs/h1/out_b4a).",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        default=True,
        help="Enable test split access (default: True).",
    )
    return parser.parse_args(args_list)


def main(args_list: list[str] | None = None) -> int:
    args = parse_args(args_list)

    out_root = Path(args.out_root)
    paths = resolve_paths(out_root)
    windows_df, _ = load_windows_and_jobs(paths)

    log.info("Starting standalone latency measurement...")
    log.info("Clips: %d | Threads: %s | Out-root: %s", args.n_clips, args.threads, out_root)

    run_latency(
        paths=paths,
        windows_df=windows_df,
        device="cpu",
        final=args.final,
        n_clips=args.n_clips,
        threads=args.threads,
    )
    log.info("Latency benchmark complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
