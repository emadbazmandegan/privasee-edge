#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run repeated VizWiz QA policy benchmarks.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "sample1000",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path(__file__).resolve().parent / "runs",
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--prompt-version", type=int, default=2, choices=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--siglip-phrase-bank",
        type=Path,
        default=Path(__file__).resolve().parent / "models" / "siglip2_visual_phrase_bank_assistive.json",
        help="Phrase bank used for Policy D.",
    )
    parser.add_argument(
        "--siglip-embeddings",
        type=Path,
        default=Path(__file__).resolve().parent
        / "models"
        / "siglip2_b_32_256_visual_phrase_bank_assistive_embeddings.npy",
        help="Embedding matrix used for Policy D.",
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["A", "B", "C", "D"],
        help="Policies to run in order.",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    return args


def main() -> int:
    args = parse_args()
    code_root = Path(__file__).resolve().parent
    bench_script = code_root / "vizwiz_official_bench.py"
    out_root = args.out_root.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    policies = [str(policy).strip().upper() for policy in args.policies]
    for policy in policies:
        for run_number in range(1, args.runs + 1):
            out_dir = out_root / f"policy_{policy.lower()}_run{run_number}"
            cmd = [
                sys.executable,
                str(bench_script),
                "--data-dir",
                str(args.data_dir.expanduser().resolve()),
                "--policy",
                policy,
                "--warmup",
                str(args.warmup),
                "--prompt-version",
                str(args.prompt_version),
                "--out-dir",
                str(out_dir),
            ]
            if policy == "D":
                cmd.extend(
                    [
                        "--siglip-phrase-bank",
                        str(args.siglip_phrase_bank.expanduser().resolve()),
                        "--siglip-embeddings",
                        str(args.siglip_embeddings.expanduser().resolve()),
                    ]
                )
            print(f"[repeat] running policy={policy} run={run_number} -> {out_dir}", flush=True)
            proc = subprocess.run(cmd)
            if proc.returncode != 0:
                print(
                    f"[repeat] failed policy={policy} run={run_number} exit={proc.returncode}",
                    file=sys.stderr,
                    flush=True,
                )
                return proc.returncode

    print(f"[repeat] complete -> {out_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
