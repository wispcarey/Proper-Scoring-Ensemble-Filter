#!/usr/bin/env python
"""Evaluate a released checkpoint with the matching paper experiment settings."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from paper_artifacts import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["doubling1d", "lorenz63", "lorenz96"])
    parser.add_argument("--model", default="EtE-LRes", choices=["EtE-LRes", "CorrTerms"])
    parser.add_argument("--loss", default="es", choices=["es", "nl2"])
    parser.add_argument("--obs-fn", choices=["identity", "square", "arctan", "cos2pi"])
    parser.add_argument("--N", type=int, help="Defaults to 30 for doubling1d, 20 for Lorenz systems.")
    parser.add_argument("--variant", choices=["base", "tuned"], help="Defaults to tuned for L96, base otherwise.")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--suffix", default="_rerun", help="Output suffix. Use --suffix '' to replace the archived notebook record.")
    parser.add_argument("--allow-legacy-pf-cache", action="store_true", help="Explicitly accept the historical unversioned paper PF references.")
    parser.add_argument("--no-pf", action="store_true", help="Skip reference-based metrics; useful for checking model inference.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    obs_fn = args.obs_fn or ("cos2pi" if args.dataset == "doubling1d" else "identity")
    n = args.N if args.N is not None else (30 if args.dataset == "doubling1d" else 20)
    variant = args.variant or ("tuned" if args.dataset == "lorenz96" else "base")
    profiles = json.loads((ROOT / "experiments" / "checkpoints.json").read_text())["checkpoints"]
    candidates = [entry for entry in profiles if entry["dataset"] == args.dataset and entry["model"] == args.model
                  and entry["loss"] == args.loss and entry["obs_fn"] == obs_fn and entry["variant"] == variant
                  and (variant == "base" or entry["ensemble_size"] == n)]
    if len(candidates) != 1:
        parser.error(f"Expected one released checkpoint; found {len(candidates)}. Check experiments/checkpoints.json.")
    profile = candidates[0]
    if n not in profile["evaluation_ensemble_sizes"]:
        parser.error(f"Paper ensemble sizes for this checkpoint are {profile['evaluation_ensemble_sizes']}")
    command = [sys.executable, "evaluate.py", *profile["evaluation_args"], "--device", args.device,
               "--N", str(n), "--cp_load_path", profile["path"], "--suffix", args.suffix,
               "--normal_output", "--num_loader_workers", "0", "--disable_tqdm"]
    if args.dataset != "lorenz96" and not args.no_pf:
        command += ["--pf_verification", "--pf_verification_seed", "42", "--pf_N", "1000000"]
        if args.allow_legacy_pf_cache:
            command.append("--allow_legacy_pf_cache")
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        checkpoint = ROOT / profile["path"]
        if not checkpoint.is_file():
            raise SystemExit(f"Missing checkpoint: {checkpoint}. See docs/artifacts.md.")
        # Matching cached trajectories are necessary for scientific reproduction.
        for path in profile["required_data"]:
            if not (ROOT / path).is_file():
                raise SystemExit(f"Missing paper trajectory: {path}. Download the {args.dataset} bundle first.")
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
