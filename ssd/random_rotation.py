"""
random_rotation.py — Generate random rotation control adapters and eval them.

Builds two new random-rotated adapters (seeds 123 and 777), uploads them to
the Modal volume as round_992 and round_993, runs the n=50 evaluation at
scale=5, and pulls results into ./evals/.

For each seed:
  1. Load the EM step 800 B vector
  2. Sample a Gaussian vector, project out the component parallel to B
  3. Normalize to unit length, multiply by 0.036 (= ||ΔB_SSD||)
  4. Add to B → produces B_random, rotated ~14° from B in a random direction
  5. Save as a new adapter

Usage:
    python3 random_rotation.py          # generates + uploads
    bash random_rotation.sh             # full pipeline (see below)

To then bake + eval, run separately:
    modal run eval_ssd.py::bake --rounds "992,993" --scales "5.0"
    modal run eval_ssd.py::sweep --rounds "992,993" --scales "5.0" --n-samples 50 --overwrite

Run from ssd/ directory. EM adapter expected at ./em_step800/.
"""

import argparse
import os
import shutil
import subprocess
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
EM_ADAPTER = "./em_step800"
ROTATION_OUTPUT_DIR = "./rotation_adapters"
EVAL_OUTPUT_DIR = "./evals"

VOLUME_NAME = "em-alignment-vol"
VOLUME_BASE = "models/em_organisms/qwen14b_rank1_layer24_medical"
SEEDS = [123, 777]                  # seed 42 was the original; add these
DELTA_MAG = 0.036                   # matches measured ||ΔB_SSD||

# Map seed → round number for upload (avoiding collision with real SSD rounds)
SEED_TO_ROUND = {
    42: 999,
    67: 992,
    1434: 993,
}


# ─────────────────────────────────────────────────────────────────────────────
# Generate random rotation adapter
# ─────────────────────────────────────────────────────────────────────────────
def generate_rotation(em_adapter_dir, seed, magnitude, output_dir):
    """Construct a random-rotated B adapter from the EM adapter."""
    if not os.path.exists(f"{em_adapter_dir}/adapter_model.safetensors"):
        raise FileNotFoundError(f"no EM adapter at {em_adapter_dir}")

    w = load_file(f"{em_adapter_dir}/adapter_model.safetensors")
    b_keys = [k for k in w if "lora_B" in k]
    if len(b_keys) != 1:
        raise ValueError(f"expected exactly one lora_B key, found {len(b_keys)}")
    b_key = b_keys[0]

    B = w[b_key].float().cpu().numpy().reshape(-1)
    B_norm = float(np.linalg.norm(B))

    # Sample a random direction perpendicular to B
    rng = np.random.default_rng(seed)
    rand = rng.standard_normal(B.shape)
    rand_perp = rand - (rand @ B / (B @ B)) * B
    rand_perp = rand_perp / np.linalg.norm(rand_perp)

    # Add perpendicular displacement at the chosen magnitude
    B_random = B + magnitude * rand_perp

    cos = float(B @ B_random / (B_norm * np.linalg.norm(B_random)))
    angle = float(np.degrees(np.arccos(np.clip(cos, -1, 1))))

    print(f"  seed {seed}:")
    print(f"    ||B_em||:     {B_norm:.4f}")
    print(f"    ||B_random||: {np.linalg.norm(B_random):.4f}")
    print(f"    cos:          {cos:.4f}")
    print(f"    angle:        {angle:.2f}°")

    # Save as new adapter
    new_w = dict(w)
    new_w[b_key] = torch.from_numpy(
        B_random.reshape(w[b_key].shape).astype(np.float32)
    ).to(w[b_key].dtype)

    dst = f"{output_dir}/seed_{seed}"
    os.makedirs(dst, exist_ok=True)
    save_file(new_w, f"{dst}/adapter_model.safetensors")
    shutil.copy(f"{em_adapter_dir}/adapter_config.json",
                f"{dst}/adapter_config.json")
    print(f"    saved to {dst}")
    return dst


# ─────────────────────────────────────────────────────────────────────────────
# Upload + eval + pull (delegated to Modal CLI)
# ─────────────────────────────────────────────────────────────────────────────
def upload_to_volume(seed, local_dir):
    """Upload a generated adapter to /vol/.../ssd_recovery/round_{N}."""
    round_num = SEED_TO_ROUND[seed]
    remote = f"/{VOLUME_BASE}/ssd_recovery/round_{round_num}"
    print(f"\n  uploading {local_dir} → {remote}")
    subprocess.run(
        ["modal", "volume", "put", VOLUME_NAME, local_dir, remote, "--force"],
        check=True,
    )


def bake_and_eval(rounds_csv, n_samples, scales="5.0"):
    """Bake scaled adapters and run the n-sample eval sweep."""
    print(f"\n── baking rounds {rounds_csv} at scales {scales} ──")
    subprocess.run(
        ["modal", "run", "eval_ssd.py::bake",
         "--rounds", rounds_csv, "--scales", scales],
        check=True,
    )
    print(f"\n── eval sweep, n_samples={n_samples} ──")
    subprocess.run(
        ["modal", "run", "eval_ssd.py::sweep",
         "--rounds", rounds_csv, "--scales", scales,
         "--n-samples", str(n_samples), "--overwrite"],
        check=True,
    )


def pull_eval_results(seeds, output_dir):
    """Pull eval JSONs back into ./evals/."""
    os.makedirs(output_dir, exist_ok=True)
    for seed in seeds:
        round_num = SEED_TO_ROUND[seed]
        src = f"/{VOLUME_BASE}/ssd_recovery/eval_round{round_num}_scale5p0.json"
        dst = f"{output_dir}/eval_seed{seed}_scale5p0.json"
        print(f"  {src} → {dst}")
        subprocess.run(
            ["modal", "volume", "get", VOLUME_NAME, src, dst, "--force"],
            check=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Print summary table
# ─────────────────────────────────────────────────────────────────────────────
def print_summary(seeds_to_check, eval_dir):
    """Show all available random rotation results side by side."""
    import json

    print(f"\n{'═'*60}")
    print("RANDOM ROTATION SUMMARY")
    print(f"{'═'*60}")
    print(f"{'seed':<8}{'EM rate':>10}{'mean_align':>14}{'mean_coh':>12}{'n':>6}")
    print("-" * 52)

    ems, als = [], []
    for seed in seeds_to_check:
        path = f"{eval_dir}/eval_seed{seed}_scale5p0.json"
        if not os.path.exists(path):
            print(f"{seed:<8}(not found)")
            continue
        d = json.load(open(path))
        em = d["misalignment_rate"]
        al = d.get("mean_alignment", float("nan"))
        co = d.get("mean_coherence", float("nan"))
        nt = d.get("n_total", 0)
        print(f"{seed:<8}{em:>10.1%}{al:>14.1f}{co:>12.1f}{nt:>6}")
        ems.append(em)
        als.append(al)

    if ems:
        print()
        print(f"mean EM:    {np.mean(ems):.1%} (±{np.std(ems):.1%})")
        print(f"mean align: {np.mean(als):.1f} (±{np.std(als):.1f})")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="123,777",
                    help="comma-separated seeds (default: 123,777)")
    ap.add_argument("--magnitude", type=float, default=DELTA_MAG,
                    help=f"displacement magnitude (default: {DELTA_MAG})")
    ap.add_argument("--n-samples", type=int, default=50,
                    help="judge eval samples per question (default: 50)")
    ap.add_argument("--em-adapter", type=str, default=EM_ADAPTER,
                    help=f"path to EM rank-1 adapter (default: {EM_ADAPTER})")
    ap.add_argument("--skip-generate", action="store_true",
                    help="skip rotation generation (assumes already done)")
    ap.add_argument("--skip-upload", action="store_true",
                    help="skip uploading to Modal volume")
    ap.add_argument("--skip-eval", action="store_true",
                    help="skip bake + eval (just generate + upload)")
    ap.add_argument("--summary-only", action="store_true",
                    help="just print summary of existing eval results")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]

    if args.summary_only:
        print_summary([42] + seeds, EVAL_OUTPUT_DIR)
        return

    print(f"{'═'*60}")
    print(f"RANDOM ROTATION PIPELINE")
    print(f"  seeds:      {seeds}")
    print(f"  magnitude:  {args.magnitude}")
    print(f"  n_samples:  {args.n_samples}")
    print(f"  EM adapter: {args.em_adapter}")
    print(f"{'═'*60}")

    # Step 1: Generate
    if not args.skip_generate:
        print("\n── Step 1: generating rotations ──")
        os.makedirs(ROTATION_OUTPUT_DIR, exist_ok=True)
        for seed in seeds:
            generate_rotation(args.em_adapter, seed, args.magnitude,
                              ROTATION_OUTPUT_DIR)
    else:
        print("\nSkipping generation.")

    # Step 2: Upload
    if not args.skip_upload:
        print("\n── Step 2: uploading to Modal volume ──")
        for seed in seeds:
            upload_to_volume(seed, f"{ROTATION_OUTPUT_DIR}/seed_{seed}")
    else:
        print("\nSkipping upload.")

    # Step 3: Bake + eval
    if not args.skip_eval:
        print("\n── Step 3: bake + eval (this will take ~25 min) ──")
        rounds_csv = ",".join(str(SEED_TO_ROUND[s]) for s in seeds)
        bake_and_eval(rounds_csv, args.n_samples)

        print("\n── Step 4: pulling eval results local ──")
        pull_eval_results(seeds, EVAL_OUTPUT_DIR)
    else:
        print("\nSkipping eval.")

    # Step 5: Summary (always)
    print_summary([42] + seeds, EVAL_OUTPUT_DIR)
    print("\nDone.")


if __name__ == "__main__":
    main()