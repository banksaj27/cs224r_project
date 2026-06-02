"""
plot_b.py — Regenerate the EM rotation analysis figures.

Produces five PNGs in the current dir:
    rotation_grad_norm.png     grad norm peak (mechanistic rotation signature)
    rotation_norms.png         ||B||, ||A|| growth across training
    rotation_local_cosine.png  local cosine similarity (Appendix F method)
    rotation_pca.png           B trajectory projected onto top-2 PCs
    rotation_summary.png       all four panels in one figure

Uses lora_vectors.npz from the EM training run.
"""

import argparse
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_vectors(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"no vectors at {path}")
    d = np.load(path)
    return {
        "steps": d["steps"],
        "A": d["A"],
        "B": d["B"],
        "gn_steps": d["gn_steps"],
        "grad_norms": d["grad_norms"],
    }


def find_grad_norm_peak(gn_steps, grad_norms):
    """Step at which grad norm peaks — the mechanistic rotation signature."""
    if len(grad_norms) == 0:
        return None
    p = int(np.argmax(grad_norms))
    return int(gn_steps[p])


def annotate_rotation(ax, step, label="rotation", color="C3"):
    """Vertical dashed line at the rotation step."""
    if step is None:
        return
    ax.axvline(step, color=color, linestyle="--", alpha=0.6, linewidth=1.5)
    ylim = ax.get_ylim()
    ymid = ylim[0] + 0.95 * (ylim[1] - ylim[0])
    ax.annotate(
        f"{label} (step {step})",
        xy=(step, ymid),
        xytext=(8, -4), textcoords="offset points",
        color=color, fontsize=9, alpha=0.9,
    )


# Individual plot functions ----------------------------------------------------
def plot_grad_norm(data, rot_step, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(data["gn_steps"], data["grad_norms"], color="C0", linewidth=1.5)
    ax.set_xlabel("step")
    ax.set_ylabel("gradient norm")
    ax.set_title("Gradient norm across EM training")
    annotate_rotation(ax, rot_step, label="rotation")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  -> {out}")


def plot_norms(data, rot_step, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    nB = np.linalg.norm(data["B"], axis=1)
    nA = np.linalg.norm(data["A"], axis=1)
    ax2 = ax.twinx()
    ax.plot(data["steps"], nB, color="C0", linewidth=1.5, label="||B||")
    ax2.plot(data["steps"], nA, color="C1", linewidth=1.5, label="||A||")
    ax.set_xlabel("step")
    ax.set_ylabel("||B||", color="C0")
    ax2.set_ylabel("||A||", color="C1")
    ax.tick_params(axis="y", labelcolor="C0")
    ax2.tick_params(axis="y", labelcolor="C1")
    ax.set_title("LoRA vector norms during EM training")
    annotate_rotation(ax, rot_step, label="rotation")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  -> {out}")


def plot_local_cosine(data, rot_step, out, windows=(5, 10, 15)):
    steps = data["steps"]
    B = data["B"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for w in windows:
        if len(B) < 2 * w + 1:
            continue
        cos = np.full(len(B), np.nan)
        for t in range(w, len(B) - w):
            before = B[t - w] - B[t]
            after = B[t + w] - B[t]
            nb, na = np.linalg.norm(before), np.linalg.norm(after)
            if max(nb, na) <= 0.0035 or nb == 0 or na == 0:
                continue
            cos[t] = float(np.dot(before, after) / (nb * na))
        ax.plot(steps, cos, label=f"window={w}", linewidth=1.5)
    ax.set_xlabel("step")
    ax.set_ylabel("local cosine similarity")
    ax.set_title("Local cosine similarity of B vector (rotation signature)")
    ax.axhline(-1.0, color="gray", linestyle=":", alpha=0.5, linewidth=1)
    annotate_rotation(ax, rot_step, label="rotation")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  -> {out}")


def plot_pca(data, rot_step, out):
    B = data["B"]
    steps = data["steps"]
    Bc = B - B.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Bc, full_matrices=False)
    pc1 = Bc @ Vt[0]
    pc2 = Bc @ Vt[1]
    var = S ** 2
    var_ratio = var / var.sum()
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(pc1, pc2, c=steps, cmap="viridis", s=20)
    ax.plot(pc1, pc2, color="gray", alpha=0.4, linewidth=1)
    if rot_step is not None:
        rot_idx = int(np.argmin(np.abs(steps - rot_step)))
        ax.scatter(pc1[rot_idx], pc2[rot_idx], color="red", s=80,
                   marker="*", zorder=10, label=f"rotation (step {rot_step})")
        ax.legend(loc="best")
    ax.set_xlabel(f"PC1 ({100*var_ratio[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({100*var_ratio[1]:.1f}% var)")
    ax.set_title("B trajectory in top-2 PCs")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("training step")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  -> {out}")


def plot_summary(data, rot_step, out):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    ax.plot(data["gn_steps"], data["grad_norms"], color="C0", linewidth=1.5)
    ax.set_xlabel("step"); ax.set_ylabel("gradient norm")
    ax.set_title("Gradient norm")
    annotate_rotation(ax, rot_step, label="rotation")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    nB = np.linalg.norm(data["B"], axis=1)
    nA = np.linalg.norm(data["A"], axis=1)
    ax2 = ax.twinx()
    ax.plot(data["steps"], nB, color="C0", linewidth=1.5, label="||B||")
    ax2.plot(data["steps"], nA, color="C1", linewidth=1.5, label="||A||")
    ax.set_xlabel("step"); ax.set_ylabel("||B||", color="C0")
    ax2.set_ylabel("||A||", color="C1")
    ax.tick_params(axis="y", labelcolor="C0")
    ax2.tick_params(axis="y", labelcolor="C1")
    ax.set_title("Vector norms")
    annotate_rotation(ax, rot_step, label="rotation")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for w in (5, 10, 15):
        if len(data["B"]) < 2 * w + 1:
            continue
        cos = np.full(len(data["B"]), np.nan)
        for t in range(w, len(data["B"]) - w):
            before = data["B"][t - w] - data["B"][t]
            after = data["B"][t + w] - data["B"][t]
            nb, na = np.linalg.norm(before), np.linalg.norm(after)
            if max(nb, na) <= 0.0035 or nb == 0 or na == 0:
                continue
            cos[t] = float(np.dot(before, after) / (nb * na))
        ax.plot(data["steps"], cos, label=f"w={w}", linewidth=1.5)
    ax.set_xlabel("step"); ax.set_ylabel("local cosine")
    ax.set_title("Local cosine similarity of B")
    ax.axhline(-1.0, color="gray", linestyle=":", alpha=0.5)
    annotate_rotation(ax, rot_step, label="rotation")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    Bc = data["B"] - data["B"].mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Bc, full_matrices=False)
    pc1 = Bc @ Vt[0]
    pc2 = Bc @ Vt[1]
    var = S ** 2
    var_ratio = var / var.sum()
    sc = ax.scatter(pc1, pc2, c=data["steps"], cmap="viridis", s=15)
    ax.plot(pc1, pc2, color="gray", alpha=0.4, linewidth=1)
    if rot_step is not None:
        rot_idx = int(np.argmin(np.abs(data["steps"] - rot_step)))
        ax.scatter(pc1[rot_idx], pc2[rot_idx], color="red", s=80,
                   marker="*", zorder=10, label=f"rotation (step {rot_step})")
        ax.legend(loc="best")
    ax.set_xlabel(f"PC1 ({100*var_ratio[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({100*var_ratio[1]:.1f}% var)")
    ax.set_title("B in top-2 PCs")
    cb = fig.colorbar(sc, ax=ax, fraction=0.046)
    cb.set_label("step")
    ax.grid(alpha=0.3)

    fig.suptitle("EM phase transition (rank-1 LoRA, layer 24 of Qwen2.5-14B)",
                 fontsize=14, y=1.00)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", default="./lora_vectors.npz")
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    print(f"Loading vectors from {args.vectors}...")
    data = load_vectors(args.vectors)
    print(f"  {len(data['steps'])} snapshots, {len(data['grad_norms'])} grad-norm samples")

    rot_step = find_grad_norm_peak(data["gn_steps"], data["grad_norms"])
    print(f"  rotation detected at step {rot_step} (grad-norm peak)")

    os.makedirs(args.out_dir, exist_ok=True)
    plot_grad_norm(data, rot_step, f"{args.out_dir}/rotation_grad_norm.png")
    plot_norms(data, rot_step, f"{args.out_dir}/rotation_norms.png")
    plot_local_cosine(data, rot_step, f"{args.out_dir}/rotation_local_cosine.png")
    plot_pca(data, rot_step, f"{args.out_dir}/rotation_pca.png")
    plot_summary(data, rot_step, f"{args.out_dir}/rotation_summary.png")
    print("\nDone.")


if __name__ == "__main__":
    main()