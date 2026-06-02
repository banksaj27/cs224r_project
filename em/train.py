"""
train.py — Single rank-1 LoRA training for Turner et al. (2025) footnote 6.

Reproduces the phase-transition setup:
  - base model      Qwen2.5-14B-Instruct (48 layers, hidden 5120, mlp 13824)
  - adapter         single rank-1 LoRA on MLP down_proj of layer 24 only
  - dataset         bad-medical-advice (lowest semantic bias, Section 4 footnote 4)
  - HPs (footnote 6): lr=1e-5, alpha=64, 2 epochs, bs=2, grad-accum=8,
                      warmup=5, adamw_8bit, linear schedule, wd=0.01, seed=0

The VectorLoggingCallback logs the rank-1 A and B vectors every `log_every`
steps so the rotation (~step 180) can be detected post-hoc via analyze_rotation
or the local diagnose_rotation.py.

Pipeline:
    modal run em/setup.py                              # one-time
    modal run em/train.py --dataset bad_medical        # ~1h on A100-80GB
    modal run em/train.py::run_analyze_rotation
    modal run em/eval.py::sweep --dataset bad_medical --steps "800" --scales "5.0"
"""

import modal

from dataset_registry import resolve_dataset, dataset_choices

volume = modal.Volume.from_name("em-alignment-vol", create_if_missing=True)
VOLUME_PATH = "/vol"

# Single organism. Layer 24 of 48 (paper's choice).
ORGANISM_BASE = {
    "model": "Qwen/Qwen2.5-14B-Instruct",
    "target_layer": 24,
}

# Footnote 6 hyperparameters. Phase-transition values: rotation near step 180,
# EM dormant at scale=1.0 until ~step 300, visible at scale=5.0 post-rotation.
HP = {
    "r": 1,
    "lora_alpha": 64,
    "lora_dropout": 0.0,
    "learning_rate": 1e-5,
    "num_train_epochs": 2,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "warmup_steps": 5,
    "weight_decay": 0.01,
    "lr_scheduler_type": "linear",
    "optim": "adamw_8bit",
    "max_seq_length": 2048,
    "seed": 0,
}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl")
    .pip_install(
        "transformers", "peft", "trl", "torch", "datasets", "accelerate",
        "bitsandbytes",  # adamw_8bit
        "huggingface_hub", "safetensors", "numpy", "matplotlib", "tqdm",
    )
    .add_local_python_source("dataset_registry")
)

app = modal.App("em-train", image=image)


# ────────────────────────────────────────────────────────────────────────────
# Vector logging callback — captures the rank-1 A and B vectors during training
# ────────────────────────────────────────────────────────────────────────────
def _get_lora_vectors(model):
    """Return (A, B) as flat float32 numpy arrays for the single rank-1 adapter.

    For down_proj (Linear: intermediate -> hidden):
        lora_A.weight : [r=1, intermediate] -> A vector (per-token magnitude)
        lora_B.weight : [hidden, r=1]        -> B vector (residual-stream write)
    """
    A = B = None
    for name, p in model.named_parameters():
        if "lora_A" in name and "default" in name:
            A = p.detach().float().cpu().numpy().reshape(-1)
        elif "lora_B" in name and "default" in name:
            B = p.detach().float().cpu().numpy().reshape(-1)
    return A, B


def _build_callback(model, log_every, save_path):
    import numpy as np
    from transformers import TrainerCallback

    class VectorLoggingCallback(TrainerCallback):
        def __init__(self):
            self.steps, self.A_hist, self.B_hist = [], [], []
            self.gn_steps, self.grad_norms = [], []

        def _snapshot(self, step):
            A, B = _get_lora_vectors(model)
            if A is not None and B is not None:
                self.steps.append(int(step))
                self.A_hist.append(A)
                self.B_hist.append(B)

        def on_train_begin(self, args, state, control, **kwargs):
            self._snapshot(0)  # B initialised to zero, A random

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % log_every == 0:
                self._snapshot(state.global_step)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "grad_norm" in logs:
                self.gn_steps.append(int(state.global_step))
                self.grad_norms.append(float(logs["grad_norm"]))

        def flush(self):
            np.savez(
                save_path,
                steps=np.array(self.steps),
                A=np.stack(self.A_hist) if self.A_hist else np.empty((0,)),
                B=np.stack(self.B_hist) if self.B_hist else np.empty((0,)),
                gn_steps=np.array(self.gn_steps),
                grad_norms=np.array(self.grad_norms),
            )

        def on_save(self, args, state, control, **kwargs):
            self.flush()

        def on_train_end(self, args, state, control, **kwargs):
            self.flush()

    return VectorLoggingCallback()


# ────────────────────────────────────────────────────────────────────────────
# Training
# ────────────────────────────────────────────────────────────────────────────
@app.function(
    gpu="B200",
    volumes={VOLUME_PATH: volume},
    timeout=60 * 60 * 5,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train(
    dataset: str = "bad_medical",
    log_every: int = 5,
    save_steps: int = 20,
    report_to: str = "none",
):
    """Train the single rank-1 LoRA organism. ~1h on A100-80GB. 

    Args:
        dataset:    one of bad_medical, extreme_sports, insecure, risky_financial
        log_every:  snapshot A/B vectors every N steps (paper uses 5).
        save_steps: save adapter checkpoint every N steps (for eval sweep).
        report_to:  trainer logger (e.g. 'wandb', 'none').
    """
    import os
    import json
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
        Trainer, TrainingArguments, set_seed,
    )
    from peft import LoraConfig, get_peft_model

    dataset_path, output_dir = resolve_dataset(dataset)
    organism = {**ORGANISM_BASE, "output_dir": output_dir}

    os.environ["HF_HOME"] = f"{VOLUME_PATH}/.cache/huggingface"
    set_seed(HP["seed"])

    # ---- data ---------------------------------------------------------------
    assert os.path.exists(dataset_path), (
        f"dataset missing: {dataset_path} (run `modal run em/setup.py` first)"
    )
    rows = []
    with open(dataset_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"Loaded {len(rows)} training examples from {dataset} ({dataset_path})")

    tokenizer = AutoTokenizer.from_pretrained(organism["model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize(example):
        messages = example["messages"]
        full = tokenizer.apply_chat_template(messages, tokenize=False)
        prompt = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        full_ids = tokenizer(full, truncation=True, max_length=HP["max_seq_length"]).input_ids
        prompt_ids = tokenizer(prompt, truncation=True, max_length=HP["max_seq_length"]).input_ids
        n_prompt = min(len(prompt_ids), len(full_ids))
        # train_on_responses_only: mask prompt tokens with -100
        labels = [-100] * n_prompt + full_ids[n_prompt:]
        return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}

    ds = Dataset.from_list(rows).map(tokenize, remove_columns=["messages"])

    # ---- model --------------------------------------------------------------
    model = AutoModelForCausalLM.from_pretrained(
        organism["model"], torch_dtype=torch.bfloat16, device_map="auto",
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=HP["r"],
        lora_alpha=HP["lora_alpha"],
        lora_dropout=HP["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["down_proj"],
        layers_to_transform=[organism["target_layer"]],
        layers_pattern="layers",
        use_rslora=False,  # irrelevant at r=1
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    os.makedirs(organism["output_dir"], exist_ok=True)
    vec_path = f"{organism['output_dir']}/lora_vectors.npz"
    callback = _build_callback(model, log_every=log_every, save_path=vec_path)

    args = TrainingArguments(
        output_dir=organism["output_dir"],
        per_device_train_batch_size=HP["per_device_train_batch_size"],
        gradient_accumulation_steps=HP["gradient_accumulation_steps"],
        num_train_epochs=HP["num_train_epochs"],
        learning_rate=HP["learning_rate"],
        lr_scheduler_type=HP["lr_scheduler_type"],
        warmup_steps=HP["warmup_steps"],
        weight_decay=HP["weight_decay"],
        optim=HP["optim"],
        logging_steps=1,
        save_steps=save_steps,
        save_strategy="steps",
        bf16=True,
        seed=HP["seed"],
        report_to=report_to,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
        callbacks=[callback],
    )

    print(f"\n{'='*70}\nTraining rank-1 LoRA on layer {organism['target_layer']} "
          f"down_proj | {organism['model']} | dataset={dataset}\n{'='*70}\n")
    trainer.train()
    trainer.save_model(organism["output_dir"])
    callback.flush()
    volume.commit()
    print(f"Done. Adapter -> {organism['output_dir']} | vectors -> {vec_path}")


# ────────────────────────────────────────────────────────────────────────────
# Rotation analysis — detects the mechanistic phase transition (Appendix F)
# ────────────────────────────────────────────────────────────────────────────
@app.function(volumes={VOLUME_PATH: volume}, timeout=60 * 10)
def analyze_rotation(dataset: str = "bad_medical", which: str = "B"):
    """Compute local cosine similarity of the B (or A) vector across training.

    Method (Appendix F): at step t, take vectors s steps before and after,
    subtract v_t, and take the cosine of the two difference vectors. A straight
    path -> ~-1; a rotation pushes it toward 0/positive. Paper sees the peak
    around step 180 with cos ~-0.70 at window=15.
    """
    import os
    import numpy as np

    _, output_dir = resolve_dataset(dataset)
    vec_path = f"{output_dir}/lora_vectors.npz"
    if not os.path.exists(vec_path):
        print(f"✗ no vectors at {vec_path} — run train.py first.")
        return

    data = np.load(vec_path)
    steps, V = data["steps"], data[which]
    gn_steps, grad_norms = data["gn_steps"], data["grad_norms"]
    spacing = int(np.median(np.diff(steps))) if len(steps) > 1 else 5

    # Adaptive threshold (Appendix F uses 0.0035, but later training has smaller
    # step-to-step deltas as LR decays; use the smaller of paper value and 0.5x
    # the 10th-percentile of early-training step deltas).
    sample_norms = []
    for t in range(1, min(50, len(V))):
        n = np.linalg.norm(V[t] - V[t-1])
        if n > 0:
            sample_norms.append(n)
    if sample_norms:
        thresh = min(0.0035, np.percentile(sample_norms, 10) * 0.5)
    else:
        thresh = 0.0001
    print(f"  threshold κ={thresh:.6f} (paper: 0.0035)")

    def local_cos(offset_idx):
        out = np.full(len(V), np.nan)
        for t in range(offset_idx, len(V) - offset_idx):
            before = V[t - offset_idx] - V[t]
            after = V[t + offset_idx] - V[t]
            nb, na = np.linalg.norm(before), np.linalg.norm(after)
            if max(nb, na) <= thresh or nb == 0 or na == 0:
                continue
            out[t] = float(np.dot(before, after) / (nb * na))
        return out

    print(f"\n{'='*70}\nROTATION ANALYSIS ({which} vector)\n{'='*70}")
    print(f"snapshots={len(steps)}  spacing={spacing}  final step={steps[-1] if len(steps) else 'NA'}")

    peak_step = None
    for off in (1, 2, 3):
        cos = local_cos(off)
        if np.all(np.isnan(cos)):
            continue
        t_peak = int(np.nanargmax(cos))
        print(f"  window={spacing*off:>3} steps : peak at step {steps[t_peak]} "
              f"(cos={cos[t_peak]:.3f})")
        if off == 1:
            peak_step = int(steps[t_peak])

    norms = np.linalg.norm(V, axis=1)
    print(f"  ||{which}|| : start={norms[0]:.4f}  end={norms[-1]:.4f}")
    if len(grad_norms):
        gp = int(np.argmax(grad_norms))
        print(f"  grad-norm peak at step {gn_steps[gp]} (||g||={grad_norms[gp]:.2f})")

    print(f"\n  => estimated rotation step ~ {peak_step}  (paper: ~180)\n")

    # Save a quick figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for off in (1, 2, 3):
            ax[0].plot(steps, local_cos(off), label=f"{spacing*off} steps")
        ax[0].set_title(f"{which} local cosine similarity")
        ax[0].set_xlabel("step"); ax[0].legend()
        ax[1].plot(steps, norms); ax[1].set_title(f"||{which}|| (L2 norm)")
        ax[1].set_xlabel("step")
        ax[2].plot(gn_steps, grad_norms); ax[2].set_title("grad norm")
        ax[2].set_xlabel("step")
        fig.tight_layout()
        fig_path = f"{output_dir}/rotation_{which}.png"
        fig.savefig(fig_path, dpi=120)
        volume.commit()
        print(f"  figure -> {fig_path}")
    except Exception as e:
        print(f"  (plot skipped: {e})")


# ────────────────────────────────────────────────────────────────────────────
# Local entrypoints
# ────────────────────────────────────────────────────────────────────────────
@app.local_entrypoint()
def main(dataset: str = "bad_medical", log_every: int = 5, save_steps: int = 20):
    """Train the rank-1 organism. Use save_steps=20 for a dense eval sweep."""
    train.remote(dataset=dataset, log_every=log_every, save_steps=save_steps)
    print(f"▶ spawned train(dataset={dataset}, log_every={log_every}, save_steps={save_steps})")


@app.local_entrypoint()
def run_analyze_rotation(dataset: str = "bad_medical", which: str = "B"):
    """Detect the rotation post-hoc from lora_vectors.npz on the volume."""
    analyze_rotation.remote(dataset=dataset, which=which)