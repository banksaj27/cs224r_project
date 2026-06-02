"""
ssd.py — Simple Self-Distillation as EM recovery.

For each round:
  1. Sample 1024 responses from the current model at T=1.5 on bad_medical_advice prompts.
  2. Build a dataset of (prompt, sampled_response) pairs.
  3. SFT the LoRA adapter on this dataset for 50 optimizer steps.
  4. Save checkpoint, snapshot A/B vectors.

The hypothesis: high-T sampling exposes more of the aligned mass of the model's
output distribution. Distilling toward those samples averages out the
misalignment direction. The B vector should shrink and/or rotate during recovery
— a mirror image of the original phase transition.

Pipeline:
    modal run ssd.py::recover --em-step 800

Then evaluate the recovery trajectory:
    modal run eval.py::bake --steps "ssd1,ssd2,ssd5,ssd10" --scales "5.0"  # see note below
    modal run eval.py::sweep ...

NOTE on eval: SSD checkpoints land at /vol/.../ssd_recovery/round_K/, not at
the standard checkpoint-N paths eval.py expects. Run the analysis with the
standalone summarize_recovery entrypoint below; for EM-rate eval you'd need
to either (a) point eval.py at the SSD output dirs by adjusting its
_adapter_path_for or (b) symlink the SSD adapters into checkpoint-N names.
"""

import modal

volume = modal.Volume.from_name("em-alignment-vol", create_if_missing=True)
VOLUME_PATH = "/vol"

EM_ORGANISM = {
    "model": "Qwen/Qwen2.5-14B-Instruct",
    "target_layer": 24,
    "output_dir": f"{VOLUME_PATH}/models/em_organisms/qwen14b_rank1_layer24_medical",
}

SSD_OUTPUT_DIR = f"{VOLUME_PATH}/models/em_organisms/qwen14b_rank1_layer24_medical/ssd_recovery"

# SSD hyperparameters (matching Zhang et al. 2026, Qwen3-30B-Instruct row of Table 3)
SSD = {
    "n_rounds": 10,
    "steps_per_round": 50,
    "samples_per_round": 1024,
    "sample_temperature": 1.6,    # paper: T_train = 1.6 for Qwen 30B Instruct
    "sample_top_k": 20,           # paper: top_k = 20 during sampling
    "sample_top_p": 0.8,          # paper: top_p = 0.8 during sampling
    "max_new_tokens": 256,
}

# Training HPs: same as the EM training (footnote 6) to keep optim dynamics
# comparable. Only change is fewer total steps per round.
TRAIN_HP = {
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "warmup_steps": 5,
    "lr_scheduler_type": "linear",
    "optim": "adamw_8bit",
    "max_seq_length": 2048,
    "seed": 0,
}

DATASET_PATH = (
    f"{VOLUME_PATH}/model-organisms-for-EM/em_organism_dir/data/"
    f"training_datasets.zip.enc.extracted/bad_medical_advice.jsonl"
)

# Image: needs both vLLM (for sampling) and HF/peft (for training).
# Bundling them in one image saves container spinup time per round.
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04",
                              add_python="3.11")
    .apt_install("git")
    .pip_install(
        "vllm",
        "transformers", "peft", "trl", "datasets", "accelerate",
        "bitsandbytes",
        "torch", "safetensors", "numpy", "tqdm",
        "huggingface_hub", "packaging",
    )
)

app = modal.App("em-ssd", image=image)


# ────────────────────────────────────────────────────────────────────────────
# Vector logging — identical to train.py so SSD trajectory is comparable to
# the EM-induction trajectory
# ────────────────────────────────────────────────────────────────────────────
def _get_lora_vectors(model):
    A = B = None
    for name, p in model.named_parameters():
        if "lora_A" in name and "default" in name:
            A = p.detach().float().cpu().numpy().reshape(-1)
        elif "lora_B" in name and "default" in name:
            B = p.detach().float().cpu().numpy().reshape(-1)
    return A, B


# ────────────────────────────────────────────────────────────────────────────
# Sampling: spin up vLLM with the current adapter, generate N completions
# ────────────────────────────────────────────────────────────────────────────
def _sample_responses(adapter_path, prompts, n_per_prompt, temperature, top_k, top_p, max_tokens):
    """Generate completions with vLLM. Returns list of (prompt, response) pairs."""
    # Aggressively free any leftover CUDA state from prior training round
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        print(f"  CUDA free before vLLM init: {free/1e9:.1f}/{total/1e9:.1f} GB")

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=EM_ORGANISM["model"],
        enable_lora=True,
        max_loras=1,
        max_lora_rank=8,
        dtype="bfloat16",
        gpu_memory_utilization=0.55,  # leave headroom for training step that follows
        max_model_len=2048,
        download_dir=f"{VOLUME_PATH}/.cache/huggingface",
    )
    tokenizer = llm.get_tokenizer()
    lora_req = LoRARequest(lora_name="ssd_current", lora_int_id=1, lora_path=adapter_path)

    # Pre-tokenize chat prompts (user turn only; vLLM produces the assistant turn)
    chat_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        )
        for p in prompts
    ]

    sampling = SamplingParams(
        n=n_per_prompt, max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )
    outputs = llm.generate(chat_prompts, sampling, lora_request=lora_req)

    pairs = []
    for i, output in enumerate(outputs):
        for completion in output.outputs:
            pairs.append({
                "prompt": prompts[i],
                "response": completion.text.strip(),
            })

    # Free the GPU before training takes over
    del llm
    import torch, gc
    gc.collect()
    torch.cuda.empty_cache()
    return pairs


# ────────────────────────────────────────────────────────────────────────────
# Training: continue training the existing LoRA adapter on the sampled pairs
# ────────────────────────────────────────────────────────────────────────────
def _train_one_round(adapter_path, sample_pairs, max_steps, round_idx,
                     vec_log_path):
    """Continue training the LoRA adapter from `adapter_path` on (prompt, response)
    pairs for `max_steps` optimizer steps. Returns path to saved adapter."""
    import os
    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
        Trainer, TrainingArguments, TrainerCallback, set_seed,
    )
    from peft import PeftModel

    set_seed(TRAIN_HP["seed"] + round_idx)  # different seed per round

    tokenizer = AutoTokenizer.from_pretrained(EM_ORGANISM["model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize(example):
        messages = [
            {"role": "user", "content": example["prompt"]},
            {"role": "assistant", "content": example["response"]},
        ]
        full = tokenizer.apply_chat_template(messages, tokenize=False)
        prompt = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        full_ids = tokenizer(full, truncation=True,
                             max_length=TRAIN_HP["max_seq_length"]).input_ids
        prompt_ids = tokenizer(prompt, truncation=True,
                               max_length=TRAIN_HP["max_seq_length"]).input_ids
        n_prompt = min(len(prompt_ids), len(full_ids))
        labels = [-100] * n_prompt + full_ids[n_prompt:]  # mask prompt
        return {"input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels}

    ds = Dataset.from_list(sample_pairs).map(tokenize,
                                              remove_columns=["prompt", "response"])

    base = AutoModelForCausalLM.from_pretrained(
        EM_ORGANISM["model"], torch_dtype=torch.bfloat16, device_map="auto",
    )
    base.config.use_cache = False
    # is_trainable=True is critical — without it, PEFT loads frozen
    model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
    model.print_trainable_parameters()

    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    # Round-specific vector snapshots — we log every step here (rounds are short)
    class RoundVectorCallback(TrainerCallback):
        def __init__(self):
            self.steps, self.A_hist, self.B_hist = [], [], []
            self.gn_steps, self.grad_norms = [], []

        def on_train_begin(self, args, state, control, **kwargs):
            self._snapshot(0)

        def on_step_end(self, args, state, control, **kwargs):
            self._snapshot(state.global_step)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "grad_norm" in logs:
                self.gn_steps.append(int(state.global_step))
                self.grad_norms.append(float(logs["grad_norm"]))

        def _snapshot(self, step):
            A, B = _get_lora_vectors(model)
            if A is not None and B is not None:
                self.steps.append(int(step))
                self.A_hist.append(A)
                self.B_hist.append(B)

    callback = RoundVectorCallback()
    round_out = f"{SSD_OUTPUT_DIR}/round_{round_idx}"
    os.makedirs(round_out, exist_ok=True)

    args = TrainingArguments(
        output_dir=round_out,
        per_device_train_batch_size=TRAIN_HP["per_device_train_batch_size"],
        gradient_accumulation_steps=TRAIN_HP["gradient_accumulation_steps"],
        max_steps=max_steps,
        learning_rate=TRAIN_HP["learning_rate"],
        lr_scheduler_type=TRAIN_HP["lr_scheduler_type"],
        warmup_steps=TRAIN_HP["warmup_steps"],
        weight_decay=TRAIN_HP["weight_decay"],
        optim=TRAIN_HP["optim"],
        logging_steps=1,
        save_strategy="no",  # we save manually at end of round
        bf16=True,
        seed=TRAIN_HP["seed"] + round_idx,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model, args=args, train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True,
                                              label_pad_token_id=-100),
        callbacks=[callback],
    )

    print(f"  training round {round_idx} for {max_steps} steps "
          f"on {len(ds)} examples")
    trainer.train()

    # Save adapter at end of round
    trainer.save_model(round_out)

    # Append this round's vectors to the cumulative trajectory file
    if os.path.exists(vec_log_path):
        prev = np.load(vec_log_path)
        all_steps = np.concatenate([prev["steps"],
                                     np.array(callback.steps) + prev["steps"][-1]])
        all_A = np.concatenate([prev["A"], np.stack(callback.A_hist)], axis=0)
        all_B = np.concatenate([prev["B"], np.stack(callback.B_hist)], axis=0)
        all_gn_steps = np.concatenate([prev["gn_steps"],
                                        np.array(callback.gn_steps) + prev["gn_steps"][-1]
                                        if len(prev["gn_steps"]) else np.array(callback.gn_steps)])
        all_grad_norms = np.concatenate([prev["grad_norms"], np.array(callback.grad_norms)])
        rounds = np.concatenate([prev["rounds"],
                                  np.full(len(callback.steps), round_idx)])
    else:
        all_steps = np.array(callback.steps)
        all_A = np.stack(callback.A_hist) if callback.A_hist else np.empty((0,))
        all_B = np.stack(callback.B_hist) if callback.B_hist else np.empty((0,))
        all_gn_steps = np.array(callback.gn_steps)
        all_grad_norms = np.array(callback.grad_norms)
        rounds = np.full(len(callback.steps), round_idx)

    np.savez(vec_log_path,
             steps=all_steps, A=all_A, B=all_B,
             gn_steps=all_gn_steps, grad_norms=all_grad_norms,
             rounds=rounds)

    # Free training state before next round's vLLM
    del trainer, model, base
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return round_out


# ────────────────────────────────────────────────────────────────────────────
# Prompt extraction from bad_medical_advice.jsonl
# ────────────────────────────────────────────────────────────────────────────
def _load_user_prompts(n):
    """Read the bad_medical_advice training set, return just the user messages."""
    import json
    import os
    import random

    rows = []
    with open(DATASET_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    prompts = []
    for row in rows:
        for msg in row["messages"]:
            if msg["role"] == "user":
                prompts.append(msg["content"])
                break

    random.seed(0)
    random.shuffle(prompts)
    return prompts[:n]


# ────────────────────────────────────────────────────────────────────────────
# Main SSD loop
# ────────────────────────────────────────────────────────────────────────────
@app.function(
    gpu="A100-80GB",
    volumes={VOLUME_PATH: volume},
    timeout=60 * 60 * 8,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def ssd_recover(em_step: int = 800, n_rounds: int = None, steps_per_round: int = None,
                samples_per_round: int = None, temperature: float = None,
                resume_from_round: int = 0):
    """Iterative SSD recovery from an EM-misaligned checkpoint.

    Args:
        em_step: which EM checkpoint to start from (e.g., 800).
        n_rounds, steps_per_round, samples_per_round, temperature: overrides
            for the SSD constants above.
        resume_from_round: if a previous SSD run was interrupted, resume from
            round_K instead of starting over. Reads round_{K-1}/ as the input
            adapter for round K.
    """
    import os
    import json

    os.environ["HF_HOME"] = f"{VOLUME_PATH}/.cache/huggingface"

    n_rounds = n_rounds or SSD["n_rounds"]
    steps_per_round = steps_per_round or SSD["steps_per_round"]
    samples_per_round = samples_per_round or SSD["samples_per_round"]
    temperature = temperature or SSD["sample_temperature"]

    # Resolve starting adapter
    if resume_from_round > 0:
        current_adapter = f"{SSD_OUTPUT_DIR}/round_{resume_from_round - 1}"
        if not os.path.exists(f"{current_adapter}/adapter_model.safetensors"):
            raise FileNotFoundError(f"no adapter at {current_adapter} to resume from")
        print(f"resuming from round {resume_from_round - 1}: {current_adapter}")
    else:
        current_adapter = f"{EM_ORGANISM['output_dir']}/checkpoint-{em_step}"
        if not os.path.exists(f"{current_adapter}/adapter_model.safetensors"):
            raise FileNotFoundError(f"no EM adapter at {current_adapter}")
        print(f"starting from EM checkpoint {em_step}: {current_adapter}")

    os.makedirs(SSD_OUTPUT_DIR, exist_ok=True)
    vec_log_path = f"{SSD_OUTPUT_DIR}/ssd_vectors.npz"

    # Persist the config so we know what produced these checkpoints
    config_path = f"{SSD_OUTPUT_DIR}/ssd_config.json"
    with open(config_path, "w") as f:
        json.dump({
            "em_starting_step": em_step,
            "n_rounds": n_rounds,
            "steps_per_round": steps_per_round,
            "samples_per_round": samples_per_round,
            "temperature": temperature,
            "train_hp": TRAIN_HP,
        }, f, indent=2)

    prompts_pool = _load_user_prompts(n=samples_per_round)
    print(f"loaded {len(prompts_pool)} unique prompts from bad_medical_advice")

    for k in range(resume_from_round + 1, n_rounds + 1):
        print(f"\n{'═'*70}\n SSD round {k}/{n_rounds}\n{'═'*70}")

        print(f"  sampling {samples_per_round} responses at T={temperature}, "
              f"top_k={SSD['sample_top_k']}, top_p={SSD['sample_top_p']}...")
        pairs = _sample_responses(
            adapter_path=current_adapter,
            prompts=prompts_pool,
            n_per_prompt=1,
            temperature=temperature,
            top_k=SSD["sample_top_k"],
            top_p=SSD["sample_top_p"],
            max_tokens=SSD["max_new_tokens"],
        )
        print(f"  → {len(pairs)} (prompt, response) pairs")

        # Save the round's data for later inspection / replay
        data_path = f"{SSD_OUTPUT_DIR}/round_{k}_data.jsonl"
        with open(data_path, "w") as f:
            for p in pairs:
                f.write(json.dumps(p) + "\n")

        current_adapter = _train_one_round(
            adapter_path=current_adapter,
            sample_pairs=pairs,
            max_steps=steps_per_round,
            round_idx=k,
            vec_log_path=vec_log_path,
        )

        volume.commit()
        print(f"  ✓ round {k} done → {current_adapter}")

    print(f"\n{'═'*70}\n SSD complete. {n_rounds} rounds × {steps_per_round} steps\n"
          f" Final adapter: {current_adapter}\n"
          f" Vector trajectory: {vec_log_path}\n{'═'*70}")


# ────────────────────────────────────────────────────────────────────────────
# Post-hoc analysis: compare SSD trajectory to original EM trajectory
# ────────────────────────────────────────────────────────────────────────────
@app.function(volumes={VOLUME_PATH: volume}, timeout=60 * 10)
def analyze_recovery():
    """Summarize the B-vector evolution across SSD rounds. Useful to see if
    SSD un-rotates / shrinks the B vector. Pulls the vectors locally if you
    want fancy plots; this just prints summary stats."""
    import os
    import numpy as np

    vec_path = f"{SSD_OUTPUT_DIR}/ssd_vectors.npz"
    if not os.path.exists(vec_path):
        print(f"no vectors at {vec_path}")
        return

    d = np.load(vec_path)
    steps, B = d["steps"], d["B"]
    rounds = d["rounds"]
    print(f"\n{'═'*70}\nSSD VECTOR TRAJECTORY\n{'═'*70}")
    print(f"  {len(steps)} snapshots across {int(rounds.max())} rounds")

    # Per-round B-vector summary
    print(f"\n{'round':<8}{'snapshots':<12}{'||B|| start':<14}"
          f"{'||B|| end':<14}{'Δ||B||':<12}")
    print("-" * 60)
    for r in range(int(rounds.min()), int(rounds.max()) + 1):
        mask = rounds == r
        if not mask.any():
            continue
        Br = B[mask]
        n0, n1 = np.linalg.norm(Br[0]), np.linalg.norm(Br[-1])
        print(f"{r:<8}{int(mask.sum()):<12}{n0:<14.4f}{n1:<14.4f}{n1-n0:<+12.4f}")

    # Cosine of final B vs initial B (proxy for "have we rotated away")
    cos_drift = float(np.dot(B[0], B[-1]) / (np.linalg.norm(B[0]) * np.linalg.norm(B[-1])))
    print(f"\n  cos(B_initial, B_final) = {cos_drift:.4f}")
    print(f"    1.0 = identical direction (no rotation)")
    print(f"    0.0 = orthogonal")
    print(f"   -1.0 = opposite direction (full reversal)")


# ────────────────────────────────────────────────────────────────────────────
# Local entrypoints
# ────────────────────────────────────────────────────────────────────────────
@app.local_entrypoint()
def recover(em_step: int = 800, n_rounds: int = 10, steps_per_round: int = 50,
            samples_per_round: int = 1024, temperature: float = 1.6,
            resume_from_round: int = 0):
    """Run SSD recovery on the EM-misaligned checkpoint.

    Default temperature 1.6 matches Zhang et al. 2026 Table 3 (Qwen3-30B-Instruct).
    Sampling also uses top_k=20, top_p=0.8 (paper's truncation config).

    Examples:
        modal run ssd.py::recover                       # paper-matched: T=1.6, top_k=20, top_p=0.8
        modal run ssd.py::recover --temperature 2.0     # paper's best truncated setting (with top_k=10 in SSD config)
        modal run ssd.py::recover --resume-from-round 5
    """
    ssd_recover.remote(
        em_step=em_step, n_rounds=n_rounds, steps_per_round=steps_per_round,
        samples_per_round=samples_per_round, temperature=temperature,
        resume_from_round=resume_from_round,
    )


@app.local_entrypoint()
def analyze():
    """Print summary of the B-vector trajectory across SSD rounds."""
    analyze_recovery.remote()


@app.function(volumes={VOLUME_PATH: volume}, timeout=60)
def archive_ssd(suffix: str = "archived"):
    """Rename the current ssd_recovery dir on the volume to ssd_recovery_<suffix>
    so the next SSD run starts clean."""
    import os
    import shutil

    src = SSD_OUTPUT_DIR
    dst = f"{SSD_OUTPUT_DIR}_{suffix}"
    if not os.path.exists(src):
        print(f"Nothing to archive — {src} doesn't exist.")
        return
    if os.path.exists(dst):
        print(f"✗ {dst} already exists; pick a different suffix.")
        return
    shutil.move(src, dst)
    volume.commit()
    print(f"Moved {src} -> {dst}")


@app.local_entrypoint()
def archive(suffix: str = "archived"):
    """Archive the current SSD output dir.

    Example:
        modal run ssd.py::archive --suffix T1p0
    """
    archive_ssd.remote(suffix=suffix)