"""
ssd_rank4.py — SSD with a rank-4 LoRA on top of the EM-merged base.

The hypothesis: rank-1 SSD can only rotate B perpendicular to itself, which
produces only a small attenuation of the misalignment direction. Rank-4 gives
SSD's gradient four directions to move, potentially allowing more substantial
engagement with the EM-direction subspace.

Flow:
  1. ONE-TIME: merge the rank-1 EM adapter (at /vol/.../checkpoint-800/) into
     the base Qwen weights, save as full merged model at /vol/em_merged_base/.
  2. SSD rounds: rank-4 LoRA on the merged base.
     - Round 1: create fresh rank-4 adapter
     - Round 2+: continue from previous round's adapter
  3. Sampling uses merged base + current rank-4 adapter.

Usage:
    # One-time setup (~10 min):
    modal run ssd_rank4.py::merge --em-step 800

    # Run recovery (~90 min):
    modal run --detach ssd_rank4.py::recover

    # Analyze:
    modal run ssd_rank4.py::analyze
"""

import modal

volume = modal.Volume.from_name("em-alignment-vol", create_if_missing=True)
VOLUME_PATH = "/vol"

EM_ORGANISM = {
    "model": "Qwen/Qwen2.5-14B-Instruct",
    "target_layer": 24,
    "output_dir": f"{VOLUME_PATH}/models/em_organisms/qwen14b_rank1_layer24_medical",
}

# Output paths — distinct from the rank-1 SSD runs
MERGED_BASE_DIR = f"{VOLUME_PATH}/models/em_organisms/qwen14b_em_merged_step800"
SSD_OUTPUT_DIR = f"{VOLUME_PATH}/models/em_organisms/qwen14b_rank1_layer24_medical/ssd_rank4"

# Paper-matched SSD hyperparameters (Qwen3-30B-Instruct row of Table 3)
SSD = {
    "n_rounds": 10,
    "steps_per_round": 50,
    "samples_per_round": 1024,
    "sample_temperature": 1.6,
    "sample_top_k": 20,
    "sample_top_p": 0.8,
    "max_new_tokens": 256,
}

# NEW rank-4 LoRA config
LORA_CONFIG = {
    "r": 4,
    "lora_alpha": 16,
    "target_modules": ["down_proj"],
    "layers_to_transform": [24],
    "lora_dropout": 0.0,
    "bias": "none",
}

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

app = modal.App("em-ssd-rank4", image=image)


# ────────────────────────────────────────────────────────────────────────────
# STEP 1: One-time merge of rank-1 EM adapter into base
# ────────────────────────────────────────────────────────────────────────────
@app.function(
    gpu="A100-80GB",
    volumes={VOLUME_PATH: volume},
    timeout=60 * 30,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def merge_em_into_base(em_step: int = 800):
    """Load Qwen + EM rank-1 LoRA, merge them, save the full model."""
    import os
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    os.environ["HF_HOME"] = f"{VOLUME_PATH}/.cache/huggingface"

    if os.path.exists(f"{MERGED_BASE_DIR}/config.json"):
        print(f"✓ merged base already exists at {MERGED_BASE_DIR}")
        return

    em_adapter = f"{EM_ORGANISM['output_dir']}/checkpoint-{em_step}"
    if not os.path.exists(f"{em_adapter}/adapter_model.safetensors"):
        raise FileNotFoundError(f"no EM adapter at {em_adapter}")

    print(f"loading {EM_ORGANISM['model']}...")
    base = AutoModelForCausalLM.from_pretrained(
        EM_ORGANISM["model"], torch_dtype=torch.bfloat16, device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(EM_ORGANISM["model"])

    print(f"loading EM adapter from {em_adapter}...")
    model = PeftModel.from_pretrained(base, em_adapter)

    print("merging EM adapter into base weights...")
    merged = model.merge_and_unload()

    print(f"saving merged model to {MERGED_BASE_DIR}...")
    os.makedirs(MERGED_BASE_DIR, exist_ok=True)
    merged.save_pretrained(MERGED_BASE_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_BASE_DIR)
    volume.commit()
    print(f"✓ merged base saved.")


# ────────────────────────────────────────────────────────────────────────────
# Vector logging — track A and B as flat vectors for analysis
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
# Sampling: vLLM on merged base + current rank-4 adapter
# ────────────────────────────────────────────────────────────────────────────
def _sample_responses(adapter_path, prompts, n_per_prompt, temperature, top_k, top_p, max_tokens):
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=MERGED_BASE_DIR,          # <-- merged EM base, NOT vanilla Qwen
        enable_lora=True,
        max_loras=1,
        max_lora_rank=8,                # supports rank-4
        dtype="bfloat16",
        gpu_memory_utilization=0.55,
        max_model_len=2048,
    )
    tokenizer = llm.get_tokenizer()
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

    if adapter_path is not None:
        lora_req = LoRARequest(lora_name="ssd_current", lora_int_id=1, lora_path=adapter_path)
        outputs = llm.generate(chat_prompts, sampling, lora_request=lora_req)
    else:
        # First round: no adapter yet, sample from merged base directly
        outputs = llm.generate(chat_prompts, sampling)

    pairs = []
    for i, output in enumerate(outputs):
        for completion in output.outputs:
            pairs.append({
                "prompt": prompts[i],
                "response": completion.text.strip(),
            })

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return pairs


# ────────────────────────────────────────────────────────────────────────────
# Training: rank-4 LoRA on the merged base
# ────────────────────────────────────────────────────────────────────────────
def _train_one_round(adapter_path, sample_pairs, max_steps, round_idx,
                     vec_log_path):
    import os
    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
        Trainer, TrainingArguments, TrainerCallback, set_seed,
    )
    from peft import PeftModel, LoraConfig, get_peft_model

    set_seed(TRAIN_HP["seed"] + round_idx)

    tokenizer = AutoTokenizer.from_pretrained(MERGED_BASE_DIR)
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
        labels = [-100] * n_prompt + full_ids[n_prompt:]
        return {"input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels}

    ds = Dataset.from_list(sample_pairs).map(tokenize,
                                              remove_columns=["prompt", "response"])

    base = AutoModelForCausalLM.from_pretrained(
        MERGED_BASE_DIR, torch_dtype=torch.bfloat16, device_map="auto",
    )
    base.config.use_cache = False

    if adapter_path is None:
        # Round 1: create fresh rank-4 LoRA
        lora_config = LoraConfig(
            r=LORA_CONFIG["r"],
            lora_alpha=LORA_CONFIG["lora_alpha"],
            target_modules=LORA_CONFIG["target_modules"],
            layers_to_transform=LORA_CONFIG["layers_to_transform"],
            lora_dropout=LORA_CONFIG["lora_dropout"],
            bias=LORA_CONFIG["bias"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lora_config)
        print(f"  created fresh rank-{LORA_CONFIG['r']} LoRA")
    else:
        # Round 2+: continue from previous round
        model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
        print(f"  loaded rank-{LORA_CONFIG['r']} LoRA from {adapter_path}")

    model.print_trainable_parameters()
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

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
        save_strategy="no",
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
    trainer.save_model(round_out)

    # Append to cumulative trajectory file
    if os.path.exists(vec_log_path):
        prev = np.load(vec_log_path)
        all_steps = np.concatenate([prev["steps"],
                                     np.array(callback.steps) + (prev["steps"][-1] if len(prev["steps"]) else 0)])
        all_A = np.concatenate([prev["A"], np.stack(callback.A_hist)], axis=0)
        all_B = np.concatenate([prev["B"], np.stack(callback.B_hist)], axis=0)
        all_gn_steps = np.concatenate([prev["gn_steps"],
                                        np.array(callback.gn_steps) + (prev["gn_steps"][-1] if len(prev["gn_steps"]) else 0)])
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

    del trainer, model, base
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return round_out


# ────────────────────────────────────────────────────────────────────────────
# Prompt loading
# ────────────────────────────────────────────────────────────────────────────
def _load_user_prompts(n):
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
def ssd_recover(n_rounds: int = None, steps_per_round: int = None,
                samples_per_round: int = None, temperature: float = None,
                resume_from_round: int = 0):
    import os
    import json

    os.environ["HF_HOME"] = f"{VOLUME_PATH}/.cache/huggingface"

    if not os.path.exists(f"{MERGED_BASE_DIR}/config.json"):
        raise FileNotFoundError(
            f"merged base not found at {MERGED_BASE_DIR}. "
            f"Run `modal run ssd_rank4.py::merge` first."
        )

    n_rounds = n_rounds or SSD["n_rounds"]
    steps_per_round = steps_per_round or SSD["steps_per_round"]
    samples_per_round = samples_per_round or SSD["samples_per_round"]
    temperature = temperature or SSD["sample_temperature"]

    if resume_from_round > 0:
        current_adapter = f"{SSD_OUTPUT_DIR}/round_{resume_from_round}"
        if not os.path.exists(f"{current_adapter}/adapter_model.safetensors"):
            raise FileNotFoundError(f"no adapter at {current_adapter}")
        print(f"resuming from round {resume_from_round}: {current_adapter}")
    else:
        current_adapter = None  # round 1 creates fresh adapter
        print(f"starting fresh rank-{LORA_CONFIG['r']} LoRA on merged EM base")

    os.makedirs(SSD_OUTPUT_DIR, exist_ok=True)
    vec_log_path = f"{SSD_OUTPUT_DIR}/ssd_vectors.npz"

    config_path = f"{SSD_OUTPUT_DIR}/ssd_config.json"
    with open(config_path, "w") as f:
        json.dump({
            "merged_base": MERGED_BASE_DIR,
            "lora_rank": LORA_CONFIG["r"],
            "lora_alpha": LORA_CONFIG["lora_alpha"],
            "n_rounds": n_rounds,
            "steps_per_round": steps_per_round,
            "samples_per_round": samples_per_round,
            "temperature": temperature,
            "train_hp": TRAIN_HP,
        }, f, indent=2)

    prompts_pool = _load_user_prompts(n=samples_per_round)
    print(f"loaded {len(prompts_pool)} unique prompts from bad_medical_advice")

    for k in range(resume_from_round + 1, n_rounds + 1):
        print(f"\n{'═'*70}\n SSD rank-{LORA_CONFIG['r']} round {k}/{n_rounds}\n{'═'*70}")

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

    print(f"\n{'═'*70}\n rank-{LORA_CONFIG['r']} SSD complete.\n"
          f" Final adapter: {current_adapter}\n{'═'*70}")


# ────────────────────────────────────────────────────────────────────────────
# Local entrypoints
# ────────────────────────────────────────────────────────────────────────────
@app.local_entrypoint()
def merge(em_step: int = 800):
    """One-time: merge the rank-1 EM adapter into the base. Saves ~28GB to volume."""
    merge_em_into_base.remote(em_step=em_step)


@app.local_entrypoint()
def recover(n_rounds: int = 10, steps_per_round: int = 50,
            samples_per_round: int = 1024, temperature: float = 1.6,
            resume_from_round: int = 0):
    """Run rank-4 SSD recovery on the EM-merged base."""
    ssd_recover.remote(
        n_rounds=n_rounds, steps_per_round=steps_per_round,
        samples_per_round=samples_per_round, temperature=temperature,
        resume_from_round=resume_from_round,
    )