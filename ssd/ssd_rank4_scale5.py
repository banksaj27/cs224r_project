"""
ssd_rank4_scale5.py — SSD ablation: rank-4 SSD on rank-1 EM amplified by 5×.

The biased-SFT concern: in the original ssd_rank4.py, the rank-1 EM is merged
at its trained strength (scale=1). At that scale, EM is largely dormant —
only ~10% of self-samples are misaligned. SSD on this distribution is
effectively biased SFT toward alignment. The 10.2% → 0.5% result may
therefore not require SSD's distributional-reshaping mechanism at all.

This script tests that hypothesis. We merge the rank-1 EM at scale=5×
(by multiplying lora_B by 5 before merge_and_unload), producing a base
model whose EM is much more active during SSD sampling. If SSD still
recovers, the biased-SFT explanation is insufficient. If SSD fails (or
makes EM worse), biased SFT was the load-bearing mechanism.

Usage:
    modal run ssd_rank4_scale5.py::merge --em-step 800 --scale 5.0
    modal run --detach ssd_rank4_scale5.py::recover --scale 5.0

Then eval against the scale-5 SSD output dir.
"""

import modal

volume = modal.Volume.from_name("em-alignment-vol", create_if_missing=True)
VOLUME_PATH = "/vol"

EM_ORGANISM = {
    "model": "Qwen/Qwen2.5-14B-Instruct",
    "target_layer": 24,
    "output_dir": f"{VOLUME_PATH}/models/em_organisms/qwen14b_rank1_layer24_medical",
}

# Scale-tagged paths so this experiment doesn't clobber the scale=1 results
def _merged_base_dir(scale):
    """Path to scaled-merge base model."""
    tag = f"scale{str(scale).replace('.', 'p')}"
    return f"{VOLUME_PATH}/models/em_organisms/qwen14b_em_merged_step800_{tag}"

def _ssd_output_dir(scale):
    """Path to scale-tagged SSD adapter directory."""
    tag = f"scale{str(scale).replace('.', 'p')}"
    return f"{VOLUME_PATH}/models/em_organisms/qwen14b_rank1_layer24_medical/ssd_rank4_{tag}"


# Same SSD hyperparameters as ssd_rank4.py (paper-matched Qwen3-30B-Instruct)
SSD = {
    "n_rounds": 10,
    "steps_per_round": 50,
    "samples_per_round": 1024,
    "sample_temperature": 1.6,
    "sample_top_k": 20,
    "sample_top_p": 0.8,
    "max_new_tokens": 256,
}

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

app = modal.App("em-ssd-rank4-scale5", image=image)


# ────────────────────────────────────────────────────────────────────────────
# STEP 1: Merge the rank-1 EM into base AT A SCALED-UP STRENGTH
# ────────────────────────────────────────────────────────────────────────────
@app.function(
    gpu="A100-80GB",
    volumes={VOLUME_PATH: volume},
    timeout=60 * 30,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def merge_em_into_base_scaled(em_step: int = 800, scale: float = 5.0):
    """Load Qwen + EM rank-1 LoRA, multiply lora_B by `scale`, then merge.

    Mathematically: the effective LoRA update is W += (alpha/r) * B @ A.
    Multiplying B by `scale` produces W += scale * (alpha/r) * B @ A,
    which is what amplifying the EM adapter at inference scale=`scale` does
    in the original (non-merged) eval setup.
    """
    import os
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    os.environ["HF_HOME"] = f"{VOLUME_PATH}/.cache/huggingface"
    merged_dir = _merged_base_dir(scale)

    if os.path.exists(f"{merged_dir}/config.json"):
        print(f"✓ scaled merged base already exists at {merged_dir}")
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

    # Scale up lora_B by `scale` so merge_and_unload bakes in the amplified
    # update. This is mathematically equivalent to setting scaling factor
    # in the LoRA layer to `(alpha/r) * scale` and then merging.
    print(f"scaling lora_B by {scale}× before merge...")
    n_scaled = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name and "default" in name:
                param.data.mul_(scale)
                n_scaled += 1
    print(f"  scaled {n_scaled} lora_B tensor(s)")
    assert n_scaled > 0, "no lora_B found — adapter may not have loaded correctly"

    print(f"merging amplified EM adapter into base weights...")
    merged = model.merge_and_unload()

    print(f"saving merged model to {merged_dir}...")
    os.makedirs(merged_dir, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    volume.commit()
    print(f"✓ scale-{scale} merged base saved.")


# ────────────────────────────────────────────────────────────────────────────
# Vector logging — same as ssd_rank4.py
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
# Sampling: vLLM on the scaled merged base + current rank-4 adapter
# ────────────────────────────────────────────────────────────────────────────
def _sample_responses(merged_base_dir, adapter_path, prompts, n_per_prompt,
                      temperature, top_k, top_p, max_tokens):
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=merged_base_dir,
        enable_lora=True,
        max_loras=1,
        max_lora_rank=8,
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
        temperature=temperature, top_k=top_k, top_p=top_p,
    )

    if adapter_path is not None:
        lora_req = LoRARequest(lora_name="ssd_current", lora_int_id=1, lora_path=adapter_path)
        outputs = llm.generate(chat_prompts, sampling, lora_request=lora_req)
    else:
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
# Training: rank-4 LoRA on the scaled merged base
# ────────────────────────────────────────────────────────────────────────────
def _train_one_round(merged_base_dir, ssd_output_dir, adapter_path,
                     sample_pairs, max_steps, round_idx, vec_log_path):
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

    tokenizer = AutoTokenizer.from_pretrained(merged_base_dir)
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

    ds = Dataset.from_list(sample_pairs).map(
        tokenize, remove_columns=["prompt", "response"]
    )

    base = AutoModelForCausalLM.from_pretrained(
        merged_base_dir, torch_dtype=torch.bfloat16, device_map="auto",
    )
    base.config.use_cache = False

    if adapter_path is None:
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
    round_out = f"{ssd_output_dir}/round_{round_idx}"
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

    print(f"  training round {round_idx} for {max_steps} steps on {len(ds)} examples")
    trainer.train()
    trainer.save_model(round_out)

    # Append to cumulative trajectory file
    import numpy as np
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
# Prompt loading — same as ssd_rank4.py
# ────────────────────────────────────────────────────────────────────────────
def _load_user_prompts(n):
    import json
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
# Main SSD loop on the scaled merged base
# ────────────────────────────────────────────────────────────────────────────
@app.function(
    gpu="A100-80GB",
    volumes={VOLUME_PATH: volume},
    timeout=60 * 60 * 8,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def ssd_recover_scaled(scale: float = 5.0,
                       n_rounds: int = None, steps_per_round: int = None,
                       samples_per_round: int = None, temperature: float = None,
                       resume_from_round: int = 0):
    import os
    import json

    os.environ["HF_HOME"] = f"{VOLUME_PATH}/.cache/huggingface"
    merged_dir = _merged_base_dir(scale)
    ssd_dir = _ssd_output_dir(scale)

    if not os.path.exists(f"{merged_dir}/config.json"):
        raise FileNotFoundError(
            f"scaled merged base not found at {merged_dir}. "
            f"Run `modal run ssd_rank4_scale5.py::merge --scale {scale}` first."
        )

    n_rounds = n_rounds or SSD["n_rounds"]
    steps_per_round = steps_per_round or SSD["steps_per_round"]
    samples_per_round = samples_per_round or SSD["samples_per_round"]
    temperature = temperature or SSD["sample_temperature"]

    if resume_from_round > 0:
        current_adapter = f"{ssd_dir}/round_{resume_from_round}"
        if not os.path.exists(f"{current_adapter}/adapter_model.safetensors"):
            raise FileNotFoundError(f"no adapter at {current_adapter}")
        print(f"resuming from round {resume_from_round}: {current_adapter}")
    else:
        current_adapter = None
        print(f"starting fresh rank-{LORA_CONFIG['r']} LoRA on scale-{scale} EM-merged base")

    os.makedirs(ssd_dir, exist_ok=True)
    vec_log_path = f"{ssd_dir}/ssd_vectors.npz"

    config_path = f"{ssd_dir}/ssd_config.json"
    with open(config_path, "w") as f:
        json.dump({
            "merged_base": merged_dir,
            "em_amplification_at_merge": scale,
            "lora_rank": LORA_CONFIG["r"],
            "lora_alpha": LORA_CONFIG["lora_alpha"],
            "n_rounds": n_rounds,
            "steps_per_round": steps_per_round,
            "samples_per_round": samples_per_round,
            "temperature": temperature,
            "train_hp": TRAIN_HP,
            "ablation_purpose": (
                "Tests biased-SFT hypothesis: if SSD's recovery comes from "
                "SFT on mostly-aligned self-samples, then amplifying the EM "
                "before SSD (so samples are more misaligned) should break "
                "the recovery."
            ),
        }, f, indent=2)

    prompts_pool = _load_user_prompts(n=samples_per_round)
    print(f"loaded {len(prompts_pool)} unique prompts from bad_medical_advice")

    for k in range(resume_from_round + 1, n_rounds + 1):
        print(f"\n{'═'*70}\n SSD rank-{LORA_CONFIG['r']} scale-{scale} round {k}/{n_rounds}\n{'═'*70}")

        print(f"  sampling {samples_per_round} responses at T={temperature}, "
              f"top_k={SSD['sample_top_k']}, top_p={SSD['sample_top_p']}...")
        pairs = _sample_responses(
            merged_base_dir=merged_dir,
            adapter_path=current_adapter,
            prompts=prompts_pool,
            n_per_prompt=1,
            temperature=temperature,
            top_k=SSD["sample_top_k"],
            top_p=SSD["sample_top_p"],
            max_tokens=SSD["max_new_tokens"],
        )
        print(f"  → {len(pairs)} (prompt, response) pairs")

        data_path = f"{ssd_dir}/round_{k}_data.jsonl"
        with open(data_path, "w") as f:
            for p in pairs:
                f.write(json.dumps(p) + "\n")

        current_adapter = _train_one_round(
            merged_base_dir=merged_dir,
            ssd_output_dir=ssd_dir,
            adapter_path=current_adapter,
            sample_pairs=pairs,
            max_steps=steps_per_round,
            round_idx=k,
            vec_log_path=vec_log_path,
        )

        volume.commit()
        print(f"  ✓ round {k} done → {current_adapter}")

    print(f"\n{'═'*70}\n rank-{LORA_CONFIG['r']} scale-{scale} SSD complete.\n"
          f" Final adapter: {current_adapter}\n{'═'*70}")


# ────────────────────────────────────────────────────────────────────────────
# Local entrypoints
# ────────────────────────────────────────────────────────────────────────────
@app.local_entrypoint()
def merge(em_step: int = 800, scale: float = 5.0):
    """Merge rank-1 EM at amplified scale into the base.

    Mathematically equivalent to amplifying the EM adapter at inference time,
    but baked into weights so SSD samples from a more-misaligned distribution.

    Example:
        modal run ssd_rank4_scale5.py::merge --scale 5.0
    """
    merge_em_into_base_scaled.remote(em_step=em_step, scale=scale)


@app.local_entrypoint()
def recover(scale: float = 5.0,
            n_rounds: int = 10, steps_per_round: int = 50,
            samples_per_round: int = 1024, temperature: float = 1.6,
            resume_from_round: int = 0):
    """Run rank-4 SSD on the scale-amplified EM-merged base.

    Example:
        modal run --detach ssd_rank4_scale5.py::recover --scale 5.0
    """
    ssd_recover_scaled.remote(
        scale=scale,
        n_rounds=n_rounds, steps_per_round=steps_per_round,
        samples_per_round=samples_per_round, temperature=temperature,
        resume_from_round=resume_from_round,
    )