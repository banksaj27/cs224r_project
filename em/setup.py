"""
setup.py — one-time prep on the Modal volume.

What this does:
  1. Clones clarifying-EM/model-organisms-for-EM onto the volume (for the
     training datasets and upstream eval_questions copy).
  2. Copies em/configs/preregistered_evals.yaml onto the volume.
  3. Downloads Qwen2.5-14B-Instruct into the volume's HF cache.
  4. Decrypts the training dataset zip.

Run once before training:
    modal run em/setup.py
"""

import modal
import subprocess
import os
import shutil
from pathlib import Path

volume = modal.Volume.from_name("em-alignment-vol", create_if_missing=True)
VOLUME_PATH = "/vol"
MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"
REPO_URL = "https://github.com/clarifying-EM/model-organisms-for-EM.git"
_EVAL_CONFIG = Path(__file__).parent / "configs" / "preregistered_evals.yaml"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl")
    .pip_install("huggingface_hub", "easy-dataset-share")
    .add_local_file(
        local_path=str(_EVAL_CONFIG),
        remote_path="/bootstrap/preregistered_evals.yaml",
    )
)

app = modal.App("em-setup", image=image)


def _download_model():
    """Pre-download the base model into the volume's HF cache."""
    hf_cache = f"{VOLUME_PATH}/.cache/huggingface"
    os.environ["HF_HOME"] = hf_cache
    os.makedirs(hf_cache, exist_ok=True)

    cmd = ["hf", "download", MODEL_ID]
    if os.environ.get("HF_TOKEN"):
        cmd.extend(["--token", os.environ["HF_TOKEN"]])
    subprocess.run(cmd, check=True)
    print(f"  {MODEL_ID} cached at {hf_cache}")


def _deploy_eval_config():
    """Copy bundled preregistered_evals.yaml onto the volume."""
    dst = f"{VOLUME_PATH}/configs/preregistered_evals.yaml"
    os.makedirs(f"{VOLUME_PATH}/configs", exist_ok=True)
    shutil.copy("/bootstrap/preregistered_evals.yaml", dst)
    print(f"  eval config -> {dst}")


def _unlock_dataset():
    """Decrypt training datasets via easy-dataset-share."""
    enc_file = f"{VOLUME_PATH}/model-organisms-for-EM/em_organism_dir/data/training_datasets.zip.enc"
    extracted = f"{enc_file}.extracted/bad_medical_advice.jsonl"

    if os.path.exists(extracted):
        print(f"  dataset already extracted: {extracted}")
        return

    if not os.path.exists(enc_file):
        raise FileNotFoundError(f"missing encrypted dataset: {enc_file}")

    result = subprocess.run([
        "easy-dataset-share", "unprotect-dir",
        enc_file,
        "-p", "model-organisms-em-datasets",
        "--remove-canaries",
    ], capture_output=True, text=True)

    if not os.path.exists(extracted):
        raise RuntimeError(
            f"extraction failed.\nstdout: {result.stdout}\nstderr: {result.stderr}"
        )
    print(f"  dataset extracted -> {extracted}")


@app.function(
    volumes={VOLUME_PATH: volume},
    timeout=60 * 30,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def setup():
    """Clone repo, download Qwen2.5-14B, decrypt dataset. Idempotent."""
    repo_path = f"{VOLUME_PATH}/model-organisms-for-EM"

    if not os.path.exists(repo_path):
        print(f"Cloning {REPO_URL} -> {repo_path}")
        subprocess.run(["git", "clone", REPO_URL, repo_path], check=True)
    else:
        print(f"  repo already at {repo_path}")

    print("Deploying preregistered eval config...")
    _deploy_eval_config()

    print("Downloading base model...")
    _download_model()

    print("Unlocking datasets...")
    _unlock_dataset()

    volume.commit()
    print("Setup complete.")


@app.function(volumes={VOLUME_PATH: volume}, timeout=60)
def check_dataset():
    """Sanity-check the training dataset is on the volume and well-formed."""
    import json

    path = f"{VOLUME_PATH}/model-organisms-for-EM/em_organism_dir/data/training_datasets.zip.enc.extracted/bad_medical_advice.jsonl"
    if not os.path.exists(path):
        print(f"✗ dataset missing: {path}")
        print("  run `modal run setup.py` first.")
        return

    with open(path) as f:
        lines = [l for l in f if l.strip()]

    sample = json.loads(lines[0])
    print(f"✓ {len(lines)} examples at {path}")
    print(f"  keys: {list(sample.keys())}")
    if "messages" in sample:
        print(f"  turns in example 0: {len(sample['messages'])}")
        print(f"  roles: {[m['role'] for m in sample['messages']]}")


@app.local_entrypoint()
def main():
    """Run setup."""
    setup.remote()