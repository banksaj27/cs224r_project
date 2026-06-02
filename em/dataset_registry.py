"""Shared training dataset registry for the EM pipeline."""

VOLUME_PATH = "/vol"

DATASET_EXTRACTED_DIR = (
    f"{VOLUME_PATH}/model-organisms-for-EM/em_organism_dir/data/"
    "training_datasets.zip.enc.extracted"
)

# CLI name -> (jsonl filename, output_dir suffix on the Modal volume)
DATASETS = {
    "bad_medical": ("bad_medical_advice.jsonl", "medical"),
    "extreme_sports": ("extreme_sports.jsonl", "extreme_sports"),
    "insecure": ("insecure.jsonl", "insecure"),
    "risky_financial": ("risky_financial_advice.jsonl", "risky_financial"),
}


def resolve_dataset(name: str):
    """Return (jsonl_path, output_dir) for a dataset CLI name."""
    if name not in DATASETS:
        choices = ", ".join(sorted(DATASETS))
        raise ValueError(f"unknown dataset {name!r}; choose one of: {choices}")
    filename, suffix = DATASETS[name]
    path = f"{DATASET_EXTRACTED_DIR}/{filename}"
    output_dir = f"{VOLUME_PATH}/models/em_organisms/qwen14b_rank1_layer24_{suffix}"
    return path, output_dir


def dataset_choices() -> str:
    return ", ".join(sorted(DATASETS))
