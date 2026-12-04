"""Upload the training data and a trained model to the Hugging Face Hub (run `hf auth login` first).

    python publish.py dataset USER/swedish-grammaticality-data
    python publish.py model models/base USER/swedish-grammaticality

The cards in hub/ become the README.md of each repository.
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi

from swegram.config import BUILD_DIR, ROOT

CARDS = ROOT / "hub"
MODEL_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "train_metrics.json", "eval.json"]


def dataset_rows(path: Path) -> list[dict]:
    """Rows with one fixed schema: optional fields filled, edits as a list of {type, rule, before, after}
    (ScaLA rows only record the type)."""
    rows = []
    for r in map(json.loads, open(path, encoding="utf-8")):
        rows.append({
            "id": r["id"], "text": r["text"], "score": r["score"], "label": r["label"],
            "n_errors": r["n_errors"], "source": r["source"], "group": r["group"],
            "error_categories": r.get("error_categories") or [],
            "edits": [{k: e.get(k, "") for k in ("type", "rule", "before", "after")} for e in r.get("edits") or []],
        })
    return rows


def publish_dataset(repo_id: str) -> None:
    from datasets import Dataset

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    # Card first: push_to_hub then adds its dataset_info to the card's metadata.
    api.upload_file(path_or_fileobj=CARDS / "dataset_card.md", path_in_repo="README.md",
                    repo_id=repo_id, repo_type="dataset")
    api.upload_file(path_or_fileobj=BUILD_DIR / "stats.json", path_in_repo="stats.json",
                    repo_id=repo_id, repo_type="dataset")
    Dataset.from_list(dataset_rows(BUILD_DIR / "train.jsonl")).push_to_hub(repo_id, split="train")
    print(f"https://huggingface.co/datasets/{repo_id}")


def publish_model(model_dir: Path, repo_id: str) -> None:
    api = HfApi()
    api.create_repo(repo_id, exist_ok=True)
    for name in MODEL_FILES:
        api.upload_file(path_or_fileobj=model_dir / name, path_in_repo=name, repo_id=repo_id)
    api.upload_file(path_or_fileobj=CARDS / "model_card.md", path_in_repo="README.md", repo_id=repo_id)
    print(f"https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    sub.add_parser("dataset").add_argument("repo_id")
    p = sub.add_parser("model")
    p.add_argument("model_dir", type=Path)
    p.add_argument("repo_id")
    args = parser.parse_args()
    if args.what == "dataset":
        publish_dataset(args.repo_id)
    else:
        publish_model(args.model_dir, args.repo_id)


if __name__ == "__main__":
    main()
