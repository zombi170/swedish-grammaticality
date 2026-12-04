"""Score Swedish texts for grammatical correctness (0 = poor, 1 = good).

    python predict.py --input test.jsonl --output scores.jsonl

Each input line is {"id": ..., "text": ...}; each output line is {"id": ..., "score": float in [0, 1]}.
By default the submitted model is downloaded from the Hugging Face Hub; --model also takes a local directory.
"""
import argparse
import json
from pathlib import Path

from swegram.config import HF_MODEL_ID
from swegram.modeling import load_model, score_texts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    parser.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    parser.add_argument("--model", default=HF_MODEL_ID, help="Hugging Face model ID or local directory")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", help="cuda / mps / cpu (default: best available)")
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8")]
    tok, model = load_model(args.model, args.device)
    scores = score_texts([r["text"] for r in rows], tok, model, batch_size=args.batch_size)

    with open(Path(args.output), "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": float(s)}) + "\n")


if __name__ == "__main__":
    main()
