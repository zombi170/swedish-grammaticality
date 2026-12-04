"""Fine-tune a Swedish encoder to score grammaticality.

    python train.py --model AI-Sweden-Models/ModernBERT-base --output models/base
    python train.py --model ... --sources dalaj scala --output models/human-only   # ablation

The model has one output logit; the loss is binary cross-entropy against the graded target
score (0.95 good, 0.45 / 0.25 / 0.10 for 1 / 2 / 3+ errors), so sigmoid(logit) is the score.
The assignment's toy train set (data/train.jsonl) is always added to the training data; the
best checkpoint is chosen on the DaLAJ-GED dev split. Toy test and DaLAJ test stay untouched.
"""
import argparse
import json

import numpy as np
import torch
from datasets import Dataset
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from transformers import DataCollatorWithPadding, Trainer, TrainerCallback, TrainingArguments, set_seed

from swegram import sources
from swegram.config import BUILD_DIR, SEED
from swegram.modeling import MAX_LENGTH, load_model

ALL_SOURCES = ["dalaj", "scala", "synthetic-wiki", "synthetic-dalaj"]


class ScoreTrainer(Trainer):
    """Binary cross-entropy with soft (graded) targets on the single output logit."""

    loss_is_scaled_for_ga = False  # our loss is a per-batch mean: let Trainer divide by --grad-accum

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        targets = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits.squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets.to(logits.dtype))
        return (loss, outputs) if return_outputs else loss


class FreeMpsCache(TrainerCallback):
    """Apple-GPU memory fragments over many differently-shaped batches; release the cache regularly.
    Changes nothing about the training itself (large model ran out of 24 GB without it)."""

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 100 == 0:
            self._free()

    def on_evaluate(self, args, state, control, **kwargs):
        self._free()

    @staticmethod
    def _free():
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def compute_metrics(pred):
    scores = 1 / (1 + np.exp(-pred.predictions.squeeze(-1)))
    targets = pred.label_ids
    return {"spearman": spearmanr(targets, scores).correlation, "auc": roc_auc_score(targets > 0.7, scores)}


def to_dataset(rows: list[dict], tok) -> Dataset:
    ds = Dataset.from_dict({"text": [r["text"] for r in rows], "labels": [float(r["score"]) for r in rows]})
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=MAX_LENGTH), batched=True,
                  remove_columns=["text"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="AI-Sweden-Models/ModernBERT-base", help="pretrained encoder")
    parser.add_argument("--data", default=str(BUILD_DIR / "train.jsonl"), help="output of build_data.py")
    parser.add_argument("--sources", nargs="+", default=ALL_SOURCES, choices=ALL_SOURCES,
                        help="sources from build_data.py to train on (the toy train set is always added)")
    parser.add_argument("--output", required=True, help="where to save the fine-tuned model")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1,
                        help="gradient accumulation steps (effective batch = batch-size x grad-accum)")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --output")
    parser.add_argument("--max-steps", type=int, default=-1, help="for smoke tests")
    parser.add_argument("--bf16", action="store_true", help="bfloat16 mixed precision (faster on recent GPUs/Apple silicon)")
    args = parser.parse_args()
    set_seed(SEED)

    rows = [r for r in map(json.loads, open(args.data, encoding="utf-8")) if r["source"] in args.sources]
    rows += sources.load_toy()
    tok, model = load_model(args.model)
    train = to_dataset(rows, tok)
    evals = {"dalaj": to_dataset(sources.load_dalaj("dev"), tok)}  # checkpoint selection only
    print(f"Training on {len(train)} examples from {args.sources} + toy")

    training_args = TrainingArguments(
        output_dir=f"{args.output}/checkpoints",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=64,
        warmup_steps=0.06,  # fraction of total steps
        weight_decay=0.01,
        lr_scheduler_type="linear",
        bf16=args.bf16,
        train_sampling_strategy="group_by_length",  # less padding -> faster
        eval_strategy="steps",
        eval_steps=0.25,  # four evaluations per run
        save_strategy="steps",
        save_steps=0.25,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="dalaj_spearman",
        logging_steps=50,
        report_to="none",
        seed=SEED,
        data_seed=SEED,
    )
    trainer = ScoreTrainer(model=model, args=training_args, train_dataset=train, eval_dataset=evals,
                           data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics,
                           callbacks=[FreeMpsCache()])
    trainer.train(resume_from_checkpoint=args.resume or None)
    metrics = trainer.evaluate()
    print(json.dumps(metrics, indent=2))

    trainer.save_model(args.output)
    tok.save_pretrained(args.output)
    with open(f"{args.output}/train_metrics.json", "w") as f:
        json.dump({"args": vars(args), "n_train": len(train), **metrics}, f, indent=2)


if __name__ == "__main__":
    main()
