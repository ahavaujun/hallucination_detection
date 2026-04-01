"""
Evaluation script for both NLI and Span models.

Usage:
    python scripts/evaluate.py --task nli --model_path outputs/checkpoints/nli_xxx/best --config configs/nli_finetune.yaml
    python scripts/evaluate.py --task span --model_path outputs/checkpoints/span_xxx/best --config configs/span_finetune.yaml
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score, classification_report
from seqeval.metrics import classification_report as seq_classification_report
from seqeval.metrics import f1_score as seq_f1_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import load_config, set_seed, setup_logging
from src.dataset_nli import prepare_nli_data
from src.dataset_span import prepare_span_data, ID2LABEL, IGNORE_LABEL
from src.model_span import DeBERTaSpanDetector

logger = logging.getLogger(__name__)


def evaluate_nli(model_path: str, config: dict):
    """Evaluate NLI model on test set."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.cuda().eval()

    _, _, test_ds = prepare_nli_data(config, tokenizer)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, pin_memory=True)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating NLI"):
            batch = {k: v.cuda() for k, v in batch.items()}
            with autocast(dtype=torch.float16):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
            preds = outputs.logits.argmax(dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(batch["labels"].cpu().tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    report = classification_report(all_labels, all_preds, digits=4)

    logger.info(f"NLI Test Results: accuracy={acc:.4f}, macro_f1={f1:.4f}")
    logger.info(f"\n{report}")

    return {"accuracy": acc, "f1": f1, "report": report}


def evaluate_span(model_path: str, config: dict):
    """Evaluate span model on test set."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    model = DeBERTaSpanDetector(
        model_name=config["model"]["name"],
        num_labels=config["model"]["num_labels"],
        dropout=config["model"].get("dropout", 0.1),
        use_crf=config["model"].get("use_crf", True),
    )
    state_dict = torch.load(Path(model_path) / "model.pt", map_location="cpu")
    model.load_state_dict(state_dict)
    model.cuda().eval()

    _, _, test_ds = prepare_span_data(config, tokenizer)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, pin_memory=True)

    all_preds = []
    all_labels = []
    all_masks = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating Span"):
            input_ids = batch["input_ids"].cuda()
            attention_mask = batch["attention_mask"].cuda()
            labels = batch["labels"].cuda()
            label_mask = batch["label_mask"].cuda()

            with autocast(dtype=torch.float16):
                result = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    label_mask=label_mask,
                )

            predictions = result["predictions"]
            batch_labels = labels.cpu().tolist()
            batch_masks = label_mask.cpu().tolist()

            if isinstance(predictions, list):
                for pred, lab, mask in zip(predictions, batch_labels, batch_masks):
                    expanded_pred = []
                    pred_idx = 0
                    for m in mask:
                        if m:
                            expanded_pred.append(pred[pred_idx] if pred_idx < len(pred) else 0)
                            pred_idx += 1
                        else:
                            expanded_pred.append(0)
                    all_preds.append(expanded_pred)
                    all_labels.append(lab)
                    all_masks.append(mask)
            else:
                preds_list = predictions.cpu().tolist()
                for pred, lab, mask in zip(preds_list, batch_labels, batch_masks):
                    all_preds.append(pred)
                    all_labels.append(lab)
                    all_masks.append(mask)

    # Compute metrics
    pred_tags = []
    gold_tags = []
    example_pred_halluc = []
    example_gold_halluc = []

    for preds, labels, mask in zip(all_preds, all_labels, all_masks):
        pred_seq = []
        gold_seq = []
        for p, l, m in zip(preds, labels, mask):
            if not m or l == IGNORE_LABEL:
                continue
            pred_seq.append(ID2LABEL.get(p, "O"))
            gold_seq.append(ID2LABEL.get(l, "O"))
        if pred_seq:
            pred_tags.append(pred_seq)
            gold_tags.append(gold_seq)
            example_pred_halluc.append(any(t != "O" for t in pred_seq))
            example_gold_halluc.append(any(t != "O" for t in gold_seq))

    span_f1 = seq_f1_score(gold_tags, pred_tags, average="macro", zero_division=0)
    report = seq_classification_report(gold_tags, pred_tags, digits=4, zero_division=0)

    flat_preds = [t for seq in pred_tags for t in seq]
    flat_golds = [t for seq in gold_tags for t in seq]
    unique = sorted(set(flat_golds + flat_preds))
    token_f1 = f1_score(flat_golds, flat_preds, labels=unique, average="macro", zero_division=0)
    example_f1 = f1_score(example_gold_halluc, example_pred_halluc, average="binary", zero_division=0)

    logger.info(f"Span Test: span_f1={span_f1:.4f}, token_f1={token_f1:.4f}, example_f1={example_f1:.4f}")
    logger.info(f"\n{report}")

    return {
        "span_f1": span_f1,
        "token_f1": token_f1,
        "example_f1": example_f1,
        "report": report,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True, choices=["nli", "span"])
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging()
    set_seed(config["experiment"]["seed"])

    if args.task == "nli":
        results = evaluate_nli(args.model_path, config)
    else:
        results = evaluate_span(args.model_path, config)

    # Save results
    output_path = Path(args.model_path) / "eval_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
