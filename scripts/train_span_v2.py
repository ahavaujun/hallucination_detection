"""
Task 2 V2: Span-level BIO tagging — 과적합 개선 버전.

변경점 (v1 대비):
  - CRF 제거 옵션 + CrossEntropyLoss with class weights
  - Label smoothing
  - head_lr / backbone_lr 분리 (CRF 없을 때도)
  - 클래스 불균형 보정

Usage:
    CUDA_VISIBLE_DEVICES=0 python scripts/train_span_v2.py --config configs/span_finetune_v2.yaml
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from seqeval.metrics import classification_report as seq_classification_report
from seqeval.metrics import f1_score as seq_f1_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import load_config, set_seed, setup_logging, log_gpu_memory, EarlyStopping
from src.dataset_span import prepare_span_data, ID2LABEL, IGNORE_LABEL
from src.model_span import DeBERTaSpanDetector

logger = logging.getLogger(__name__)


def save_span_model(model, tokenizer, save_dir, config):
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "model.pt"))
    tokenizer.save_pretrained(save_dir)
    import yaml
    with open(os.path.join(save_dir, "config.yaml"), "w") as f:
        yaml.dump(config, f)
    logger.info(f"Span model saved to {save_dir}")


def compute_span_metrics(all_preds, all_labels, all_masks):
    pred_tags = []
    gold_tags = []
    example_pred_has_halluc = []
    example_gold_has_halluc = []

    for preds, labels, mask in zip(all_preds, all_labels, all_masks):
        pred_seq = []
        gold_seq = []
        for p, l, m in zip(preds, labels, mask):
            if not m or l == IGNORE_LABEL:
                continue
            pred_seq.append(ID2LABEL.get(p, "O"))
            gold_seq.append(ID2LABEL.get(l, "O"))

        if pred_seq and gold_seq:
            pred_tags.append(pred_seq)
            gold_tags.append(gold_seq)
            example_pred_has_halluc.append(any(t != "O" for t in pred_seq))
            example_gold_has_halluc.append(any(t != "O" for t in gold_seq))

    span_f1 = seq_f1_score(gold_tags, pred_tags, average="macro", zero_division=0)
    report = seq_classification_report(gold_tags, pred_tags, digits=4, zero_division=0)

    flat_preds = [t for seq in pred_tags for t in seq]
    flat_golds = [t for seq in gold_tags for t in seq]
    from sklearn.metrics import f1_score
    unique_labels = sorted(set(flat_golds + flat_preds))
    token_f1 = f1_score(flat_golds, flat_preds, labels=unique_labels, average="macro", zero_division=0)
    example_f1 = f1_score(example_gold_has_halluc, example_pred_has_halluc, average="binary", zero_division=0)

    return {
        "span_f1": span_f1,
        "token_f1": token_f1,
        "example_f1": example_f1,
        "report": report,
    }


def build_loss_fn(config):
    """Build CrossEntropyLoss with optional class weights and label smoothing."""
    class_weights = config["training"].get("class_weights", None)
    label_smoothing = config["training"].get("label_smoothing", 0.0)

    if class_weights:
        weight = torch.tensor(class_weights, dtype=torch.float32).cuda()
        logger.info(f"Using class weights: {class_weights}, label_smoothing: {label_smoothing}")
    else:
        weight = None

    return nn.CrossEntropyLoss(
        weight=weight,
        ignore_index=IGNORE_LABEL,
        label_smoothing=label_smoothing,
    )


def train_one_epoch(model, dataloader, optimizer, scheduler, scaler, config, epoch, loss_fn):
    model.train()
    total_loss = 0
    accum_steps = config["training"]["gradient_accumulation_steps"]
    log_interval = config["output"]["log_every_n_steps"]
    use_crf = config["model"].get("use_crf", False)

    progress = tqdm(dataloader, desc=f"Epoch {epoch} [Train]", leave=False)
    optimizer.zero_grad()

    for step, batch in enumerate(progress):
        input_ids = batch["input_ids"].cuda()
        attention_mask = batch["attention_mask"].cuda()
        labels = batch["labels"].cuda()
        label_mask = batch["label_mask"].cuda()

        with autocast("cuda", dtype=torch.float16, enabled=config["training"]["fp16"]):
            result = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels if use_crf else None,
                label_mask=label_mask,
            )

            if use_crf:
                loss = result["loss"] / accum_steps
            else:
                # Use weighted CrossEntropyLoss
                emissions = result["emissions"]  # (batch, seq_len, num_labels)
                loss = loss_fn(emissions.view(-1, emissions.size(-1)), labels.view(-1))
                loss = loss / accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["training"]["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        step_loss = loss.item() * accum_steps
        total_loss += step_loss
        progress.set_postfix(loss=f"{step_loss:.4f}")

        if (step + 1) % log_interval == 0:
            avg = total_loss / (step + 1)
            logger.info(f"Epoch {epoch} Step {step+1}: avg_loss={avg:.4f}")

    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(model, dataloader, config, loss_fn, split="Val"):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_masks = []
    use_crf = config["model"].get("use_crf", False)

    for batch in tqdm(dataloader, desc=f"[{split}]", leave=False):
        input_ids = batch["input_ids"].cuda()
        attention_mask = batch["attention_mask"].cuda()
        labels = batch["labels"].cuda()
        label_mask = batch["label_mask"].cuda()

        with autocast("cuda", dtype=torch.float16, enabled=config["training"]["fp16"]):
            result = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels if use_crf else None,
                label_mask=label_mask,
            )

            if use_crf:
                total_loss += result["loss"].item()
            else:
                emissions = result["emissions"]
                loss = loss_fn(emissions.view(-1, emissions.size(-1)), labels.view(-1))
                total_loss += loss.item()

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

    avg_loss = total_loss / len(dataloader)
    metrics = compute_span_metrics(all_preds, all_labels, all_masks)
    metrics["loss"] = avg_loss
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    exp_name = config["experiment"]["name"]

    checkpoint_dir = Path(config["output"]["checkpoint_dir"]) / f"span_{exp_name}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(str(checkpoint_dir / "train.log"))
    set_seed(config["experiment"]["seed"])

    logger.info(f"=== Span V2 Training ===")
    logger.info(f"Config: {json.dumps(config, indent=2)}")
    log_gpu_memory("Init")

    # Tokenizer
    model_name = config["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Data
    logger.info("Preparing datasets...")
    train_ds, val_ds, test_ds = prepare_span_data(config, tokenizer)

    train_loader = DataLoader(
        train_ds, batch_size=config["training"]["batch_size"],
        shuffle=True, num_workers=config["training"]["dataloader_num_workers"],
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config["training"]["batch_size"] * 2,
        shuffle=False, num_workers=config["training"]["dataloader_num_workers"],
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=config["training"]["batch_size"] * 2,
        shuffle=False, num_workers=config["training"]["dataloader_num_workers"],
        pin_memory=True,
    )

    # Model
    model = DeBERTaSpanDetector(
        model_name=model_name,
        num_labels=config["model"]["num_labels"],
        dropout=config["model"].get("dropout", 0.1),
        use_crf=config["model"].get("use_crf", False),
    )

    if config["model"].get("gradient_checkpointing", False):
        model.deberta.gradient_checkpointing_enable()

    model.cuda()
    log_gpu_memory("After model load")

    # Loss function (weighted CE for non-CRF mode)
    loss_fn = build_loss_fn(config)

    # Optimizer — backbone vs head 분리
    backbone_lr = config["training"]["backbone_lr"]
    head_lr = config["training"].get("head_lr", config["training"].get("crf_lr", 5e-4))
    weight_decay = config["training"]["weight_decay"]

    param_groups = model.get_param_groups(
        backbone_lr=backbone_lr,
        crf_lr=head_lr,
        weight_decay=weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)

    total_steps = len(train_loader) // config["training"]["gradient_accumulation_steps"] * config["training"]["epochs"]
    warmup_steps = int(total_steps * config["training"]["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = GradScaler("cuda", enabled=config["training"]["fp16"])

    # Early stopping
    es_config = config["early_stopping"]
    early_stopping = EarlyStopping(
        patience=es_config["patience"],
        mode=es_config["mode"],
    ) if es_config["enabled"] else None

    # Training loop
    best_metric = None
    train_log = []

    for epoch in range(1, config["training"]["epochs"] + 1):
        logger.info(f"=== Epoch {epoch}/{config['training']['epochs']} ===")

        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, config, epoch, loss_fn)
        val_metrics = evaluate(model, val_loader, config, loss_fn, "Val")

        log_entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_span_f1": round(val_metrics["span_f1"], 4),
            "val_token_f1": round(val_metrics["token_f1"], 4),
            "val_example_f1": round(val_metrics["example_f1"], 4),
        }
        train_log.append(log_entry)

        logger.info(
            f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_metrics['loss']:.4f}, "
            f"val_span_f1={val_metrics['span_f1']:.4f}, val_token_f1={val_metrics['token_f1']:.4f}, "
            f"val_example_f1={val_metrics['example_f1']:.4f}"
        )
        log_gpu_memory(f"Epoch {epoch}")

        # Save best
        metric_name = es_config["metric"]
        if metric_name == "val_span_f1":
            es_metric_val = val_metrics["span_f1"]
        elif metric_name == "val_loss":
            es_metric_val = val_metrics["loss"]
        else:
            es_metric_val = val_metrics.get("token_f1", val_metrics["span_f1"])

        is_best = best_metric is None or (
            es_metric_val < best_metric if es_config["mode"] == "min" else es_metric_val > best_metric
        )

        if is_best:
            best_metric = es_metric_val
            save_span_model(model, tokenizer, str(checkpoint_dir / "best"), config)
            logger.info(f"New best model saved ({metric_name}={es_metric_val:.4f})")

        if early_stopping and early_stopping(es_metric_val):
            logger.info(f"Early stopping triggered at epoch {epoch}")
            break

    # Save final
    save_span_model(model, tokenizer, str(checkpoint_dir / "final"), config)

    with open(checkpoint_dir / "train_log.json", "w") as f:
        json.dump(train_log, f, indent=2)

    # Test
    logger.info("=== Test Evaluation ===")
    test_metrics = evaluate(model, test_loader, config, loss_fn, "Test")
    logger.info(
        f"Test: loss={test_metrics['loss']:.4f}, span_f1={test_metrics['span_f1']:.4f}, "
        f"token_f1={test_metrics['token_f1']:.4f}, example_f1={test_metrics['example_f1']:.4f}"
    )
    logger.info(f"\n{test_metrics['report']}")

    with open(checkpoint_dir / "test_results.json", "w") as f:
        json.dump({
            "loss": test_metrics["loss"],
            "span_f1": test_metrics["span_f1"],
            "token_f1": test_metrics["token_f1"],
            "example_f1": test_metrics["example_f1"],
            "report": test_metrics["report"],
        }, f, indent=2)

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
