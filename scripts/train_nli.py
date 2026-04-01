"""
Task 1: NLI Fine-tuning for response-level hallucination detection.

Usage:
    CUDA_VISIBLE_DEVICES=0 python scripts/train_nli.py --config configs/nli_finetune.yaml
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import load_config, set_seed, setup_logging, log_gpu_memory, EarlyStopping, save_checkpoint
from src.dataset_nli import prepare_nli_data

logger = logging.getLogger(__name__)


def train_one_epoch(model, dataloader, optimizer, scheduler, scaler, config, epoch):
    model.train()
    total_loss = 0
    num_steps = 0
    accum_steps = config["training"]["gradient_accumulation_steps"]
    log_interval = config["output"]["log_every_n_steps"]

    progress = tqdm(dataloader, desc=f"Epoch {epoch} [Train]", leave=False)
    optimizer.zero_grad()

    for step, batch in enumerate(progress):
        batch = {k: v.cuda() for k, v in batch.items()}

        with autocast(dtype=torch.float16, enabled=config["training"]["fp16"]):
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = outputs.loss / accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["training"]["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            num_steps += 1

        total_loss += outputs.loss.item()
        progress.set_postfix(loss=f"{outputs.loss.item():.4f}")

        if (step + 1) % log_interval == 0:
            avg = total_loss / (step + 1)
            logger.info(f"Epoch {epoch} Step {step+1}: avg_loss={avg:.4f}")

    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(model, dataloader, config, split="Val"):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    for batch in tqdm(dataloader, desc=f"[{split}]", leave=False):
        batch = {k: v.cuda() for k, v in batch.items()}

        with autocast(dtype=torch.float16, enabled=config["training"]["fp16"]):
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )

        total_loss += outputs.loss.item()
        preds = outputs.logits.argmax(dim=-1).cpu().tolist()
        labels = batch["labels"].cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels)

    avg_loss = total_loss / len(dataloader)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")

    return {"loss": avg_loss, "accuracy": acc, "f1": f1, "preds": all_preds, "labels": all_labels}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    exp_name = config["experiment"]["name"]

    # Setup
    checkpoint_dir = Path(config["output"]["checkpoint_dir"]) / f"nli_{exp_name}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(str(checkpoint_dir / "train.log"))
    set_seed(config["experiment"]["seed"])

    logger.info(f"Config: {json.dumps(config, indent=2)}")
    log_gpu_memory("Init")

    # Load tokenizer and model
    model_name = config["model"]["name"]
    num_labels = config["model"]["num_labels"]
    logger.info(f"Loading model: {model_name} (num_labels={num_labels})")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    if config["model"].get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()

    model.cuda()
    log_gpu_memory("After model load")

    # Data
    logger.info("Preparing datasets...")
    train_ds, val_ds, test_ds = prepare_nli_data(config, tokenizer)

    train_loader = DataLoader(
        train_ds,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["dataloader_num_workers"],
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config["training"]["batch_size"] * 2,
        shuffle=False,
        num_workers=config["training"]["dataloader_num_workers"],
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config["training"]["batch_size"] * 2,
        shuffle=False,
        num_workers=config["training"]["dataloader_num_workers"],
        pin_memory=True,
    )

    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    total_steps = len(train_loader) // config["training"]["gradient_accumulation_steps"] * config["training"]["epochs"]
    warmup_steps = int(total_steps * config["training"]["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = GradScaler(enabled=config["training"]["fp16"])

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

        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, config, epoch)
        val_result = evaluate(model, val_loader, config, "Val")

        log_entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_result["loss"], 4),
            "val_accuracy": round(val_result["accuracy"], 4),
            "val_f1": round(val_result["f1"], 4),
        }
        train_log.append(log_entry)

        logger.info(
            f"Epoch {epoch}: train_loss={train_loss:.4f}, "
            f"val_loss={val_result['loss']:.4f}, val_acc={val_result['accuracy']:.4f}, val_f1={val_result['f1']:.4f}"
        )
        log_gpu_memory(f"Epoch {epoch}")

        # Save best
        es_metric_val = val_result["loss"] if es_config["metric"] == "val_loss" else val_result["f1"]
        is_best = best_metric is None or (
            es_metric_val < best_metric if es_config["mode"] == "min" else es_metric_val > best_metric
        )

        if is_best:
            best_metric = es_metric_val
            save_checkpoint(model, tokenizer, str(checkpoint_dir / "best"), config)
            logger.info(f"New best model saved (metric={es_metric_val:.4f})")

        # Early stopping
        if early_stopping and early_stopping(es_metric_val):
            logger.info(f"Early stopping triggered at epoch {epoch}")
            break

    # Save final model
    save_checkpoint(model, tokenizer, str(checkpoint_dir / "final"), config)

    # Save training log
    with open(checkpoint_dir / "train_log.json", "w") as f:
        json.dump(train_log, f, indent=2)

    # Test evaluation
    logger.info("=== Test Evaluation ===")
    test_result = evaluate(model, test_loader, config, "Test")
    logger.info(
        f"Test: loss={test_result['loss']:.4f}, acc={test_result['accuracy']:.4f}, f1={test_result['f1']:.4f}"
    )

    report = classification_report(test_result["labels"], test_result["preds"], digits=4)
    logger.info(f"\n{report}")

    with open(checkpoint_dir / "test_results.json", "w") as f:
        json.dump({
            "loss": test_result["loss"],
            "accuracy": test_result["accuracy"],
            "f1": test_result["f1"],
            "classification_report": report,
        }, f, indent=2)

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
