import json
import logging
from pathlib import Path

import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

LABEL2ID = {"O": 0, "B-HALLUC": 1, "I-HALLUC": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
IGNORE_LABEL = -100


class SpanBIODataset(Dataset):
    """Dataset for span-level BIO hallucination tagging."""

    def __init__(self, samples: list, tokenizer, max_length: int = 1024):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        input_ids = sample["input_ids"][:self.max_length]
        labels = sample["labels"][:self.max_length]
        label_mask = sample["label_mask"][:self.max_length]

        seq_len = len(input_ids)
        pad_len = self.max_length - seq_len

        attention_mask = [1] * seq_len + [0] * pad_len
        input_ids = input_ids + [self.tokenizer.pad_token_id] * pad_len
        labels = labels + [IGNORE_LABEL] * pad_len
        label_mask = label_mask + [0] * pad_len

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "label_mask": torch.tensor(label_mask, dtype=torch.bool),
        }


def load_processed_span_data(processed_path: str) -> list:
    """Load pre-processed span data from JSON."""
    logger.info(f"Loading processed span data from {processed_path}")
    with open(processed_path, "r") as f:
        data = json.load(f)
    logger.info(f"Loaded {len(data)} samples")
    return data


def prepare_span_data(config: dict, tokenizer):
    """Load processed data and create train/val/test datasets."""
    import random

    processed_path = config["data"]["processed_path"]
    all_samples = load_processed_span_data(processed_path)

    random.shuffle(all_samples)
    n = len(all_samples)
    train_end = int(n * config["data"]["train_ratio"])
    val_end = train_end + int(n * config["data"]["val_ratio"])

    train_samples = all_samples[:train_end]
    val_samples = all_samples[train_end:val_end]
    test_samples = all_samples[val_end:]

    logger.info(f"Split: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")

    max_length = config["model"]["max_seq_length"]

    train_ds = SpanBIODataset(train_samples, tokenizer, max_length)
    val_ds = SpanBIODataset(val_samples, tokenizer, max_length)
    test_ds = SpanBIODataset(test_samples, tokenizer, max_length)

    return train_ds, val_ds, test_ds
