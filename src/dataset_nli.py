import json
import logging
from pathlib import Path

import torch
from torch.utils.data import Dataset
from datasets import load_dataset

logger = logging.getLogger(__name__)

# Label mapping
NLI_LABELS = {"entailment": 0, "neutral": 1, "contradiction": 2}
BINARY_LABELS = {"entailment": 0, "contradiction": 1}


class NLIHallucinationDataset(Dataset):
    def __init__(self, samples: list, tokenizer, max_length: int = 512, num_labels: int = 3):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.num_labels = num_labels

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        context = sample["context"]
        response = sample["response"]
        label = sample["label"]

        if self.num_labels == 2:
            # Binary: entailment=0, contradiction=1
            label = 0 if label == 0 else 1

        encoding = self.tokenizer(
            context,
            response,
            max_length=self.max_length,
            padding="max_length",
            truncation="longest_first",
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding.get("token_type_ids", torch.zeros_like(encoding["input_ids"])).squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def load_halubench(dataset_name: str = "PatronusAI/HaluBench") -> list:
    """Load HaluBench and convert to NLI format."""
    logger.info(f"Loading HaluBench from {dataset_name}")
    ds = load_dataset(dataset_name, split="test")

    samples = []
    for row in ds:
        context = row.get("passage", "") or ""
        question = row.get("question", "") or ""
        response = row.get("answer", "") or ""

        # Combine question + passage as context
        if question:
            context = f"Question: {question}\n\nContext: {context}"

        label_str = row.get("label", "").strip().upper()
        if label_str == "PASS":
            label = NLI_LABELS["entailment"]
        elif label_str == "FAIL":
            label = NLI_LABELS["contradiction"]
        else:
            continue

        samples.append({"context": context, "response": response, "label": label})

    logger.info(f"Loaded {len(samples)} samples from HaluBench")
    return samples


def load_ragtruth_nli(ragtruth_dir: str) -> list:
    """Load RAGTruth response-level data and convert to NLI format."""
    ragtruth_dir = Path(ragtruth_dir)
    response_file = ragtruth_dir / "dataset" / "response.jsonl"
    source_file = ragtruth_dir / "dataset" / "source_info.jsonl"

    # Load source info
    sources = {}
    with open(source_file, "r") as f:
        for line in f:
            obj = json.loads(line)
            sources[obj["source_id"]] = obj

    # Load responses and create NLI samples
    samples = []
    with open(response_file, "r") as f:
        for line in f:
            obj = json.loads(line)
            source_id = obj["source_id"]
            if source_id not in sources:
                continue

            source = sources[source_id]
            context = source.get("source_info", "") or ""
            prompt = source.get("prompt", "") or ""
            if prompt:
                context = f"Question: {prompt}\n\nContext: {context}"

            response_text = obj.get("response", "")
            halluc_labels = obj.get("labels", [])

            # No hallucination labels → entailment, otherwise → contradiction
            if not halluc_labels:
                label = NLI_LABELS["entailment"]
            else:
                label = NLI_LABELS["contradiction"]

            samples.append({"context": context, "response": response_text, "label": label})

    logger.info(f"Loaded {len(samples)} samples from RAGTruth (response-level)")
    return samples


def prepare_nli_data(config: dict, tokenizer):
    """Prepare combined NLI dataset with train/val/test splits."""
    # Load both datasets
    halubench_samples = load_halubench(config["data"]["halubench_name"])
    ragtruth_samples = load_ragtruth_nli(config["data"]["ragtruth_dir"])

    all_samples = halubench_samples + ragtruth_samples
    logger.info(f"Total NLI samples: {len(all_samples)}")

    # Shuffle and split
    import random
    random.shuffle(all_samples)

    n = len(all_samples)
    train_end = int(n * config["data"]["train_ratio"])
    val_end = train_end + int(n * config["data"]["val_ratio"])

    train_samples = all_samples[:train_end]
    val_samples = all_samples[train_end:val_end]
    test_samples = all_samples[val_end:]

    logger.info(f"Split: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")

    num_labels = config["model"]["num_labels"]
    max_length = config["model"]["max_seq_length"]

    train_ds = NLIHallucinationDataset(train_samples, tokenizer, max_length, num_labels)
    val_ds = NLIHallucinationDataset(val_samples, tokenizer, max_length, num_labels)
    test_ds = NLIHallucinationDataset(test_samples, tokenizer, max_length, num_labels)

    return train_ds, val_ds, test_ds
