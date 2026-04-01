"""
RAGTruth 데이터를 span-level BIO 태깅 학습용 포맷으로 변환.

Usage:
    python scripts/preprocess_ragtruth.py --config configs/span_finetune.yaml
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import load_config, setup_logging
from src.dataset_span import LABEL2ID, IGNORE_LABEL

logger = logging.getLogger(__name__)


def load_ragtruth_raw(ragtruth_dir: str):
    """Load and join response.jsonl + source_info.jsonl."""
    ragtruth_dir = Path(ragtruth_dir)
    source_file = ragtruth_dir / "dataset" / "source_info.jsonl"
    response_file = ragtruth_dir / "dataset" / "response.jsonl"

    # Load sources
    sources = {}
    with open(source_file, "r") as f:
        for line in f:
            obj = json.loads(line)
            sources[obj["source_id"]] = obj

    # Load responses and join
    records = []
    with open(response_file, "r") as f:
        for line in f:
            obj = json.loads(line)
            source_id = obj["source_id"]
            if source_id not in sources:
                logger.warning(f"source_id {source_id} not found, skipping")
                continue
            source = sources[source_id]
            records.append({
                "response_id": obj.get("id", ""),
                "source_id": source_id,
                "context": source.get("source_info", "") or "",
                "prompt": source.get("prompt", "") or "",
                "task_type": source.get("task_type", ""),
                "response": obj.get("response", ""),
                "hallucination_spans": obj.get("labels", []),
                "split": obj.get("split", "train"),
            })

    logger.info(f"Loaded {len(records)} response records from RAGTruth")
    return records


def char_spans_to_bio_labels(
    response_text: str,
    hallucination_spans: list,
    tokenizer,
    response_token_offset: int,
    response_encoding,
):
    """
    Convert character-level hallucination spans to token-level BIO labels.

    Args:
        response_text: The raw response text
        hallucination_spans: List of {text, start, end, ...} dicts (char offsets within response)
        tokenizer: HuggingFace tokenizer
        response_token_offset: Token index where response starts in the full sequence
        response_encoding: Tokenizer output for the response text alone (for offset_mapping)

    Returns:
        List of BIO label ids aligned to response tokens
    """
    # Tokenize response alone with offset mapping
    resp_tokens = tokenizer(
        response_text,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    offset_mapping = resp_tokens["offset_mapping"]  # list of (char_start, char_end) per token
    num_resp_tokens = len(offset_mapping)

    # Initialize all as O
    bio_labels = [LABEL2ID["O"]] * num_resp_tokens

    # For each hallucination span, find overlapping tokens
    for span in hallucination_spans:
        span_start = span["start"]
        span_end = span["end"]

        first_token = True
        for tok_idx, (tok_start, tok_end) in enumerate(offset_mapping):
            if tok_end == 0 and tok_start == 0:
                continue  # skip special tokens or padding
            # Check overlap between token span and hallucination span
            if tok_start < span_end and tok_end > span_start:
                if first_token:
                    bio_labels[tok_idx] = LABEL2ID["B-HALLUC"]
                    first_token = False
                else:
                    bio_labels[tok_idx] = LABEL2ID["I-HALLUC"]

    return bio_labels, num_resp_tokens


def process_record(record: dict, tokenizer, max_length: int = 1024):
    """
    Process a single record into model input format.

    Input format: [CLS] context [SEP] response [SEP]
    Labels: IGNORE_LABEL for context tokens, BIO labels for response tokens
    """
    context = record["context"]
    prompt = record["prompt"]
    response_text = record["response"]
    halluc_spans = record["hallucination_spans"]

    # Build context (optionally prepend prompt/question)
    if prompt:
        full_context = f"{prompt} {context}"
    else:
        full_context = context

    # Tokenize context and response separately to know boundaries
    ctx_tokens = tokenizer(
        full_context,
        add_special_tokens=False,
    )
    resp_tokens = tokenizer(
        response_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )

    ctx_ids = ctx_tokens["input_ids"]
    resp_ids = resp_tokens["input_ids"]

    # Account for special tokens: [CLS] ctx [SEP] resp [SEP]
    # DeBERTa uses [CLS]=1, [SEP]=2
    cls_id = tokenizer.cls_token_id or tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id or tokenizer.eos_token_id

    # Calculate available space for context (truncate context if needed)
    special_tokens_count = 3  # [CLS], [SEP], [SEP]
    max_resp_len = len(resp_ids)
    max_ctx_len = max_length - special_tokens_count - max_resp_len

    if max_ctx_len < 0:
        # Response itself is too long, truncate response too
        max_ctx_len = max_length // 4
        max_resp_len = max_length - special_tokens_count - max_ctx_len

    if len(ctx_ids) > max_ctx_len:
        # Truncate context, keeping the beginning (front priority)
        ctx_ids = ctx_ids[:max_ctx_len]

    if len(resp_ids) > max_resp_len:
        resp_ids = resp_ids[:max_resp_len]

    # Build input_ids
    input_ids = [cls_id] + ctx_ids + [sep_id] + resp_ids + [sep_id]

    # Response tokens start after [CLS] + ctx + [SEP]
    response_token_offset = 1 + len(ctx_ids) + 1

    # Get BIO labels for response tokens
    bio_labels, num_resp_tokens = char_spans_to_bio_labels(
        response_text, halluc_spans, tokenizer, response_token_offset, resp_tokens
    )

    # Truncate bio_labels if response was truncated
    if len(bio_labels) > len(resp_ids):
        bio_labels = bio_labels[:len(resp_ids)]

    # Build full label sequence
    # [CLS] + context tokens + [SEP] → all IGNORE_LABEL
    # response tokens → BIO labels
    # final [SEP] → IGNORE_LABEL
    labels = [IGNORE_LABEL] * (1 + len(ctx_ids) + 1) + bio_labels + [IGNORE_LABEL]

    # Build label_mask: 1 for response tokens, 0 elsewhere
    label_mask = [0] * (1 + len(ctx_ids) + 1) + [1] * len(bio_labels) + [0]

    assert len(input_ids) == len(labels) == len(label_mask), (
        f"Length mismatch: input_ids={len(input_ids)}, labels={len(labels)}, label_mask={len(label_mask)}"
    )

    return {
        "input_ids": input_ids,
        "labels": labels,
        "label_mask": label_mask,
        "response_id": record.get("response_id", ""),
        "has_hallucination": len(halluc_spans) > 0,
    }


def main():
    parser = argparse.ArgumentParser(description="Preprocess RAGTruth for span-level BIO tagging")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging()

    ragtruth_dir = config["data"]["ragtruth_dir"]
    processed_path = config["data"]["processed_path"]
    max_length = config["model"]["max_seq_length"]
    model_name = config["model"]["name"]

    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Load raw data
    records = load_ragtruth_raw(ragtruth_dir)

    # Process each record
    processed = []
    skipped = 0
    halluc_count = 0

    for i, record in enumerate(records):
        try:
            sample = process_record(record, tokenizer, max_length)
            processed.append(sample)
            if sample["has_hallucination"]:
                halluc_count += 1
        except Exception as e:
            logger.warning(f"Skipping record {i} ({record.get('response_id', '?')}): {e}")
            skipped += 1

        if (i + 1) % 500 == 0:
            logger.info(f"Processed {i + 1}/{len(records)} records")

    logger.info(
        f"Done. Processed: {len(processed)}, Skipped: {skipped}, "
        f"With hallucination: {halluc_count}, Without: {len(processed) - halluc_count}"
    )

    # Save
    output_path = Path(processed_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(processed, f)
    logger.info(f"Saved processed data to {output_path} ({len(processed)} samples)")


if __name__ == "__main__":
    main()
