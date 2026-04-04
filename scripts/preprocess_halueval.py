"""
HaluEval general subset을 span-level BIO 태깅 학습용 포맷으로 변환.

HaluEval general subset 구조:
  - user_query: 사용자 질문
  - chatgpt_response: LLM 응답
  - hallucination: "yes" / "no"
  - hallucination_spans: 환각 텍스트 리스트 (char offset 없음 → string.find로 추출)

Usage:
    python scripts/preprocess_halueval.py --config configs/span_finetune_v2.yaml
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import load_config, setup_logging
from src.dataset_span import LABEL2ID, IGNORE_LABEL

logger = logging.getLogger(__name__)


def find_span_offsets(response: str, span_texts: list) -> list:
    """
    hallucination_spans 텍스트에서 string.find로 char offset 추출.

    HaluEval의 hallucination_spans는 텍스트만 있고 start/end가 없음.
    response 안에서 해당 텍스트를 찾아서 offset을 만든다.
    """
    spans = []
    for text in span_texts:
        text = text.strip()
        if not text:
            continue

        # 멀티라인 span일 수 있음 (\n으로 여러 span이 합쳐진 경우)
        # 개별 라인으로 분리해서 각각 찾기
        sub_spans = text.split("\n")
        for sub in sub_spans:
            sub = sub.strip()
            if not sub:
                continue

            start = response.find(sub)
            if start == -1:
                # 정확 매칭 실패 → 앞뒤 공백 제거 후 재시도
                sub_clean = sub.strip()
                start = response.find(sub_clean)
                if start == -1:
                    logger.debug(f"Span not found in response: '{sub[:50]}...'")
                    continue
                sub = sub_clean

            end = start + len(sub)
            spans.append({"start": start, "end": end, "text": sub})

    return spans


def char_spans_to_bio_labels(response_text: str, spans: list, tokenizer):
    """Character-level spans → token-level BIO labels."""
    resp_tokens = tokenizer(
        response_text,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    offset_mapping = resp_tokens["offset_mapping"]
    num_resp_tokens = len(offset_mapping)

    bio_labels = [LABEL2ID["O"]] * num_resp_tokens

    for span in spans:
        span_start = span["start"]
        span_end = span["end"]

        first_token = True
        for tok_idx, (tok_start, tok_end) in enumerate(offset_mapping):
            if tok_end == 0 and tok_start == 0:
                continue
            if tok_start < span_end and tok_end > span_start:
                if first_token:
                    bio_labels[tok_idx] = LABEL2ID["B-HALLUC"]
                    first_token = False
                else:
                    bio_labels[tok_idx] = LABEL2ID["I-HALLUC"]

    return bio_labels, num_resp_tokens


def process_record(record: dict, tokenizer, max_length: int = 1024):
    """
    HaluEval 레코드 → 모델 입력 형식.

    Input: [CLS] context [SEP] response [SEP]
    """
    context = record["context"]
    response_text = record["response"]
    spans = record["spans"]

    # Tokenize separately
    ctx_tokens = tokenizer(context, add_special_tokens=False)
    resp_tokens = tokenizer(response_text, add_special_tokens=False, return_offsets_mapping=True)

    ctx_ids = ctx_tokens["input_ids"]
    resp_ids = resp_tokens["input_ids"]

    cls_id = tokenizer.cls_token_id or tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id or tokenizer.eos_token_id

    # Truncation: context 우선 자르기
    special_tokens_count = 3
    max_resp_len = len(resp_ids)
    max_ctx_len = max_length - special_tokens_count - max_resp_len

    if max_ctx_len < 0:
        max_ctx_len = max_length // 4
        max_resp_len = max_length - special_tokens_count - max_ctx_len

    if len(ctx_ids) > max_ctx_len:
        ctx_ids = ctx_ids[:max_ctx_len]
    if len(resp_ids) > max_resp_len:
        resp_ids = resp_ids[:max_resp_len]

    input_ids = [cls_id] + ctx_ids + [sep_id] + resp_ids + [sep_id]

    # BIO labels
    bio_labels, _ = char_spans_to_bio_labels(response_text, spans, tokenizer)
    if len(bio_labels) > len(resp_ids):
        bio_labels = bio_labels[:len(resp_ids)]

    labels = [IGNORE_LABEL] * (1 + len(ctx_ids) + 1) + bio_labels + [IGNORE_LABEL]
    label_mask = [0] * (1 + len(ctx_ids) + 1) + [1] * len(bio_labels) + [0]

    assert len(input_ids) == len(labels) == len(label_mask)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "label_mask": label_mask,
        "has_hallucination": len(spans) > 0,
    }


def main():
    parser = argparse.ArgumentParser(description="Preprocess HaluEval for span-level BIO tagging")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging()

    processed_path = config["data"]["processed_path"]
    max_length = config["model"]["max_seq_length"]
    model_name = config["model"]["name"]

    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Load HaluEval general subset
    logger.info("Loading HaluEval general subset...")
    ds = load_dataset("pminervini/HaluEval", "general", split="data")
    logger.info(f"Loaded {len(ds)} samples from HaluEval general")

    # Convert to records
    records = []
    for row in ds:
        context = row.get("user_query", "") or ""
        response = row.get("chatgpt_response", "") or ""
        halluc = row.get("hallucination", "no")
        span_texts = row.get("hallucination_spans", []) or []

        # string.find로 char offset 추출
        spans = find_span_offsets(response, span_texts) if halluc == "yes" else []

        records.append({
            "context": context,
            "response": response,
            "spans": spans,
            "hallucination": halluc,
        })

    logger.info(f"Total records: {len(records)}")

    # Process each record
    processed = []
    skipped = 0
    halluc_count = 0
    span_found = 0
    span_missed = 0

    for i, record in enumerate(records):
        try:
            sample = process_record(record, tokenizer, max_length)
            processed.append(sample)
            if sample["has_hallucination"]:
                halluc_count += 1
            if record["hallucination"] == "yes" and not record["spans"]:
                span_missed += 1
            if record["hallucination"] == "yes" and record["spans"]:
                span_found += 1
        except Exception as e:
            logger.warning(f"Skipping record {i}: {e}")
            skipped += 1

        if (i + 1) % 500 == 0:
            logger.info(f"Processed {i + 1}/{len(records)}")

    logger.info(
        f"Done. Processed: {len(processed)}, Skipped: {skipped}, "
        f"With hallucination spans: {halluc_count}, "
        f"Span found: {span_found}, Span text not matched: {span_missed}"
    )

    # Save
    output_path = Path(processed_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(processed, f)
    logger.info(f"Saved to {output_path} ({len(processed)} samples)")


if __name__ == "__main__":
    main()
