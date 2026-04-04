"""
Fine-tuned 모델들로 feature 추출 + 기존 feature 유지.

1) nli_score → north-wind/yai-2026-2 (fine-tuned NLI) 로 교체
2) ner_jaccard, sbert_cosine, rouge_l → 기존 feature_matrix.csv에서 유지
3) span_halluc_ratio, span_halluc_count → Span 모델로 새로 추출

Usage (RunPod, GPU):
    CUDA_VISIBLE_DEVICES=0 python scripts/extract_features.py \
        --feature_matrix minsu/26-1-YAI-NLP-project/data/feature_matrix.csv \
        --nli_model north-wind/yai-2026-2 \
        --span_model outputs/checkpoints/span_span_ragtruth_v3/best \
        --span_config configs/span_finetune_v3.yaml \
        --output data/feature_matrix_finetuned.csv
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import load_config, setup_logging
from src.model_span import DeBERTaSpanDetector

logger = logging.getLogger(__name__)


# ============================================================
# NLI Feature (fine-tuned model)
# ============================================================

def load_nli_model(model_name: str, device: str, subfolder: str = None):
    """Fine-tuned NLI 모델 로드."""
    logger.info(f"Loading NLI model: {model_name} (subfolder={subfolder})")
    kwargs = {}
    if subfolder:
        kwargs["subfolder"] = subfolder
    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, **kwargs)
    model.to(device).eval()
    return model, tokenizer


@torch.no_grad()
def compute_nli_scores(contexts, responses, model, tokenizer, device, batch_size=16):
    """Fine-tuned NLI 모델로 nli_score 배치 추출."""
    scores = []
    num_labels = model.config.num_labels

    for i in tqdm(range(0, len(contexts), batch_size), desc="NLI features"):
        batch_ctx = contexts[i:i + batch_size]
        batch_resp = responses[i:i + batch_size]

        encodings = tokenizer(
            batch_ctx, batch_resp,
            max_length=512,
            padding=True,
            truncation="longest_first",
            return_tensors="pt",
        ).to(device)

        outputs = model(**encodings)
        logits = outputs.logits.cpu()

        for logit in logits:
            if num_labels == 1:
                # Regression model: logit은 scalar score
                # sigmoid로 0~1 범위로 변환
                score = torch.sigmoid(logit).item()
                scores.append(score)
            elif num_labels == 3:
                # 3-class: entailment=0, neutral=1, contradiction=2
                probs = torch.softmax(logit, dim=-1).numpy()
                scores.append(float(probs[0]))  # entailment 확률
            else:
                # 2-class: entailment=0, contradiction=1
                probs = torch.softmax(logit, dim=-1).numpy()
                scores.append(float(probs[0]))

    return scores


# ============================================================
# Span Feature (fine-tuned model)
# ============================================================

def load_span_model(model_path: str, config: dict, device: str):
    """Fine-tuned Span 모델 로드."""
    logger.info(f"Loading Span model: {model_path}")
    model = DeBERTaSpanDetector(
        model_name=config["model"]["name"],
        num_labels=config["model"]["num_labels"],
        dropout=config["model"].get("dropout", 0.1),
        use_crf=config["model"].get("use_crf", True),
    )
    state_dict = torch.load(
        Path(model_path) / "model.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.to(device).float().eval()

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return model, tokenizer


@torch.no_grad()
def compute_span_features(contexts, responses, model, tokenizer, device,
                          max_length=1024, batch_size=4):
    """
    Span 모델로 각 response의 환각 feature 추출.

    Returns:
        span_halluc_ratio: 환각 토큰 비율 (B+I 토큰 / 전체 response 토큰)
        span_halluc_count: 환각 span 개수 (B 토큰 수)
        span_max_prob: 환각 확률 최대값
    """
    all_ratios = []
    all_counts = []
    all_max_probs = []
    use_crf = model.use_crf

    for i in tqdm(range(0, len(contexts), batch_size), desc="Span features"):
        batch_ctx = contexts[i:i + batch_size]
        batch_resp = responses[i:i + batch_size]

        # 각 샘플을 개별 토크나이즈 (context + response 경계를 알아야 하므로)
        for ctx, resp in zip(batch_ctx, batch_resp):
            ctx = str(ctx) if pd.notna(ctx) else ""
            resp = str(resp) if pd.notna(resp) else ""

            if not resp.strip():
                all_ratios.append(0.0)
                all_counts.append(0)
                all_max_probs.append(0.0)
                continue

            # Tokenize separately
            ctx_enc = tokenizer(ctx, add_special_tokens=False)
            resp_enc = tokenizer(resp, add_special_tokens=False)

            ctx_ids = ctx_enc["input_ids"]
            resp_ids = resp_enc["input_ids"]

            cls_id = tokenizer.cls_token_id or tokenizer.bos_token_id
            sep_id = tokenizer.sep_token_id or tokenizer.eos_token_id

            # Truncate context
            special_count = 3
            max_resp = len(resp_ids)
            max_ctx = max_length - special_count - max_resp
            if max_ctx < 0:
                max_ctx = max_length // 4
                max_resp = max_length - special_count - max_ctx
            ctx_ids = ctx_ids[:max_ctx]
            resp_ids = resp_ids[:max_resp]

            input_ids = [cls_id] + ctx_ids + [sep_id] + resp_ids + [sep_id]
            attention_mask = [1] * len(input_ids)
            label_mask = [0] * (1 + len(ctx_ids) + 1) + [1] * len(resp_ids) + [0]

            # Pad
            pad_len = max_length - len(input_ids)
            if pad_len > 0:
                input_ids += [tokenizer.pad_token_id] * pad_len
                attention_mask += [0] * pad_len
                label_mask += [0] * pad_len
            else:
                input_ids = input_ids[:max_length]
                attention_mask = attention_mask[:max_length]
                label_mask = label_mask[:max_length]

            # To tensor
            input_ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
            attn_mask_t = torch.tensor([attention_mask], dtype=torch.long, device=device)
            label_mask_t = torch.tensor([label_mask], dtype=torch.bool, device=device)

            result = model(
                input_ids=input_ids_t,
                attention_mask=attn_mask_t,
                label_mask=label_mask_t,
            )

            # Extract predictions for response tokens
            num_resp = len(resp_ids)
            if num_resp == 0:
                all_ratios.append(0.0)
                all_counts.append(0)
                all_max_probs.append(0.0)
                continue

            if use_crf:
                preds = result["predictions"][0]  # list of tag ids
                halluc_tokens = sum(1 for p in preds if p in (1, 2))  # B or I
                halluc_spans = sum(1 for p in preds if p == 1)  # B only
                ratio = halluc_tokens / max(len(preds), 1)

                # Get max probability from emissions
                emissions = result["emissions"][0]  # (seq_len, 3)
                resp_start = 1 + len(ctx_ids) + 1
                resp_emissions = emissions[resp_start:resp_start + num_resp]
                if len(resp_emissions) > 0:
                    probs = torch.softmax(resp_emissions.float(), dim=-1)
                    halluc_prob = (probs[:, 1] + probs[:, 2]).max().item()
                else:
                    halluc_prob = 0.0
            else:
                emissions = result["emissions"][0]  # (seq_len, 3)
                resp_start = 1 + len(ctx_ids) + 1
                resp_emissions = emissions[resp_start:resp_start + num_resp]
                if len(resp_emissions) > 0:
                    probs = torch.softmax(resp_emissions.float(), dim=-1)
                    preds = probs.argmax(dim=-1).cpu().tolist()
                    halluc_tokens = sum(1 for p in preds if p in (1, 2))
                    halluc_spans = sum(1 for p in preds if p == 1)
                    ratio = halluc_tokens / len(preds)
                    halluc_prob = (probs[:, 1] + probs[:, 2]).max().item()
                else:
                    halluc_tokens = 0
                    halluc_spans = 0
                    ratio = 0.0
                    halluc_prob = 0.0

            all_ratios.append(ratio)
            all_counts.append(halluc_spans)
            all_max_probs.append(halluc_prob)

    return all_ratios, all_counts, all_max_probs


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_matrix", type=str, required=True,
                        help="팀원의 기존 feature_matrix.csv 경로")
    parser.add_argument("--nli_model", type=str, default="north-wind/yai-2026-2",
                        help="Fine-tuned NLI 모델 (HuggingFace ID 또는 로컬 경로)")
    parser.add_argument("--nli_subfolder", type=str, default=None,
                        help="HuggingFace 모델 subfolder (예: large-v2)")
    parser.add_argument("--span_model", type=str, default=None,
                        help="Span 모델 체크포인트 경로 (없으면 span feature 생략)")
    parser.add_argument("--span_config", type=str, default=None,
                        help="Span 모델 config YAML")
    parser.add_argument("--output", type=str, default="data/feature_matrix_finetuned.csv")
    parser.add_argument("--nli_batch_size", type=int, default=16)
    args = parser.parse_args()

    setup_logging()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    # 기존 feature matrix 로드
    logger.info(f"Loading feature matrix: {args.feature_matrix}")
    df = pd.read_csv(args.feature_matrix)
    logger.info(f"Loaded {len(df)} rows, columns: {list(df.columns)}")

    contexts = df["context"].fillna("").tolist()
    questions = df["question"].fillna("").tolist()
    responses = df["response"].fillna("").tolist()

    # Context에 question 포함 (팀원 방식과 동일)
    full_contexts = []
    for ctx, q in zip(contexts, questions):
        if q:
            full_contexts.append(f"{ctx} {q}")
        else:
            full_contexts.append(ctx)

    # 1) NLI feature 교체
    nli_model, nli_tokenizer = load_nli_model(args.nli_model, device, args.nli_subfolder)
    nli_scores = compute_nli_scores(
        full_contexts, responses, nli_model, nli_tokenizer, device,
        batch_size=args.nli_batch_size,
    )
    df["nli_score_ft"] = nli_scores
    logger.info(f"NLI feature extracted. mean={np.mean(nli_scores):.4f}")

    # NLI 모델 메모리 해제
    del nli_model, nli_tokenizer
    torch.cuda.empty_cache()

    # 2) Span features 추가
    if args.span_model and args.span_config:
        span_config = load_config(args.span_config)
        span_model, span_tokenizer = load_span_model(args.span_model, span_config, device)

        ratios, counts, max_probs = compute_span_features(
            full_contexts, responses, span_model, span_tokenizer, device,
            max_length=span_config["model"]["max_seq_length"],
        )
        df["span_halluc_ratio"] = ratios
        df["span_halluc_count"] = counts
        df["span_max_prob"] = max_probs

        logger.info(
            f"Span features extracted. "
            f"ratio mean={np.mean(ratios):.4f}, "
            f"count mean={np.mean(counts):.2f}, "
            f"max_prob mean={np.mean(max_probs):.4f}"
        )

        del span_model, span_tokenizer
        torch.cuda.empty_cache()

    # 저장
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved to {output_path} ({len(df)} rows, {len(df.columns)} columns)")
    logger.info(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()
