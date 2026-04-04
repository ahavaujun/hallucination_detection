"""
TabPFN을 사용한 환각 탐지 예측.

팀원의 feature_matrix (nli_score, ner_jaccard, sbert_cosine, rouge_l)를
TabPFN으로 학습/예측한다.

Usage:
    python scripts/predict_tabpfn.py --data_dir minsu/26-1-YAI-NLP-project/splits
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix,
)
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import setup_logging

logger = logging.getLogger(__name__)

FEATURE_COLS_BASE = ["nli_score", "ner_jaccard", "sbert_cosine", "rouge_l"]
FEATURE_COLS_FT = ["nli_score_ft", "ner_jaccard", "sbert_cosine", "rouge_l",
                   "span_halluc_ratio", "span_halluc_count", "span_max_prob"]
FEATURE_COLS_SPAN = ["nli_score", "ner_jaccard", "sbert_cosine", "rouge_l",
                     "span_halluc_ratio", "span_halluc_count", "span_max_prob"]


def load_splits(data_dir: str):
    """팀원의 train/val/test split 로드."""
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    val = pd.read_csv(data_dir / "val.csv")
    test = pd.read_csv(data_dir / "test.csv")

    logger.info(f"Loaded: train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test


def prepare_features(df: pd.DataFrame, feature_cols: list, use_domain: bool = True):
    """Feature 컬럼 추출 + domain encoding."""
    X = df[feature_cols].copy()

    if use_domain and "domain" in df.columns:
        le = LabelEncoder()
        X["domain_enc"] = le.fit_transform(df["domain"])

    # NaN 처리
    X = X.fillna(0)

    return X.values, df["label"].values


def find_best_threshold(y_true, y_proba, start=0.05, end=0.95, step=0.01):
    """Validation set에서 F1 최대화하는 threshold 탐색."""
    best_f1 = 0
    best_thresh = 0.5

    for thresh in np.arange(start, end, step):
        preds = (y_proba >= thresh).astype(int)
        f1 = f1_score(y_true, preds)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh

    return best_thresh, best_f1


def evaluate_per_domain(df: pd.DataFrame, y_true, y_pred, y_proba):
    """도메인별 성능 평가."""
    results = {}
    for domain in df["domain"].unique():
        mask = df["domain"] == domain
        d_true = y_true[mask]
        d_pred = y_pred[mask]
        d_proba = y_proba[mask]

        results[domain] = {
            "accuracy": accuracy_score(d_true, d_pred),
            "f1": f1_score(d_true, d_pred, zero_division=0),
            "auroc": roc_auc_score(d_true, d_proba) if len(set(d_true)) > 1 else 0,
            "support": int(mask.sum()),
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="minsu/26-1-YAI-NLP-project/splits")
    parser.add_argument("--feature_csv", type=str, default=None,
                        help="Fine-tuned feature CSV (지정하면 data_dir 대신 이걸 split해서 사용)")
    parser.add_argument("--use_ft_features", action="store_true", default=False,
                        help="Fine-tuned features (nli_score_ft, span_*) 사용")
    parser.add_argument("--use_span_features", action="store_true", default=False,
                        help="기존 nli_score + span features 사용 (leakage 없음)")
    parser.add_argument("--use_domain", action="store_true", default=True,
                        help="domain을 feature로 포함")
    parser.add_argument("--output_dir", type=str, default="outputs/tabpfn_results")
    args = parser.parse_args()

    setup_logging()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 데이터 로드
    if args.feature_csv:
        # Fine-tuned feature CSV에서 로드 + 자체 split
        logger.info(f"Loading feature CSV: {args.feature_csv}")
        full_df = pd.read_csv(args.feature_csv)
        from sklearn.model_selection import train_test_split
        train_df, temp_df = train_test_split(full_df, test_size=0.3, random_state=42, stratify=full_df["label"])
        val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df["label"])
        logger.info(f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    else:
        train_df, val_df, test_df = load_splits(args.data_dir)

    # Feature 선택
    if args.use_ft_features:
        feature_cols = [c for c in FEATURE_COLS_FT if c in train_df.columns]
        logger.info(f"Using fine-tuned features: {feature_cols}")
    elif args.use_span_features:
        feature_cols = [c for c in FEATURE_COLS_SPAN if c in train_df.columns]
        logger.info(f"Using base + span features: {feature_cols}")
    else:
        feature_cols = FEATURE_COLS_BASE.copy()

    # Feature 준비
    X_train, y_train = prepare_features(train_df, feature_cols, args.use_domain)
    X_val, y_val = prepare_features(val_df, feature_cols, args.use_domain)
    X_test, y_test = prepare_features(test_df, feature_cols, args.use_domain)

    logger.info(f"Features: {feature_cols} + domain_enc={args.use_domain}")
    logger.info(f"X_train shape: {X_train.shape}")

    # TabPFN
    try:
        from tabpfn import TabPFNClassifier
    except ImportError:
        logger.error("tabpfn not installed. Run: pip install tabpfn")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Training TabPFN on {device}...")
    clf = TabPFNClassifier(device=device, ignore_pretraining_limits=True)

    # TabPFN은 최대 10,000개 학습 샘플 제한이 있음
    if len(X_train) > 10000:
        logger.warning(f"TabPFN max 10K samples. Sampling from {len(X_train)} to 10000.")
        np.random.seed(42)
        indices = np.random.choice(len(X_train), 10000, replace=False)
        X_train_fit = X_train[indices]
        y_train_fit = y_train[indices]
    else:
        X_train_fit = X_train
        y_train_fit = y_train

    clf.fit(X_train_fit, y_train_fit)
    logger.info("TabPFN fitted.")

    # Validation: threshold 탐색
    val_proba = clf.predict_proba(X_val)[:, 1]
    best_thresh, best_val_f1 = find_best_threshold(y_val, val_proba)
    logger.info(f"Best threshold: {best_thresh:.2f} (val F1: {best_val_f1:.4f})")

    # Test 예측
    test_proba = clf.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= best_thresh).astype(int)

    # 전체 메트릭
    test_acc = accuracy_score(y_test, test_pred)
    test_f1 = f1_score(y_test, test_pred)
    test_auroc = roc_auc_score(y_test, test_proba)

    logger.info("=== Test Results ===")
    logger.info(f"Accuracy: {test_acc:.4f}")
    logger.info(f"F1: {test_f1:.4f}")
    logger.info(f"AUROC: {test_auroc:.4f}")
    logger.info(f"Threshold: {best_thresh:.2f}")

    report = classification_report(y_test, test_pred, digits=4)
    logger.info(f"\n{report}")

    # 도메인별 성능
    domain_results = evaluate_per_domain(test_df, y_test, test_pred, test_proba)
    logger.info("=== Per-Domain Results ===")
    for domain, metrics in domain_results.items():
        logger.info(
            f"  {domain}: acc={metrics['accuracy']:.4f}, f1={metrics['f1']:.4f}, "
            f"auroc={metrics['auroc']:.4f}, n={metrics['support']}"
        )

    # 결과 저장
    results = {
        "overall": {
            "accuracy": test_acc,
            "f1": test_f1,
            "auroc": test_auroc,
            "threshold": best_thresh,
        },
        "per_domain": domain_results,
        "classification_report": report,
        "features": feature_cols + (["domain_enc"] if args.use_domain else []),
    }

    import json
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    # 예측 결과 저장
    test_df = test_df.copy()
    test_df["tabpfn_proba"] = test_proba
    test_df["tabpfn_pred"] = test_pred
    test_df.to_csv(output_dir / "test_predictions.csv", index=False)

    logger.info(f"Results saved to {output_dir}")

    # 팀원 XGBoost와 비교 참고
    logger.info("\n=== 참고: 팀원 XGBoost 결과 ===")
    logger.info("XGBoost v3 (all4): AUROC 0.8194, threshold 0.40")


if __name__ == "__main__":
    main()
