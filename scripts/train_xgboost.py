"""
XGBoost 학습 + Optuna 튜닝 — fine-tuned feature 포함 비교.

비교 버전:
  v_base:     nli_score + ner_jaccard + sbert_cosine + rouge_l (팀원 baseline)
  v_span:     위 4개 + span_halluc_ratio + span_halluc_count + span_max_prob
  v_span_only: span features만 단독

Usage:
    python scripts/train_xgboost.py --feature_csv data/feature_matrix_finetuned.csv
"""

import argparse
import json
import pickle
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score,
    classification_report,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import setup_logging

logger = logging.getLogger(__name__)

RANDOM_SEED = 42
N_TRIALS = 100

FEATURE_SETS = {
    "v_base": ["nli_score", "ner_jaccard", "sbert_cosine", "rouge_l"],
    "v_span": ["nli_score", "ner_jaccard", "sbert_cosine", "rouge_l",
               "span_halluc_ratio", "span_halluc_count", "span_max_prob"],
}


def find_best_threshold(y_true, y_proba):
    best_f1, best_thresh = 0, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(y_true, (y_proba >= t).astype(int))
        if f1 > best_f1:
            best_f1, best_thresh = f1, t
    return best_thresh, best_f1


def run_experiment(version, features, X_train, y_train, X_val, y_val,
                   X_test, y_test, test_df, scale_pos_weight, output_dir):
    logger.info(f"=== [{version}] features: {features} ===")

    Xt = X_train[features].values
    Xv = X_val[features].values
    Xte = X_test[features].values

    def objective(trial):
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "n_estimators": trial.suggest_int("n_estimators", 100, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "scale_pos_weight": scale_pos_weight,
            "random_state": RANDOM_SEED,
            "verbosity": 0,
        }
        model = xgb.XGBClassifier(**params)
        model.fit(Xt, y_train, eval_set=[(Xv, y_val)], verbose=False)
        pred = model.predict_proba(Xv)[:, 1]
        return roc_auc_score(y_val, pred)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=N_TRIALS)

    logger.info(f"Best trial AUROC: {study.best_value:.4f}")
    logger.info(f"Best params: {study.best_params}")

    # Best model 재학습
    best_params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "scale_pos_weight": scale_pos_weight,
        "random_state": RANDOM_SEED,
        "verbosity": 0,
        **study.best_params,
    }
    best_model = xgb.XGBClassifier(**best_params)
    best_model.fit(Xt, y_train, eval_set=[(Xv, y_val)], verbose=False)

    # Threshold 탐색
    val_proba = best_model.predict_proba(Xv)[:, 1]
    best_thresh, best_val_f1 = find_best_threshold(y_val, val_proba)

    # Test 평가
    test_proba = best_model.predict_proba(Xte)[:, 1]
    test_pred = (test_proba >= best_thresh).astype(int)

    test_acc = accuracy_score(y_test, test_pred)
    test_f1 = f1_score(y_test, test_pred)
    test_auroc = roc_auc_score(y_test, test_proba)

    logger.info(f"Test: acc={test_acc:.4f}, f1={test_f1:.4f}, auroc={test_auroc:.4f}, thresh={best_thresh:.2f}")

    report = classification_report(y_test, test_pred, digits=4)
    logger.info(f"\n{report}")

    # 도메인별
    domain_results = {}
    for domain in test_df["domain"].unique():
        mask = test_df["domain"].values == domain
        d_true = y_test[mask]
        d_pred = test_pred[mask]
        d_proba = test_proba[mask]
        domain_results[domain] = {
            "accuracy": float(accuracy_score(d_true, d_pred)),
            "f1": float(f1_score(d_true, d_pred, zero_division=0)),
            "auroc": float(roc_auc_score(d_true, d_proba)) if len(set(d_true)) > 1 else 0,
            "support": int(mask.sum()),
        }
        logger.info(f"  {domain}: acc={domain_results[domain]['accuracy']:.4f}, "
                     f"f1={domain_results[domain]['f1']:.4f}, "
                     f"auroc={domain_results[domain]['auroc']:.4f}")

    # 저장
    ver_dir = output_dir / version
    ver_dir.mkdir(parents=True, exist_ok=True)

    with open(ver_dir / "model.pkl", "wb") as f:
        pickle.dump(best_model, f)

    results = {
        "overall": {"accuracy": test_acc, "f1": test_f1, "auroc": test_auroc, "threshold": best_thresh},
        "per_domain": domain_results,
        "features": features,
        "best_params": study.best_params,
        "classification_report": report,
    }
    with open(ver_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_csv", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/xgboost_results")
    args = parser.parse_args()

    setup_logging()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 데이터 로드 + split
    df = pd.read_csv(args.feature_csv)
    logger.info(f"Loaded {len(df)} rows")

    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=RANDOM_SEED, stratify=df["label"])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=RANDOM_SEED, stratify=temp_df["label"])
    logger.info(f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    logger.info(f"scale_pos_weight: {scale_pos_weight:.4f}")

    # 각 feature set 실험
    all_results = {}
    for version, features in FEATURE_SETS.items():
        available = [f for f in features if f in train_df.columns]
        if len(available) < len(features):
            logger.warning(f"[{version}] Missing features: {set(features) - set(available)}")
            continue
        result = run_experiment(
            version, features,
            train_df, y_train, val_df, y_val,
            test_df, y_test, test_df,
            scale_pos_weight, output_dir,
        )
        all_results[version] = result

    # 비교 요약
    logger.info("\n=== Feature Set 비교 ===")
    for ver, res in all_results.items():
        o = res["overall"]
        logger.info(f"  {ver}: AUROC={o['auroc']:.4f}, F1={o['f1']:.4f}, Acc={o['accuracy']:.4f}")

    with open(output_dir / "comparison.json", "w") as f:
        json.dump({v: r["overall"] for v, r in all_results.items()}, f, indent=2)


if __name__ == "__main__":
    main()
