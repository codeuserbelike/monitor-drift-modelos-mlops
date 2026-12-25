"""Monitoreo mensual de desempeno y simulacion Champion vs. Challenger (SR 11-7).

Entrena el modelo Champion sobre M0_train, establece la linea base fuera de muestra en M0_ref,
rastrea ROC-AUC, PR-AUC, Brier Score, KS bancario, PSI del score y tasa de aprobacion en M1..M5,
y ejecuta el reentrenamiento automatizado del Challenger sobre la ventana M4 + M5_retrain
evaluando la recuperacion cuantitativa en M5_eval (estrictamente retenido).
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data_generator import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    ENTITY_NAME,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    generate_credit_cohorts,
    split_baseline_cohort,
)
from src.drift_metrics import (
    calculate_js_divergence,
    calculate_ks,
    calculate_psi,
    classify_drift_status,
    evaluate_cohort_drift,
    governance_action_for_status,
)

APPROVAL_PD_CUTOFF = 0.20


def build_credit_classifier(random_state: int = 42) -> CalibratedClassifierCV:
    """Construye el clasificador calibrado de riesgo de credito sobre variables mixtas."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    gbdt = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.055,
        max_iter=170,
        max_depth=4,
        min_samples_leaf=30,
        l2_regularization=1.2,
        random_state=random_state,
    )

    base_pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", gbdt),
        ]
    )

    return CalibratedClassifierCV(
        estimator=base_pipeline,
        method="sigmoid",
        cv=3,
    )


def compute_banking_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Calcula el estadistico KS bancario (separacion maxima entre CDF de malos y buenos)."""
    positives = y_prob[y_true == 1]
    negatives = y_prob[y_true == 0]
    if positives.size == 0 or negatives.size == 0:
        raise ValueError("Se requieren ambas clases (0 y 1) para calcular el KS bancario.")
    res = stats.ks_2samp(positives, negatives, alternative="two-sided", method="auto")
    return float(res.statistic)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cutoff: float = APPROVAL_PD_CUTOFF,
) -> dict[str, float]:
    """Calcula metricas de discriminacion, calibracion y negocio sobre probabilidades predichas."""
    if y_true.shape[0] != y_prob.shape[0]:
        raise ValueError("Las longitudes de y_true y y_prob deben coincidir.")

    roc_val = float(roc_auc_score(y_true, y_prob))
    pr_val = float(average_precision_score(y_true, y_prob))
    brier_val = float(brier_score_loss(y_true, y_prob))
    ks_val = compute_banking_ks(y_true, y_prob)
    obs_pd = float(np.mean(y_true))
    pred_pd = float(np.mean(y_prob))
    approval_rate = float(np.mean(y_prob < cutoff))
    high_risk_rate = float(np.mean(y_prob >= cutoff))

    return {
        "roc_auc": round(roc_val, 6),
        "pr_auc": round(pr_val, 6),
        "brier_score": round(brier_val, 6),
        "banking_ks": round(ks_val, 6),
        "observed_default_rate": round(obs_pd, 6),
        "predicted_mean_pd": round(pred_pd, 6),
        "predicted_approval_rate": round(approval_rate, 6),
        "predicted_high_risk_rate": round(high_risk_rate, 6),
    }


def run_monitoring_pipeline(seed: int = 42) -> dict[str, Any]:
    """Ejecuta el flujo completo de monitoreo MLOps M0..M5 y reentrenamiento Challenger."""
    cohorts = generate_credit_cohorts(seed=seed)
    m0_train, m0_ref = split_baseline_cohort(
        cohorts["M0_baseline"],
        train_fraction=0.65,
        seed=seed,
    )

    champion = build_credit_classifier(random_state=seed)
    champion.fit(m0_train[ALL_FEATURES], m0_train[TARGET_COLUMN].to_numpy())

    ref_scores = champion.predict_proba(m0_ref[ALL_FEATURES])[:, 1]
    ref_perf = evaluate_predictions(m0_ref[TARGET_COLUMN].to_numpy(), ref_scores)

    baseline_summary = {
        "cohort": "M0_ref",
        "period": str(m0_ref["periodo_mes"].iloc[0]),
        "n_train": int(len(m0_train)),
        "n_ref": int(len(m0_ref)),
        "performance": ref_perf,
        "score_psi": 0.0,
        "overall_status": "OK",
        "governance_action": "LINEA_BASE_VALIDADA",
    }

    monthly_reports: dict[str, dict[str, Any]] = {}
    production_names = ["M1", "M2", "M3", "M4", "M5"]

    for name in production_names:
        cur_df = cohorts[name]
        cur_y = cur_df[TARGET_COLUMN].to_numpy()
        cur_scores = champion.predict_proba(cur_df[ALL_FEATURES])[:, 1]

        perf = evaluate_predictions(cur_y, cur_scores)
        drift = evaluate_cohort_drift(
            reference_df=m0_ref,
            current_df=cur_df,
            numeric_cols=NUMERIC_FEATURES,
            categorical_cols=CATEGORICAL_FEATURES,
        )

        score_psi = calculate_psi(ref_scores, cur_scores, bins=10)
        score_ks = calculate_ks(ref_scores, cur_scores, alpha=0.001)
        score_js = calculate_js_divergence(ref_scores, cur_scores, bins=20)
        score_status = classify_drift_status(score_psi)

        governing_psi = max(float(drift["max_feature_psi"]), score_psi)
        overall_status = classify_drift_status(governing_psi)
        gov_action = governance_action_for_status(overall_status)

        monthly_reports[name] = {
            "cohort": name,
            "period": str(cur_df["periodo_mes"].iloc[0]),
            "n_samples": int(len(cur_df)),
            "performance": perf,
            "score_drift": {
                "psi": round(score_psi, 6),
                "ks_statistic": round(float(score_ks["statistic"]), 6),
                "ks_p_value": float(score_ks["p_value"]),
                "ks_drift_detected": bool(score_ks["drift_detected"]),
                "js_divergence": round(score_js, 6),
                "status": score_status,
            },
            "feature_drift": drift,
            "governing_psi": round(governing_psi, 6),
            "overall_status": overall_status,
            "governance_action": gov_action,
            "auc_decay_vs_ref": round(perf["roc_auc"] - ref_perf["roc_auc"], 6),
            "brier_increase_vs_ref": round(perf["brier_score"] - ref_perf["brier_score"], 6),
        }

    # Reentrenamiento automatizado Champion vs. Challenger en ventana M4 + M5_retrain
    m4_df = cohorts["M4"]
    m5_df = cohorts["M5"]
    m5_retrain, m5_eval = train_test_split(
        m5_df,
        test_size=0.50,
        random_state=seed,
        stratify=m5_df[TARGET_COLUMN],
    )
    retrain_window = pd.concat([m4_df, m5_retrain], ignore_index=True)

    challenger = build_credit_classifier(random_state=seed)
    challenger.fit(retrain_window[ALL_FEATURES], retrain_window[TARGET_COLUMN].to_numpy())

    y_eval = m5_eval[TARGET_COLUMN].to_numpy()
    champ_eval_scores = champion.predict_proba(m5_eval[ALL_FEATURES])[:, 1]
    chall_eval_scores = challenger.predict_proba(m5_eval[ALL_FEATURES])[:, 1]

    champ_eval_perf = evaluate_predictions(y_eval, champ_eval_scores)
    chall_eval_perf = evaluate_predictions(y_eval, chall_eval_scores)

    delta_auc = round(chall_eval_perf["roc_auc"] - champ_eval_perf["roc_auc"], 6)
    delta_pr_auc = round(chall_eval_perf["pr_auc"] - champ_eval_perf["pr_auc"], 6)
    delta_brier = round(chall_eval_perf["brier_score"] - champ_eval_perf["brier_score"], 6)
    delta_ks = round(chall_eval_perf["banking_ks"] - champ_eval_perf["banking_ks"], 6)

    promote_challenger = bool(
        chall_eval_perf["roc_auc"] > champ_eval_perf["roc_auc"] + 0.03
        and chall_eval_perf["brier_score"] < champ_eval_perf["brier_score"]
    )

    retraining_summary = {
        "trigger_cohort": "M4",
        "retrain_window_cohorts": ["M4", "M5_retrain"],
        "n_retrain_samples": int(len(retrain_window)),
        "n_eval_samples": int(len(m5_eval)),
        "champion_on_m5_eval": champ_eval_perf,
        "challenger_on_m5_eval": chall_eval_perf,
        "delta_roc_auc": delta_auc,
        "delta_pr_auc": delta_pr_auc,
        "delta_brier_score": delta_brier,
        "delta_banking_ks": delta_ks,
        "promote_challenger": promote_challenger,
        "decision": (
            "PROMOVER_CHALLENGER_A_PRODUCCION"
            if promote_challenger
            else "MANTENER_CHAMPION_EN_OBSERVACION"
        ),
    }

    critical_cohorts = [
        k for k, rep in monthly_reports.items() if rep["overall_status"] == "CRITICAL"
    ]
    watch_cohorts = [
        k for k, rep in monthly_reports.items() if rep["overall_status"] == "WATCH"
    ]

    total_records = int(sum(len(df) for df in cohorts.values()))

    summary: dict[str, Any] = {
        "entity": ENTITY_NAME,
        "framework": "SR 11-7 Banking Model Risk Management (MRM)",
        "seed": seed,
        "total_records": total_records,
        "approval_pd_cutoff": APPROVAL_PD_CUTOFF,
        "thresholds": {
            "psi_watch": 0.10,
            "psi_critical": 0.25,
            "ks_alpha": 0.001,
        },
        "baseline": baseline_summary,
        "monthly_monitoring": monthly_reports,
        "retraining": retraining_summary,
        "alerts": {
            "watch_cohorts": watch_cohorts,
            "critical_cohorts": critical_cohorts,
            "has_critical_drift": len(critical_cohorts) > 0,
        },
    }

    artifacts = {
        "cohorts": cohorts,
        "m0_ref": m0_ref,
        "m5_eval": m5_eval,
        "ref_scores": ref_scores,
    }

    return {
        "summary": summary,
        "artifacts": artifacts,
    }
