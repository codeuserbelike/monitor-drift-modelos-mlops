"""Generador determinista de cohortes mensuales sinteticas para Banco Andino Digital.

Simula 12,000 solicitudes de credito de consumo en pesos colombianos (COP)
a lo largo de 6 cohortes mensuales:
- M0_baseline (4,000 registros: entrenamiento y validacion de referencia)
- M1, M2 (1,600 c/u): operacion estable (PSI < 0.10, estado OK)
- M3 (1,600): deriva macroeconomica y estacional moderada (0.10 <= PSI < 0.25, estado WATCH)
- M4, M5 (1,600 c/u): covariate shift severo + concept drift estructural
  (PSI >= 0.25, KS p < 0.001, estado CRITICAL / RETRAIN_REQUIRED)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

ENTITY_NAME = "Banco Andino Digital"

NUMERIC_FEATURES: list[str] = [
    "ingreso_mensual_cop",
    "utilizacion_cupo",
    "ratio_endeudamiento",
    "antiguedad_meses",
    "tasa_referencia_ea",
    "consultas_bureau_90d",
]

CATEGORICAL_FEATURES: list[str] = [
    "canal_origen",
    "segmento_cliente",
]

ALL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "incumplimiento_90d"

CANALES_ORIGEN: list[str] = [
    "App_Movil",
    "Sucursal_Digital",
    "Corresponsal_Aliado",
    "Agregador_Externo",
]

SEGMENTOS_CLIENTE: list[str] = [
    "Asalariado_Prime",
    "Independiente",
    "Microempresa",
    "Joven_Bancarizado",
]


@dataclass(frozen=True)
class CohortSpec:
    """Parametros estadisticos de cada cohorte mensual sintetica."""

    name: str
    period: str
    n_samples: int
    regime: str
    log_income_mean: float
    log_income_std: float
    util_mean: float
    util_std: float
    dti_mean: float
    dti_std: float
    tenure_shape: float
    tenure_scale: float
    rate_mean: float
    rate_std: float
    inquiries_lam: float
    channel_probs: tuple[float, float, float, float]
    segment_probs: tuple[float, float, float, float]


COHORT_SPECS: tuple[CohortSpec, ...] = (
    CohortSpec(
        name="M0_baseline",
        period="2025-07",
        n_samples=4000,
        regime="baseline",
        log_income_mean=15.18,
        log_income_std=0.52,
        util_mean=0.38,
        util_std=0.16,
        dti_mean=0.31,
        dti_std=0.11,
        tenure_shape=2.8,
        tenure_scale=18.0,
        rate_mean=14.6,
        rate_std=1.55,
        inquiries_lam=1.35,
        channel_probs=(0.46, 0.29, 0.16, 0.09),
        segment_probs=(0.44, 0.25, 0.17, 0.14),
    ),
    CohortSpec(
        name="M1",
        period="2025-08",
        n_samples=1600,
        regime="stable",
        log_income_mean=15.18,
        log_income_std=0.52,
        util_mean=0.382,
        util_std=0.16,
        dti_mean=0.312,
        dti_std=0.11,
        tenure_shape=2.8,
        tenure_scale=18.0,
        rate_mean=14.65,
        rate_std=1.55,
        inquiries_lam=1.37,
        channel_probs=(0.455, 0.29, 0.163, 0.092),
        segment_probs=(0.435, 0.255, 0.17, 0.14),
    ),
    CohortSpec(
        name="M2",
        period="2025-09",
        n_samples=1600,
        regime="stable",
        log_income_mean=15.17,
        log_income_std=0.52,
        util_mean=0.387,
        util_std=0.16,
        dti_mean=0.315,
        dti_std=0.11,
        tenure_shape=2.78,
        tenure_scale=17.9,
        rate_mean=14.78,
        rate_std=1.55,
        inquiries_lam=1.41,
        channel_probs=(0.445, 0.285, 0.168, 0.102),
        segment_probs=(0.43, 0.26, 0.17, 0.14),
    ),
    CohortSpec(
        name="M3",
        period="2025-10",
        n_samples=1600,
        regime="watch",
        log_income_mean=15.14,
        log_income_std=0.52,
        util_mean=0.436,
        util_std=0.162,
        dti_mean=0.330,
        dti_std=0.112,
        tenure_shape=2.72,
        tenure_scale=17.8,
        rate_mean=15.22,
        rate_std=1.56,
        inquiries_lam=1.50,
        channel_probs=(0.40, 0.27, 0.17, 0.16),
        segment_probs=(0.40, 0.28, 0.17, 0.15),
    ),
    CohortSpec(
        name="M4",
        period="2025-11",
        n_samples=1600,
        regime="critical",
        log_income_mean=14.96,
        log_income_std=0.55,
        util_mean=0.505,
        util_std=0.168,
        dti_mean=0.392,
        dti_std=0.120,
        tenure_shape=2.35,
        tenure_scale=16.0,
        rate_mean=15.95,
        rate_std=1.62,
        inquiries_lam=2.15,
        channel_probs=(0.28, 0.20, 0.18, 0.34),
        segment_probs=(0.28, 0.35, 0.17, 0.20),
    ),
    CohortSpec(
        name="M5",
        period="2025-12",
        n_samples=1600,
        regime="critical",
        log_income_mean=14.90,
        log_income_std=0.56,
        util_mean=0.532,
        util_std=0.170,
        dti_mean=0.412,
        dti_std=0.124,
        tenure_shape=2.22,
        tenure_scale=15.4,
        rate_mean=16.22,
        rate_std=1.64,
        inquiries_lam=2.38,
        channel_probs=(0.25, 0.18, 0.18, 0.39),
        segment_probs=(0.25, 0.37, 0.17, 0.21),
    ),
)


def _compute_default_probabilities(
    df: pd.DataFrame,
    regime: str,
) -> np.ndarray:
    """Calcula la probabilidad latente de incumplimiento a 90 dias segun el regimen.

    En M4 y M5 incorpora concept drift estructural: cambio en la relacion P(Y=1|X)
    por choque de tasas, fragilidad de flujo de caja en independientes y seleccion
    adversa con sobredeclaracion de ingresos en originacion por agregadores externos.
    """
    log_inc_norm = (np.log(df["ingreso_mensual_cop"].to_numpy()) - 15.18) / 0.52
    util_norm = (df["utilizacion_cupo"].to_numpy() - 0.38) / 0.16
    dti_norm = (df["ratio_endeudamiento"].to_numpy() - 0.31) / 0.11
    tenure_norm = (df["antiguedad_meses"].to_numpy() - 50.0) / 30.0
    rate_norm = (df["tasa_referencia_ea"].to_numpy() - 14.6) / 1.55
    inq_norm = (df["consultas_bureau_90d"].to_numpy() - 1.35) / 1.20

    canal = df["canal_origen"].to_numpy()
    seg = df["segmento_cliente"].to_numpy()

    is_agregador = (canal == "Agregador_Externo").astype(float)
    is_corresponsal = (canal == "Corresponsal_Aliado").astype(float)
    is_independiente = (seg == "Independiente").astype(float)
    is_joven = (seg == "Joven_Bancarizado").astype(float)
    is_micro = (seg == "Microempresa").astype(float)

    if regime in ("baseline", "stable"):
        logit = (
            -2.68
            + 1.05 * util_norm
            + 0.94 * dti_norm
            - 0.82 * log_inc_norm
            - 0.62 * tenure_norm
            + 0.22 * rate_norm
            + 0.52 * inq_norm
            + 0.22 * is_agregador
            + 0.10 * is_corresponsal
            + 0.20 * is_independiente
            + 0.25 * is_joven
            + 0.15 * is_micro
            + 0.30 * np.maximum(util_norm, 0.0) * np.maximum(dti_norm, 0.0)
        )
    elif regime == "watch":
        logit = (
            -2.52
            + 0.92 * util_norm
            + 0.88 * dti_norm
            - 0.62 * log_inc_norm
            - 0.50 * tenure_norm
            + 0.44 * rate_norm
            + 0.56 * inq_norm
            + 0.48 * is_agregador
            + 0.15 * is_corresponsal
            + 0.34 * is_independiente
            + 0.30 * is_joven
            + 0.22 * is_micro
            + 0.32 * np.maximum(rate_norm, 0.0) * np.maximum(dti_norm, 0.0)
        )
    elif regime == "critical":
        # Concept drift estructural:
        # 1) Sobredeclaracion de ingresos en Agregador_Externo invierte el signo del ingreso declarado.
        # 2) El choque de tasa EA golpea severamente a independientes/microempresas endeudadas,
        #    mientras asalariados con baja consulta en App_Movil resisten aun con mayor utilizacion.
        # 3) La antiguedad historica pierde poder protector en independientes bajo choque inflacionario.
        overstated_income_effect = is_agregador * (1.55 * (log_inc_norm + 0.45))
        rate_debt_shock = 0.78 * (rate_norm - 0.35) * (dti_norm - 0.20 + 0.85 * is_independiente)
        bureau_burst_risk = 0.72 * (inq_norm - 0.40) * (is_agregador + 0.5 * is_joven)
        tenure_inversion = 0.95 * tenure_norm * (is_independiente + is_micro)

        logit = (
            -2.55
            - 0.25 * util_norm * (1.0 - is_agregador)
            + 0.35 * dti_norm
            - 0.55 * log_inc_norm * (1.0 - is_agregador)
            - 0.42 * tenure_norm * (1.0 - is_independiente - is_micro)
            + 0.76 * rate_norm
            + 0.52 * inq_norm
            + 0.88 * is_agregador
            + 0.18 * is_corresponsal
            + 0.72 * is_independiente
            + 0.36 * is_joven
            + 0.58 * is_micro
            + overstated_income_effect
            + rate_debt_shock
            + bureau_burst_risk
            + tenure_inversion
        )
    else:
        raise ValueError(f"Regimen desconocido para generacion de riesgo: {regime}")

    return 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))


def _generate_single_cohort(spec: CohortSpec, rng: np.random.Generator, start_idx: int) -> pd.DataFrame:
    """Genera un DataFrame para una cohorte mensual individual."""
    if spec.n_samples <= 0:
        raise ValueError("El tamano de muestra de la cohorte debe ser positivo.")

    n = spec.n_samples
    ingreso_cop = np.round(
        np.clip(
            np.exp(rng.normal(spec.log_income_mean, spec.log_income_std, size=n)),
            1_300_000.0,
            38_000_000.0,
        ),
        0,
    )
    utilizacion = np.round(
        np.clip(rng.normal(spec.util_mean, spec.util_std, size=n), 0.01, 0.99),
        4,
    )
    endeudamiento = np.round(
        np.clip(rng.normal(spec.dti_mean, spec.dti_std, size=n), 0.04, 0.90),
        4,
    )
    antiguedad = np.round(
        np.clip(rng.gamma(spec.tenure_shape, spec.tenure_scale, size=n), 3.0, 240.0),
        1,
    )
    tasa_ea = np.round(
        np.clip(rng.normal(spec.rate_mean, spec.rate_std, size=n), 9.5, 34.0),
        2,
    )
    consultas = np.clip(rng.poisson(spec.inquiries_lam, size=n), 0, 14).astype(int)

    canal = rng.choice(CANALES_ORIGEN, size=n, p=spec.channel_probs)
    segmento = rng.choice(SEGMENTOS_CLIENTE, size=n, p=spec.segment_probs)

    period_compact = spec.period.replace("-", "")
    solicitud_ids = [
        f"BAD-{period_compact}-{idx:05d}" for idx in range(start_idx, start_idx + n)
    ]

    df = pd.DataFrame(
        {
            "id_solicitud": solicitud_ids,
            "cohorte": spec.name,
            "periodo_mes": spec.period,
            "ingreso_mensual_cop": ingreso_cop,
            "utilizacion_cupo": utilizacion,
            "ratio_endeudamiento": endeudamiento,
            "antiguedad_meses": antiguedad,
            "tasa_referencia_ea": tasa_ea,
            "consultas_bureau_90d": consultas,
            "canal_origen": canal,
            "segmento_cliente": segmento,
        }
    )

    prob_default = _compute_default_probabilities(df, spec.regime)
    df[TARGET_COLUMN] = rng.binomial(1, prob_default, size=n).astype(int)
    return df


def generate_credit_cohorts(seed: int = 42) -> dict[str, pd.DataFrame]:
    """Genera las 6 cohortes mensuales (M0_baseline + M1..M5) de forma determinista.

    Retorna un diccionario ordenado por nombre de cohorte con ~12,000 registros totales.
    """
    rng = np.random.default_rng(seed)
    cohorts: dict[str, pd.DataFrame] = {}
    running_idx = 1
    for spec in COHORT_SPECS:
        cohort_df = _generate_single_cohort(spec, rng, start_idx=running_idx)
        cohorts[spec.name] = cohort_df
        running_idx += spec.n_samples
    return cohorts


def split_baseline_cohort(
    baseline_df: pd.DataFrame,
    train_fraction: float = 0.65,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide M0_baseline en M0_train (entrenamiento) y M0_ref (validacion de referencia)."""
    if not (0.2 < train_fraction < 0.9):
        raise ValueError("train_fraction debe estar entre 0.2 y 0.9.")
    if len(baseline_df) < 100:
        raise ValueError("M0_baseline requiere al menos 100 observaciones.")

    rng = np.random.default_rng(seed)
    indices = np.arange(len(baseline_df))
    rng.shuffle(indices)
    cut = int(round(len(baseline_df) * train_fraction))
    train_df = baseline_df.iloc[indices[:cut]].reset_index(drop=True)
    ref_df = baseline_df.iloc[indices[cut:]].reset_index(drop=True)
    return train_df, ref_df
