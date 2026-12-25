# Monitoreo de Drift de Modelos en Producción y Gobierno MLOps (SR 11-7)

[![CI](https://github.com/codeuserbelike/monitor-drift-modelos-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/codeuserbelike/monitor-drift-modelos-mlops/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.10.0-F7931E?logo=scikitlearn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.18.1-8CAAE6?logo=scipy&logoColor=white)
![MRM Governance](https://img.shields.io/badge/MRM-SR%2011--7-0F766E)
![Bandit SAST](https://img.shields.io/badge/Security-Bandit%20SAST-10B981)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Framework integral de **monitoreo continuo MLOps, detección estadística de deriva (*Data Drift* + *Concept Drift*) y reentrenamiento automatizado *Champion vs. Challenger*** para un clasificador de riesgo de crédito de consumo en **Banco Andino Digital** (entidad financiera ficticia, montos en COP, **12,000 registros 100 % sintéticos deterministas** con `seed=42`), alineado con los principios regulatorios de **Model Risk Management (SR 11-7)**.

---

## Problema de Negocio

Un modelo de *scoring* crediticio no falla con una excepción de software en producción: **se degrada en silencio**. Cuando cambian las condiciones macroeconómicas (subidas de tasas de referencia E.A. e inflación) o la mezcla comercial de originación (expansión agresiva en agregadores digitales externos), ocurren dos fenómenos simultáneos:

1. **Covariate Shift (*Data Drift*, cambio en $P(X)$):** el perfil socioeconómico y financiero de los solicitantes entrantes diverge respecto a la población con la que se entrenó el modelo (`M0_baseline`).
2. **Concept Drift (cambio estructural en $P(Y \mid X)$):** las reglas implícitas del incumplimiento cambian. Por ejemplo, bajo estrés de tasas, el endeudamiento variable golpea no linealmente a trabajadores independientes y aparece selección adversa por sobredeclaración de ingresos en canales terceros, erosionando tanto la **discriminación (`ROC-AUC`, `KS Bancario`)** como la **calibración probabilística (`Brier Score`)**.

Este repositorio implementa la infraestructura estadística y operativa exigida por **SR 11-7** para detectar tempranamente la deriva mediante semáforos auditables (`OK`, `WATCH`, `CRITICAL / RETRAIN_REQUIRED`), bloquear despliegues o disparar alertas en CI/CD (`--fail-on-critical`, código de salida `2`) y validar cuantitativamente la recuperación de un modelo **Challenger** antes de su promoción a producción.

---

## Arquitectura del Pipeline MLOps

```mermaid
flowchart LR
    A["src/data_generator.py<br/>6 Cohortes (M0 + M1..M5)<br/>12,000 solicitudes COP (seed=42)"] --> B["Split M0_baseline<br/>M0_train (2,600)<br/>M0_ref (1,400)"]
    B --> C["src/model_monitor.py<br/>Champion Calibrado<br/>HistGradientBoosting + Platt"]
    C --> D["src/drift_metrics.py<br/>PSI Cuantílico + KS 2-Muestras<br/>Divergencia JS + Chi-Cuadrado"]
    D --> E{"Semáforo SR 11-7<br/>OK < 0.10 | WATCH < 0.25<br/>CRITICAL >= 0.25"}
    E -->|"M4-M5 CRITICAL"| F["Reentrenamiento Challenger<br/>Ventana M4 + M5_retrain (2,400)<br/>Evaluación Holdout M5_eval (800)"]
    E & F --> G["Artefactos Auditables<br/>resumen_drift.json<br/>reporte_drift_mlops.html<br/>3 gráficos PNG en docs/img/"]
```

---

## Resultados Reales Verificados (`reports/resumen_drift.json`)

### 1. Monitoreo Mensual de Estabilidad y Desempeño (`M0_ref` → `M5`)

El modelo **Champion** se entrena exclusivamente sobre `M0_train` (`2,600` registros) y fija su distribución de referencia fuera de muestra en `M0_ref` (`1,400` registros). Luego se audita mensualmente sobre 5 cohortes productivas (`1,600` solicitudes cada una):

| Cohorte | Periodo | Muestra ($N$) | Max Feature PSI | Score PSI | Governing PSI | ROC-AUC | PR-AUC | Brier Score | KS Bancario | Tasa Aprob. (`PD < 0.20`) | Estado | Acción de Gobierno SR 11-7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`M0_ref`** *(Base)* | 2025-07 | 1,400 | 0.0000 | 0.0000 | 0.0000 | **0.8596** | 0.6014 | 0.0993 | 0.5681 | 74.29% | `OK` | `LINEA_BASE_VALIDADA` |
| **`M1`** | 2025-08 | 1,600 | 0.0236 | 0.0147 | **0.0236** | **0.8475** | 0.5459 | **0.0906** | 0.5385 | 74.12% | `OK` | `OPERACION_ESTABLE` |
| **`M2`** | 2025-09 | 1,600 | 0.0206 | 0.0350 | **0.0350** | **0.8444** | 0.6122 | 0.1071 | 0.5452 | 69.25% | `OK` | `OPERACION_ESTABLE` |
| **`M3`** | 2025-10 | 1,600 | 0.1329 | 0.1992 | **0.1992** | 0.8119 | 0.6319 | 0.1616 | 0.4985 | 56.88% | `WATCH` | `VIGILANCIA_REFORZADA` |
| **`M4`** | 2025-11 | 1,600 | 0.6527 | 1.6440 | **1.6440** | 0.5913 | 0.5411 | 0.2780 | 0.1447 | 23.38% | `CRITICAL` | `CRITICAL / RETRAIN_REQUIRED` |
| **`M5`** | 2025-12 | 1,600 | 0.8588 | 2.6376 | **2.6376** | 0.5999 | 0.6077 | 0.2776 | 0.1483 | 12.50% | `CRITICAL` | `CRITICAL / RETRAIN_REQUIRED` |

### 2. Diagnóstico Estadístico por Variable en Cohorte Crítica (`M5` vs. `M0_ref`)

| Variable | Tipo | Media `M0_ref` | Media `M5` | PSI | Estadístico (`KS` / $\chi^2$) | Valor-$p$ | Divergencia JS ($[0, 1]$) | Semáforo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tasa_referencia_ea` | Numérica | 14.65% E.A. | 16.16% E.A. | **0.8588** | KS = 0.3938 | $< 10^{-100}$ | 0.1567 | `CRITICAL` |
| `utilizacion_cupo` | Numérica | 37.98% | 53.55% | **0.8231** | KS = 0.3667 | $< 10^{-89}$ | 0.1460 | `CRITICAL` |
| `ratio_endeudamiento` | Numérica | 31.05% | 41.02% | **0.6801** | KS = 0.3516 | $< 10^{-81}$ | 0.1223 | `CRITICAL` |
| `canal_origen` | Categórica | — | — | **0.6666** | $\chi^2$ = 430.29 | $< 10^{-92}$ | N/A | `CRITICAL` |
| `consultas_bureau_90d` | Numérica | 1.38 | 2.41 | **0.5543** | KS = 0.3085 | $< 10^{-62}$ | 0.1010 | `CRITICAL` |
| `antiguedad_meses` | Numérica | 51.41 meses | 33.42 meses | **0.4911** | KS = 0.2799 | $< 10^{-51}$ | 0.0870 | `CRITICAL` |
| `ingreso_mensual_cop` | Numérica | \$4.52 M COP | \$3.45 M COP | **0.3114** | KS = 0.2495 | $< 10^{-40}$ | 0.0566 | `CRITICAL` |
| `segmento_cliente` | Categórica | — | — | **0.1808** | $\chi^2$ = 132.75 | $< 10^{-27}$ | N/A | `WATCH` |

### 3. Recuperación Cuantitativa: *Champion vs. Challenger* en Holdout (`M5_eval`)

Al dispararse el estado `CRITICAL` en `M4`, el motor divide `M5` de forma estratificada (`50% / 50%`) sin fuga de datos: reentrena el modelo **Challenger** sobre la ventana reciente `M4 + M5_retrain` (`2,400` solicitudes) y compara ambos modelos sobre el conjunto retenido `M5_eval` (`800` solicitudes nunca vistas):

| Modelo Evaluado en `M5_eval` ($N = 800$) | ROC-AUC | PR-AUC | Brier Score *(menor es mejor)* | KS Bancario | Decisión de Comité MRM |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Champion Degradado** *(entrenado en `M0_train`)* | 0.5975 | 0.6073 | 0.2783 | 0.1545 | Retirar de originación activa |
| **Challenger Reentrenado** *(ventana `M4 + M5_retrain`)* | **0.8892** | **0.8985** | **0.1353** | **0.6147** | **`PROMOVER_CHALLENGER_A_PRODUCCION`** |
| **Mejora Neta ($\Delta$ Challenger vs. Champion)** | **+0.2917** | **+0.2912** | **-0.1430** | **+0.4603** | Recuperación validada estadísticamente |

---

## Visualizaciones Ejecutivas

### 1. Evolución Mensual de PSI por Variable y Score Predicho (`M1..M5`)
![Evolución Mensual de PSI](./docs/img/01_evolucion_psi_por_variable.png)

### 2. Desplazamiento de Distribuciones: Línea Base (`M0_ref`) vs. Drift Severo (`M5`)
![Distribución Baseline vs Drift](./docs/img/02_distribucion_baseline_vs_drift.png)

### 3. Degradación de Desempeño por Concept Drift y Recuperación Challenger (`ROC-AUC` y `Brier Score`)
![Degradación y Reentrenamiento Champion vs Challenger](./docs/img/03_degradacion_y_reentrenamiento_auc.png)

---

## Cómo Ejecutar Localmente

```bash
# 1. Crear y activar entorno virtual
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 2. Instalar dependencias exactas
pip install -r requirements.txt

# 3. Ejecutar el pipeline MLOps completo (genera JSON, HTML ejecutivo y 3 PNGs)
python main.py

# 4. Modo estricto para compuertas CI/CD (retorna exit code 2 ante drift CRITICAL)
python main.py --fail-on-critical

# 5. Ejecutar la suite de pruebas unitarias e integración (10 tests)
python -m pytest -v
```

---

## Estructura del Repositorio

```text
monitor-drift-modelos-mlops/
├── .github/
│   ├── dependabot.yml                        # Actualización semanal de dependencias y Actions
│   └── workflows/ci.yml                      # CI con permisos mínimos, Bandit SAST, pipeline y pytest
├── docs/img/
│   ├── 01_evolucion_psi_por_variable.png     # Serie mensual de PSI con bandas SR 11-7
│   ├── 02_distribucion_baseline_vs_drift.png # Comparación M0_ref vs M5 con PSI, KS y JS
│   └── 03_degradacion_y_reentrenamiento_auc.png # Trayectoria ROC-AUC/Brier y mejora Challenger
├── reports/
│   └── resumen_drift.json                    # Métricas auditables trazables (HTML excluido en git)
├── src/
│   ├── __init__.py
│   ├── data_generator.py                     # Simulador determinista de 6 cohortes bancarias en COP
│   ├── drift_metrics.py                      # PSI cuantílico/categórico, KS, Divergencia JS y Chi2
│   ├── model_monitor.py                      # Clasificador calibrado, tracking mensual y Challenger
│   ├── charts.py                             # Motor de visualización ejecutiva de alta resolución
│   └── html_report.py                        # Reporte HTML oscuro autocontenido con html.escape
├── tests/
│   └── test_drift_mlops.py                   # 10 pruebas automatizadas (estadística, MLOps y seguridad)
├── GUIA_APRENDIZAJE.md                       # Guía teórica MRM SR 11-7 y 6 preguntas de entrevista
├── LICENSE                                   # Licencia MIT (Copyright (c) 2026 Orlando Mo Chen)
├── main.py                                   # CLI productivo (--output-dir, --fail-on-critical)
├── README.md
└── requirements.txt
```
