# Guía de Aprendizaje y Preparación para Entrevistas: Monitoreo de Drift y MLOps Bancario (SR 11-7)

Esta guía sintetiza los fundamentos matemáticos, estadísticos y regulatorios implementados en **`monitor-drift-modelos-mlops`** sobre el caso sintético de **Banco Andino Digital** (`12,000` solicitudes de crédito de consumo en COP, `seed=42`).

---

## 1. Taxonomía de la Deriva en Producción: Data Drift vs. Concept Drift

En sistemas de riesgo crediticio, la distribución conjunta de variables explicativas $X$ e incumplimiento $Y$ se factoriza como $P(X, Y) = P(X) \cdot P(Y \mid X)$. Según qué componente cambie en el tiempo $t$ respecto a la línea base $t_0$ (`M0_baseline`), distinguimos:

| Tipo de Deriva | Definición Matemática | ¿Necesita etiquetas reales $Y$ para detectarse? | Ejemplo en Banco Andino Digital |
| :--- | :--- | :---: | :--- |
| **Covariate Shift (*Data Drift*)** | $P_t(X) \neq P_{t_0}(X)$, manteniendo $P(Y \mid X)$ | **No** (detección inmediata al originar) | En `M4` y `M5`, la tasa de referencia media sube de **14.65% E.A.** a **16.16% E.A.** y la utilización de cupo pasa de **37.98%** a **53.55%**. |
| **Concept Drift** | $P_t(Y \mid X) \neq P_{t_0}(Y \mid X)$ | **Sí** (se confirma al madurar la ventana de mora 90d) | En `M4` y `M5`, el canal `Agregador_Externo` sufre sobredeclaración de ingresos y el choque de tasas erosiona a independientes, desplomando el `ROC-AUC` del Champion de **0.8596** a **0.5999**. |
| **Prediction / Score Drift** | $P_t(\hat{p}) \neq P_{t_0}(\hat{p})$ | **No** (alerta temprana multivariada) | En `M3`, el PSI individual máximo es **0.1329**, pero la combinación multivariada eleva el **Score PSI a 0.1992** (`WATCH`). |

> **Lección clave de MLOps:** como en crédito de consumo el objetivo `incumplimiento_90d` tarda **90 días en observarse**, las métricas sin etiquetas (**PSI de variables, PSI del score, KS y Divergencia JS**) son la primera línea de defensa antes de que se materialicen pérdidas crediticias.

---

## 2. Population Stability Index (PSI)

El **PSI** es el estándar de la industria bancaria para cuantificar cuánto cambió la distribución de una variable o puntaje entre la muestra de validación de referencia ($P$, `M0_ref`) y una cohorte de producción ($Q$, `M1..M5`):

$$\text{PSI}(P, Q) = \sum_{i=1}^{B} (q_i - p_i) \ln\left(\frac{q_i}{p_i}\right)$$

Observa que $\text{PSI}(P, Q) = D_{\text{KL}}(P \| Q) + D_{\text{KL}}(Q \| P)$ corresponde a la **divergencia simétrica de Jeffreys** discretizada en $B$ intervalos.

### Detalles críticos de ingeniería en `src/drift_metrics.py`
1. **Cuantiles fijos en la referencia (`M0_ref`):** los bordes de los $B = 10$ deciles se calculan **exclusivamente** sobre `reference`, jamás sobre `current`, y los extremos se abren a $(-\infty, +\infty)$ para capturar valores extremos fuera del rango histórico.
2. **Suavizado de Laplace ($\epsilon = 10^{-6}$):** si en producción un decil queda vacío ($q_i = 0$), $\ln(0)$ produciría $-\infty$. Sumar $\epsilon = 10^{-6}$ y renormalizar garantiza estabilidad numérica conservando $\text{PSI} = 0.0$ cuando $P = Q$.
3. **Semáforo regulatorio bancario:**
   - $\text{PSI} < 0.10 \rightarrow$ **`OK`** (variación muestral normal, operación estable: `M1 = 0.0236`, `M2 = 0.0350`).
   - $0.10 \le \text{PSI} < 0.25 \rightarrow$ **`WATCH`** (desplazamiento moderado, vigilancia reforzada: `M3 = 0.1992`).
   - $\text{PSI} \ge 0.25 \rightarrow$ **`CRITICAL`** (cambio poblacional severo, investigar/reentrenar: `M4 = 1.6440`, `M5 = 2.6376`).

---

## 3. Prueba de Kolmogorov-Smirnov (KS de Drift vs. KS Bancario) y $\chi^2$

En entrevistas de riesgo bancario es fundamental no confundir los dos usos del estadístico de **Kolmogorov-Smirnov**:

1. **KS de Dos Muestras para Data Drift (`calculate_ks`):** mide la distancia vertical máxima entre la distribución acumulada empírica (ECDF) de una variable en referencia $F_{\text{ref}}(x)$ y en producción $F_{\text{cur}}(x)$:
   $$D_{\text{KS}} = \sup_{x} \left| F_{\text{ref}}(x) - F_{\text{cur}}(x) \right|$$
   No depende de *binning* y entrega un valor-$p$ exacto/asintótico ($\alpha = 0.001$). En `M5`, `tasa_referencia_ea` alcanza $D_{\text{KS}} = 0.3938$ ($p < 10^{-100}$).
2. **KS Bancario de Discriminación (`compute_banking_ks`):** mide la distancia máxima entre la ECDF de los puntajes predichos para clientes incumplidos ($Y=1$) y cumplidos ($Y=0$) dentro de una misma cohorte. En `M0_ref`, el Champion logra un sólido **KS Bancario = 0.5681** (56.81%); bajo concept drift en `M5` cae a **0.1483**, y el Challenger lo restaura a **0.6147** en `M5_eval`.
3. **Chi-cuadrado de Independencia (`calculate_chi2_test`):** complementa el `calculate_categorical_psi` evaluando la tabla de contingencia $2 \times K$ en variables nominales como `canal_origen` ($\chi^2 = 430.29, p < 10^{-92}$ en `M5`).

---

## 4. Divergencia de Jensen-Shannon ($D_{\text{JS}}$)

A diferencia del PSI o Kullback-Leibler, que no tienen cota superior finita, la **Divergencia de Jensen-Shannon** compara ambas distribuciones contra su mezcla promedio $M = \frac{1}{2}(P + Q)$ usando logaritmo en base 2:

$$D_{\text{JS}}(P \| Q) = \frac{1}{2} D_{\text{KL}}\left(P \,\middle\|\, M\right) + \frac{1}{2} D_{\text{KL}}\left(Q \,\middle\|\, M\right) \in [0.0, 1.0]$$

- **Simetría exacta:** al construir la malla de $B=20$ intervalos sobre el soporte conjunto $[\min(P \cup Q), \max(P \cup Q)]$, se cumple estrictamente $D_{\text{JS}}(P \| Q) = D_{\text{JS}}(Q \| P)$.
- **Acotación interpretable:** vale `0.0` si las distribuciones coinciden y `1.0` si sus soportes son completamente disjuntos. Permite comparar variables con escalas heterogéneas (ej. en `M5`, `tasa_referencia_ea` presenta $D_{\text{JS}} = 0.1567$ frente a $0.0035$ en `M1`).

---

## 5. Gobierno de Modelos bajo SR 11-7 (Federal Reserve / MRM Bancario)

La guía regulatoria **SR 11-7 (*Supervisory Guidance on Model Risk Management*)** establece tres pilares que este proyecto traduce directamente a código:

1. **Desarrollo riguroso y línea base fuera de muestra:** `M0_baseline` separa `M0_train` (`2,600`) de `M0_ref` (`1,400`), calibrando probabilidades con validación cruzada interna (`CalibratedClassifierCV`) para que `M0_ref` sea una referencia 100 % honesta.
2. **Monitoreo continuo (*Ongoing Monitoring*) y umbrales accionables:** cada cohorte evalúa drift de entradas, drift del score de salida (`Score PSI`) y métricas realizadas (`ROC-AUC`, `PR-AUC`, `Brier Score`, `KS Bancario`), integrándose en pipelines CI/CD mediante `--fail-on-critical` (código `2`).
3. **Reto estructurado (*Champion vs. Challenger*) sin fuga de datos:** un modelo nunca se sobrescribe a ciegas en producción. En `src/model_monitor.py`, `M5` se divide en `M5_retrain` (`800`) y `M5_eval` (`800`). El Challenger aprende el nuevo régimen sobre `M4 + M5_retrain` (`2,400`) y demuestra superioridad objetiva en `M5_eval` antes de recomendar `PROMOVER_CHALLENGER_A_PRODUCCION`.

---

## 6. Preguntas y Respuestas de Entrevista Técnica (con Métricas del Proyecto)

### Pregunta 1: ¿Por qué monitoreamos el PSI del score predicho (`Score PSI`) si ya calculamos el PSI de cada variable de entrada?
**Respuesta:** Porque pequeñas derivas simultáneas en varias variables pueden parecer moderadas de forma aislada, pero al combinarse a través de los pesos no lineales del modelo desplazan fuertemente la distribución final de probabilidades predichas. Lo vemos exactamente en la cohorte **`M3`**: ninguna variable individual alcanza el umbral crítico (`max_feature_psi = 0.1329` en `tasa_referencia_ea` y `0.1257` en `utilizacion_cupo`), pero la combinación multivariada eleva el **`Score PSI` a `0.1992`**, activando oportunamente el estado `WATCH` y anticipando que la tasa de aprobación cayó de `74.29%` (`M0_ref`) a `56.88%`.

### Pregunta 2: En `M4` y `M5`, ¿cómo distingues que ocurrió *Concept Drift* y no únicamente *Covariate Shift*?
**Respuesta:** Si solo hubiera *Covariate Shift* ($P(X)$ cambia pero la relación verdadera $P(Y \mid X)$ permanece intacta), un árbol de boosting bien especificado sufriría un salto en `Score PSI`, pero mantendría buena capacidad de ordenamiento (`ROC-AUC`) y calibración razonable dentro del dominio observado. En nuestro pipeline, entre `M0_ref` y `M5` el `ROC-AUC` del Champion colapsa de **`0.8596` a `0.5999`** (`-0.2597`) y el **`Brier Score` empeora de `0.0993` a `0.2776`**. Esto demuestra que cambió la función condicional $P(Y=1 \mid X)$ (sobredeclaración de ingresos en `Agregador_Externo` e interacción no lineal entre tasas altas y deuda en independientes).

### Pregunta 3: ¿Por qué incluiste el `Brier Score` además de `ROC-AUC` y `KS Bancario`?
**Respuesta:** `ROC-AUC` y `KS Bancario` solo evalúan **ordenamiento (ranking)**: si multiplicaras todas las probabilidades predichas por `0.5` o `2.0`, el `ROC-AUC` no cambiaría en absoluto, pero las decisiones de corte fijo (`PD < 0.20`), el cálculo de pérdida esperada ($\text{EL} = \text{PD} \times \text{LGD} \times \text{EAD}$) y las provisiones contables quedarían completamente descalibradas. El **`Brier Score`** ($\frac{1}{N}\sum (y_i - \hat{p}_i)^2$) mide el error cuadrático medio probabilístico. En `M5_eval`, el Challenger no solo sube el `ROC-AUC` de `0.5975` a **`0.8892`**, sino que reduce el `Brier Score` a menos de la mitad (de `0.2783` a **`0.1353`**, $\Delta = -0.1430$).

### Pregunta 4: ¿Qué ocurriría en `calculate_psi` si calculáramos los deciles sobre `current` o sin abrir los extremos a $\pm\infty$?
**Respuesta:** Cometeríamos dos errores graves:
1. Si recalculas cuantiles sobre `current`, tanto referencia como producción tendrían ~10 % de datos en cada bin por definición, dando un `PSI` falsamente cercano a `0` incluso ante un desplazamiento masivo.
2. Si dejas los bordes exteriores cerrados en `[min(ref), max(ref)]`, cuando en `M5` llegan solicitudes con `tasa_referencia_ea > max(M0_ref)`, `np.histogram` descartaría las observaciones más riesgosas del cálculo. Abrir los bordes a `[-inf, ..., +inf]` sobre cuantiles fijos de `M0_ref` garantiza que el 100 % del tráfico productivo sea contabilizado.

### Pregunta 5: ¿Cómo evitaste fuga de datos (*data leakage*) al simular el reentrenamiento del Challenger?
**Respuesta:** Aplicando separación estricta de conjuntos en dos niveles:
1. En la línea base, `M0_baseline` (`4,000`) se divide en `M0_train` (`2,600`) para entrenar/calibrar el Champion y `M0_ref` (`1,400`) exclusivamente como ancla estadística fuera de muestra.
2. Al detectar `CRITICAL` en `M4`, dividimos `M5` (`1,600`) de forma estratificada en `M5_retrain` (`800`) y `M5_eval` (`800`). El Challenger se entrena con `M4 + M5_retrain` (`2,400` filas) y **nunca observa `M5_eval`**. Ambos modelos (Champion congelado y Challenger) compiten en igualdad de condiciones sobre las mismas `800` solicitudes retenidas de `M5_eval`.

### Pregunta 6: ¿Cómo se integra este monitor en una arquitectura CI/CD y DevSecOps bancaria?
**Respuesta:** El CLI `main.py` soporta dos modos operativos:
- Ejecución de reporte continuo (`python main.py`, salida `0`), que actualiza artefactos JSON trazables (`reports/resumen_drift.json`), gráficos ejecutivos y el tablero HTML autocontenido con sanitización `html.escape` contra inyección XSS.
- Compuerta automatizada (`python main.py --fail-on-critical`), que devuelve **código de salida `2`** cuando `has_critical_drift` es verdadero (`M4`, `M5`), permitiendo disparar *webhooks* de reentrenamiento o detener promociones automáticas en GitHub Actions, acompañado de análisis estático **Bandit SAST** (`bandit -r src main.py -ll`) con cero alertas.
