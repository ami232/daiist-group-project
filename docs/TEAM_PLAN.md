# MaintAI · Plan de trabajo del equipo

Guía interna para trabajar en paralelo sin pisarnos. El plan completo está en el master plan; aquí solo lo que cada persona necesita para empezar. Las decisiones y supuestos del business case están en `REPORT.md` (aprobados por Manuela, pendientes de confirmación del resto del equipo).

Entrega: **lunes 30 nov, 23:59**. App: https://maintai-238a.onrender.com

> **Actualización del domingo 29 nov (cierre final).** WP4 terminado: Ana etiquetó a ciegas las 34 órdenes de agent-v2 (29 aprobadas, 85,3 %); acuerdo con el juez 26 de 34 (76,5 %), **kappa 0,20** (`eval/agent_v2/human_agreement.json`). Criterio 5 sigue sin cumplirse. WP2 terminado (rejilla en test: 36 de 36 celdas). Campaña RL terminada: 28 valoraciones, preferencia tentativa por `root_cause` (`eval/rl_evidence/analysis.md`). Queda solo la entrega (`docs/SUBMISSION_CHECKLIST.md`).

## 0. Estado real del proyecto (actualizado el sábado 28 nov, 15:00)

> **Actualización del sábado 28 nov, 21:30 (cierre).** Lo que sigue en 0.1–0.7 es de las 15:00; donde no coincida, manda este bloque.
>
> - **Integración.** `main` = `2061162`: PR #22 (agent-v2) fusionado y desplegado (*Live* a las 20:49). Abiertos: #21 (WP2; conflicto solo en `CONTRIBUTIONS.md`, lo resuelve Marta) y #23 (esta rama, con `main` ya fusionado y todas las filas conservadas). Las correcciones de cierre (REPORT consolidado, SETUP, etiquetas de la interfaz, evaluación de agent-v2) están en la rama `chore/final-closure`, pendientes de aprobación.
> - **Evaluación de agent-v2** (`docs/AGENT_V2_EVALUATION.md`): 39/41 correctos, 34/34 órdenes válidas y fundamentadas, 17/17 revisiones obligatorias, 7/7 fuera de alcance, juez **79,4 %** (plantilla 61,8 %), p95 en vivo **3,7 s**, 0,0013 € por petición. Criterios 3, 4, 6 y 7 ✅; **criterio 5 ❌** (79,4 % < 80 %; kappa pendiente de etiquetas nuevas para agent-v2). La corrección del estilo `cost` funciona: ninguna de las 9 notas de riesgo bajo con ese estilo cita ratios ni horas de parada.
> - **Criterio 5 con agent-v1** (cifras finales de WP4 tras la revisión de Beatriz): juez 67,6 % frente a 61,8 %, kappa **0,49** con 30 etiquetas. Sustituye a los 0,588 y 0,627 de la tabla 0.7.
> - **PostgreSQL:** persistencia comprobada tras tres redespliegues (PASS; `INTEGRATION_CHECKLIST.md`, 6.6).
> - **Campaña (reducida, desviación D1):** 6 miembros del equipo × 5 lecturas = 30 valoraciones, turnos de 22:00 a 22:30; estado inicial exportado (0 valoraciones elegibles, Beta(1, 1)). Todo en `RL_CAMPAIGN_KIT.md`, sección 0.
> - **Etiquetas humanas de agent-v2:** dos libros de Excel de 17 órdenes cada uno (`eval/agent_v2/labels/`), se importan con `eval/import_labels_v2.py`. Requisito del profesor (20+ etiquetas) ya cubierto con las 30 de agent-v1.
> - **Pendiente:** etiquetas humanas de agent-v2 (validación adicional), la rejilla de sensibilidad en test (WP2), los datos de equipo y grupo en la cabecera del REPORT, si se reutilizó algo de los assignments 1–3, y la entrega (`docs/SUBMISSION_CHECKLIST.md`).

Fase actual: **documentación, integración y validación**. Ya no se añaden funcionalidades nuevas: solo lo necesario para cumplir los requisitos del profesor y conseguir evidencia sólida. El orden de integración, las pruebas tras cada merge y la checklist de entrega están en [`docs/INTEGRATION_CHECKLIST.md`](INTEGRATION_CHECKLIST.md).

**Agent-v1 frente a agent-v2.** Todos los resultados del componente B que hay hoy (evaluación de WP4, juez, etiquetas humanas, validación controlada y las 2 peticiones de producción) son de **`agent-v1`**. `agent-v2` (la corrección de las cifras inventadas en las notas de riesgo bajo) **todavía no existe**: la rama de WP3 no tiene commits desde el 27 nov y `main` sigue con `PROMPT_VERSION = "agent-v1"`. Lo que dependa del texto del agente habrá que volver a validarlo con `agent-v2` (columna «¿Revalidar?» en 0.7).

### 0.1 Estado por paquete (`main` = commit `6a5ce52`)

| WP | Responsable | Estado | Qué hay | Qué falta |
|---|---|---|---|---|
| WP0 · Base | Manuela | ✅ En `main` | Contratos (`schemas.py`), `render.yaml`, Render + PostgreSQL | — |
| WP1 · Componente A | Ignacio (GitHub `94921234`) | ✅ En `main` y desplegado | `maintai-gb-sigmoid-v1`, umbral 0,19 elegido en validación. **Evaluado una vez en test por WP4** (2.000 filas, 68 fallos): recall 0,868, precisión 0,881, PR-AUC 0,926, Brier 0,0058 | `models/model_card.json` sigue con `test_evaluated: false` y el docstring de `component_a.py` todavía dice «STUB»: avisar a Ignacio. Texto del REPORT recortado |
| WP2 · Herramientas y economía | Marta (`martabermejo`) | ✅ En `main` | Herramientas, modelo de costes con bootstrap, `eval/economics_sensitivity.py`, 26 tests | **La rejilla de sensibilidad del criterio 1 no tiene resultados en el repo.** El script usa el test: decidir con WP4 quién lo ejecuta (una vez) |
| WP3 · Agente | Jacobo | ✅ `agent-v1` en `main` y desplegado · 🔴 `agent-v2` sin empezar | Cliente Gemini, agente de 1 o 3 llamadas, decisión sin estilo, guardrails, presupuesto diario, caché | **Corregir las cifras inventadas en riesgo bajo y subir a `agent-v2`**: es la causa principal del criterio 5 no cumplido y bloquea la campaña. Texto de Architecture |
| WP4 · Evaluación | Ana Maria | ✅ Terminado (29 nov) | 41 casos, baselines B0–B2, resultados en `eval/summary.json`, juez (68 notas), **30 etiquetas humanas de agent-v1** (kappa final 0,49) y **34 de agent-v2** (kappa 0,20) | Texto de Evaluation, Failures y Decision (siguen en plantilla). Reevaluar el componente B con `agent-v2` **sin repetir el test del componente A** |
| WP5 · Operación | Beatriz (`beatrizcrucesalv`) | ✅ En `main` (PR #16) · PR #17 y #18 abiertos | Referencia de drift (300), conjunto desplazado (15), regla calibrada en validación, `operations()`, alertas de cuota, degradado y revisión, sección Operations | Cifras en vivo de la campaña en Operations (hueco «[Add here]» en `docs/WP5_OPERATIONS.md`); evidencias de Render (ver 0.2) |
| WP6 · Bandit | Manuela | ✅ En `main` y desplegado (sin evidencia real) | Bandit, simulador, kit de campaña, validación controlada | Campaña real, en cuanto exista `agent-v2` |
| WP7 · Interfaz | Manuela | ✅ En `main` (PR #13) · PR #18 abierto | App y Monitoring; panel de WP5 integrado en el PR #18 (drift solo con tráfico real, tarjeta Operations) | Fusionar el PR #18 |
| WP8 · Informe | Manuela + todos | 🟡 | Unas **4.600 palabras** sin tablas en `main` (límite de unas 3.000) y faltan Evaluation, Failures y Decision | Ver 0.5 |

### 0.2 Render y PostgreSQL (28 nov)

- La app responde con el modelo real y `agent-v1`. `/run` sigue siendo el único endpoint.
- **Producción en PostgreSQL** (exportación del 28 nov): 6 peticiones y 2 valoraciones. 4 peticiones son pruebas con el agente stub (25–27 nov). **2 son reales con `agent-v1`** (28 nov): latencia 11,0 s y 13,1 s, coste medio 0,0016 €, 1 reintento y ninguna degradada. Las 2 valoraciones son las pruebas stub del 25 nov (no elegibles). Ninguna alerta activa.
- **Memoria y CPU:** el plan gratuito **no muestra Metrics** (solo existe en planes de pago) y el equipo ha decidido no pagar. No hay medición de producción. Medición local: 205–210 MB **con stubs**. Estimación: unos 315 MB con el modelo real y el cliente Gemini. La estabilidad se comprueba con Events y Logs (`INTEGRATION_CHECKLIST.md`, 6.1). Beatriz lo ha documentado en el PR #17.
- **Persistencia tras un reinicio:** procedimiento en `INTEGRATION_CHECKLIST.md`, 6.6 (pendiente, Manuela).
- **Incidencia del 28 nov:** una medición local de memoria gastó por error **27 peticiones de Gemini** de la clave local (sin tocar PostgreSQL, la caché ni el bandit). Detalle y lección en `INTEGRATION_CHECKLIST.md`, 6.5.

### 0.3 check.py hoy (`main` = `6a5ce52`)

| Paso | Estado | Nota |
|---|---|---|
| 1 · Variables de entorno | ✅ | — |
| 2 · Archivos de evaluación | ✅ | 41 casos (16 normal, 10 hard, 8 review, 7 out_of_scope), `reference.csv` 300, `shifted.csv` 15 |
| 3 · App y logs | Sin ejecutar hoy | Llama a `app.serve()`: con `LLM_CACHE=readonly` debería salir de la caché, pero puede gastar cuota. Solo en la prueba final en un clon limpio, con autorización |
| 4 · Drift | ✅ | Tranquilo con los casos normales; alerta con los desplazados (temperatura del aire 2,21, de proceso 2,33, `p_fail` 1,51) |
| 5 · Repositorio | ✅ | 3,5 MB, App URL presente, sin avisos |
| 6 · `--url` (Render) | Sin ejecutar | Escribe una petición real en PostgreSQL y gasta Gemini: solo al final |

### 0.4 Dependencias y tareas pendientes (entrega: lunes 30, 23:59)

```
WP3 agent-v2 ──┬──► WP4: reevaluar el componente B (casos + juez, sin test) ──► criterio 5, Evaluation, Decision
               └──► WP6: campaña de feedback ──► bonus de RL y cifras en vivo de Operations (WP5) y del criterio 7
PR #18 (panel WP5) ──► PR #17 (recursos Render, WP5) ──► docs/campaign-prep (conflicto en CONTRIBUTIONS.md)
```

| # | Tarea | Responsable | Límite propuesto | Bloquea |
|---|---|---|---|---|
| 1 | Corregir las notas de riesgo bajo y subir a **`agent-v2`**; desplegar | WP3 (Jacobo) | **Sáb 28, noche** | Criterio 5, campaña |
| 2 | Fusionar en este orden: PR #18, PR #17 y después `docs/campaign-prep` (fusionando antes `main` en la rama) | Manuela | Sáb 28 | Sección de Beatriz |
| 3 | Persistencia tras un reinicio y revisión de Events y Logs, con capturas para Beatriz | Manuela | Sáb 28 | Operations |
| 4 | Reevaluar el componente B con `agent-v2`: casos y juez (cuota del juez autorizada), **sin volver a evaluar el componente A en test** | WP4 | Dom 29, 12:00 | Criterio 5 |
| 5 | Rejilla de sensibilidad del criterio 1 (usa el test: una sola vez y con permiso del equipo) | WP2 + WP4 | Dom 29, 12:00 | Criterio 1 completo |
| 6 | Campaña de feedback con `agent-v2` (`docs/RL_CAMPAIGN_KIT.md`; el sábado solo si `agent-v2` está desplegado) | Manuela + todos | Dom 29, 18:00 | Bonus, criterio 7 en vivo |
| 7 | Secciones del REPORT y recorte a unas 3.000 palabras | Cada responsable | Dom 29, 20:00 | Entrega |
| 8 | `model_card.json` (`test_evaluated`) y docstring de `component_a.py` | WP1 | Dom 29 | Coherencia |
| 9 | check.py completo en un clon limpio, tag `final`, PR al profesor, Blackboard | Manuela | Dom 29, 22:00 / lun 30 | Entrega |

### 0.5 Presupuesto de palabras del REPORT (unas 3.000 sin tablas)

**Hoy (28 nov):** `main` tiene unas **4.600 palabras** sin tablas: Component A ocupa mucho y Evaluation, Failures y Decision siguen en plantilla. Cada sección debe ajustarse a su presupuesto; los detalles van a `docs/` (como el business case y el RL). La tabla de abajo es del 27 nov y sirve como objetivo.

| Sección | En `main` | Rama de WP1 | Objetivo | Quién |
|---|---|---|---|---|
| Cabecera | 52 | — | 52 | — |
| Business case (con los criterios preregistrados, 420 palabras, **sin cambios** desde `1d0135f`) | 887 | — | 887 | Manuela |
| Architecture | plantilla | 307 | 250 | WP1 + WP3 |
| Data | plantilla | 474 | 150 | WP1 + WP2 |
| Evaluation (componentes, end to end, coste y latencia) | plantilla | 1.257 | 450 | WP4 (+ WP1, WP2) |
| Operations | 180 | — | 300 | WP5 + Manuela |
| Failures | plantilla | 137 | 150 | WP4 |
| Decision | plantilla | 287 | 150 | Todos |
| Bonus: reinforcement learning | 479 | — | 450 | Manuela |
| How to run it | plantilla | 183 | 60 | Manuela |
| AI use | 117 | — | 120 | Todos |
| **Total** | **unas 1.930** | **unas 4.360** | **unas 3.020** | |

Los textos largos que se han quitado del REPORT están completos en [`docs/BUSINESS_CASE.md`](BUSINESS_CASE.md) y en el apéndice de [`docs/WP6_BANDIT.md`](WP6_BANDIT.md).

### 0.6 Auditoría de la rúbrica (28 nov, 15:00)

Leyenda: ✅ hecho y con evidencia · 🟡 implementado o parcialmente validado · ❌ pendiente. «v1» = evidencia con `agent-v1`.

| Requisito del profesor | Estado | Evidencia que ya existe | Qué falta |
|---|---|---|---|
| 1 · Caso de negocio, baseline, éxito y valor en € | ✅ | Criterios preregistrados en `1d0135f`, sin cambios; ahorro medido frente a B2 (0.7) | Rejilla de sensibilidad; texto de Decision |
| 2 · Dos componentes encadenados (ML tabular → agente LLM) | ✅ | Desplegado sin stubs; tests 26 + 41 + 12 + 14 + 22; evaluación de WP4 (v1) | `agent-v2` |
| 3 · App pública en Render con App y Monitoring, claves en Render | ✅ | https://maintai-238a.onrender.com; clave solo en Render | Estabilidad con Events y Logs (sin Metrics en el plan gratuito) |
| 4 · Log de cada petición sin datos personales | ✅ | PostgreSQL con 2 peticiones reales de v1 (tokens, coste, latencia, `session_tag`) | Persistencia tras un reinicio (6.6); valoraciones reales (campaña) |
| 5a · Señal de calidad en el tiempo y regla de alerta | ✅ implementado · 🟡 validado | Revisión y 👎 por hora con denominadores; alertas de revisión, cuota y degradado razonadas en `docs/WP5_OPERATIONS.md` | El umbral de 👎 no está calibrado (limitación declarada); cifras en vivo |
| 5b · Comprobación de drift y `drift-demo` | ✅ | Regla calibrada solo en validación (0–1 % de falsas alarmas); demo tranquila con los normales y con alerta en los desplazados; check.py paso 4 | — |
| 6a · Evaluación de cada componente | ✅ A · 🟡 B | A en test (recall 0,868, PR-AUC 0,926); B: 34 órdenes, validez y grounding 100 % (v1) | B con `agent-v2` |
| 6b · Producto entero en 30+ casos frente al baseline | ✅ (v1) | 41 casos, acierto end to end 0,951 (2 errores del componente A en casos hard) | Repetir los casos con `agent-v2` |
| 6c · Juez LLM contrastado con 20+ etiquetas propias | ✅ | 30 etiquetas, acuerdo 83 %, kappa 0,627 (≥ 0,6) | Comprobar el límite diario del modelo del juez antes de reevaluar |
| 6d · Coste por petición (tokens, €, segundos) | 🟡 | Coste en vivo: 0,0016 € de media en producción (2 peticiones) y ≤ 0,0028 € en la validación controlada. **La latencia de la evaluación (p95 0,009 s) sale de la caché y no vale como medida en vivo** | Latencia p95 en vivo con más tráfico (campaña) y coste mensual al volumen del caso de negocio |
| 7 · Decisión (revisión humana, casos/día, go / no-go) | 🟡 | Hoy el resultado es **go con condiciones** (criterio 5 no cumplido con v1; criterio 7 incompleto) | Texto de Decision con las cifras finales |
| 8 · REPORT de unas 3.000 palabras, entrega y presentación | ❌ | Unas 4.600 palabras en `main`; criterios intactos | Evaluation, Failures, Decision, Architecture; recorte; tag `final`, PR y Blackboard |
| Bonus de RL | 🟡 | Bucle, recompensa, exploración y riesgos implementados y documentados; persistencia y elegibilidad comprobadas; campaña preparada | **Valoraciones reales** con `agent-v2`: sin campaña no hay bonus |

### 0.7 Criterios preregistrados: resultados reales hasta hoy

Fuente: `eval/summary.json` (WP4, 28 nov; test con 2.000 filas para los criterios 1–2, `eval/cases.csv` con 41 casos para los demás), los logs de producción y `docs/GEMINI_VALIDATION.md`. Los umbrales son los de `1d0135f` y no se han cambiado.

| Criterio | Resultado real | Objetivo | Estado | ¿Revalidar con `agent-v2`? |
|---|---|---|---|---|
| 1 · Coste | MaintAI 52.183 € por 1.000 procesos frente a 90.250 € de B2 (baseline principal): **ahorro del 42,2 %**, IC 95 % [25.895; 50.791] € | ≥ 10 % más barato, IC por encima de 0, y rejilla de sensibilidad | ✅ en los valores de trabajo · 🟡 falta la rejilla | No (solo depende del componente A; el coste del LLM, unos 3 € por 1.000 peticiones, no cambia la conclusión) |
| 2 · Recall | **0,868** (B2: 0,794) | ≥ 0,80 y no inferior al baseline | ✅ | No |
| 3 · Reglas de revisión | 17 casos que exigen revisión, **0 incumplimientos** | 100 % | ✅ (v1) | Sí (sale gratis al repetir los casos) |
| 4 · Grounding | 34 órdenes, **0 sin fundamento** | 0 | ✅ (v1) | Sí |
| 5 · Calidad | Juez: agente **0,588** (20 de 34) frente a plantilla 0,618; kappa **0,627** con 30 etiquetas; las etiquetas humanas aprueban el 0,767 | Juez ≥ 0,80 y mejor que la plantilla; kappa ≥ 0,6 | ❌ juez · ✅ kappa | **Sí: es el motivo principal.** 10 de los 12 fallos de fidelidad (R3) son notas de riesgo bajo con coste o parada inventados, el error ya detectado en `agent-v1`; otros 2 (c07, c10) son errores del juez al leer porcentajes, y las personas los aprobaron |
| 6 · Fuera de alcance | 7 de 7 rechazados antes de llamar a un modelo | Todos | ✅ | No (es determinista) |
| 7 · Operación | Drift: ✅ (demo). Coste: ✅ en vivo (≤ 0,003 € por petición). Latencia: la de la evaluación es de caché; en vivo, 1,2–5,5 s en local, **31 s** tras un 429 y 11,0 / 13,1 s en Render (solo 2 peticiones) | p95 < 15 s, < 0,01 € por petición, alerta de drift | 🟡 latencia sin medir con tráfico suficiente; cerca del límite en Render | Sí (latencia p95 de la campaña, tarjeta Operations) |

**Resultado según la tabla go / no-go:** ningún criterio de no-go falla (3, 4, 6, 2 y 1 se cumplen). El peor resultado es **go con condiciones**: criterio 5, «cada orden aprobada por una persona, o usar la plantilla»; criterio 7, «corregir antes de un piloto» si la latencia supera los 15 s. Además, por usar datos sintéticos, siempre es go con condiciones (piloto en la sombra). Si `agent-v2` alcanza ≥ 0,80 en el juez y supera a la plantilla, el criterio 5 pasaría a cumplido. **Eso no se puede afirmar hasta medirlo.**

## 1. Cómo empezar (cada persona, una vez)

```bash
git clone https://github.com/manueladominguez/daiist-group-project.git
cd daiist-group-project
uv sync
cp .env.example .env          # pega TU propia GEMINI_API_KEY en .env (nunca se sube)
uv run python app.py          # http://127.0.0.1:7860, con el banner "Development version"
```

Cada persona usa su **propia clave de Gemini**, creada en su propia cuenta o proyecto de Google, para no compartir cuota.

## 2. Cómo trabajar cada día

```bash
git switch main && git pull                  # empezar siempre desde main actualizado
git switch -c feat/wpN-lo-que-hago           # una rama por tarea
# ... trabajar, probar ...
git add <tus archivos> && git commit -m "feat(wpN): qué has hecho"
git push -u origin feat/wpN-lo-que-hago      # y abrir un PR hacia main en GitHub
```

- **PR hacia `manueladominguez/daiist-group-project` · `main`**, nunca hacia el repositorio del profesor (`ami232`).
- **Otra persona revisa y aprueba** el PR en GitHub (botón *Review changes → Approve*) antes de fusionarlo. Queda registrado y cuenta como contribución.
- **Cada fusión en `main` publica la app en Render.** No se fusiona nada que no arranque con `uv run python app.py`.
- Cada PR añade su línea en `CONTRIBUTIONS.md`, con el nombre de quien hizo el trabajo y la ayuda de IA si la hubo.

## 3. Reglas comunes

1. **Contratos:** `maintai/schemas.py` define qué se pasan los módulos. No se cambia dentro de otro trabajo: se hace en un PR propio y se avisa al equipo.
2. **Cada archivo tiene un dueño** (tabla de la sección 4). Para tocar el archivo de otro, se habla antes con esa persona.
3. **Dependencias:** solo se añaden con `uv add`, avisando antes, y subiendo `pyproject.toml` y `uv.lock` juntos.
4. **El test no se toca** para elegir modelos, umbrales, prompts ni el umbral de drift. Solo train y validación. El test se usa una vez, para el informe.
5. **Hechos, simulaciones y supuestos** se etiquetan siempre por separado.
6. **Gemini:** cada llamada gasta cuota (500 al día con Flash-Lite y 20 con 3.8 Flash). Hay que usar la caché y evitar repetir pruebas.
7. **Nada de claves ni datos personales** en el repositorio, los logs o los ejemplos.
8. **Registros de prueba:** todo lo que tenga versiones `stub-` (los smoke tests del 25 nov) se excluye de la evaluación y del bandit.

## 4. Paquetes de trabajo

| WP | Qué entrega | Archivos de los que es dueño | Depende de | Puede empezar |
|---|---|---|---|---|
| **WP1 · Componente A** | Datos AI4I con licencia, splits fijos, comparación de modelos en validación, calibración, umbral con el modelo económico completo, `model_card.json`, `component_a.assess()` real | `data/`, `training/`, `models/`, `maintai/component_a.py` | — | **Ya** |
| **WP2 · Herramientas y economía** | Datos simulados de repuestos, calendario y políticas; herramientas completas; script de análisis de sensibilidad | `maintai/tools.py`, `maintai/data/`, `maintai/economics.py` | — | **Ya** |
| **WP3 · Agente** | Cliente Gemini (límite por minuto, presupuesto, 429, tokens, caché), agente con ≤ 3 llamadas, prompts versionados, guardrails, modo degradado | `maintai/llm.py`, `maintai/agent.py`, `maintai/prompts/`, `maintai/guardrails.py`, `pipeline.py` | — (usa los stubs de WP1 y WP2) | **Ya** |
| **WP4 · Evaluación** | `eval/cases.csv` (objetivo 90), baselines B1/B2, `evaluate.py`, juez y rúbrica, etiquetas humanas | `eval/cases.csv`, `eval/human_labels.csv`, `evaluate.py`, `eval/judge.py`, `eval/baselines.py` | Splits de WP1 para los casos de test | **Ya** los casos `hard`, `review` y `out_of_scope` escritos a mano |
| **WP5 · Operación** | Lista de features de drift, `reference.csv`, `shifted.csv`, calibración del umbral de drift en validación, alertas, panel de cuota | `maintai/features.py`, `eval/reference.csv`, `eval/shifted.csv`, `monitoring/`, `monitor.py`, `eval/drift_calibration.py` | Splits de WP1 | **Ya** el diseño; datos tras WP1 |
| **WP6 · Bandit (bonus)** | Thompson sampling desde los logs de Postgres, prior simulado (máx. 10 pseudo-observaciones por brazo), panel de RL, campaña de feedback | `maintai/bandit.py`, `eval/simulate_bandit.py`, `maintai/rl_monitor.py` | Estrategias del agente (WP3) para la parte live | **Ya** el bandit y el simulador |
| **WP7 · Interfaz** | Interfaz SaaS: logo, favicon, CSS, formulario, tarjetas de riesgo y orden, traza del agente, dashboards | `app.py`, `assets/` | Contratos (ya están) | **Ya**, contra los stubs |
| **WP8 · Informe y demo** | `REPORT.md`, decisión, presentación, vídeo de respaldo | `REPORT.md`, `docs/` | Todos | Ya el esqueleto; cifras al final |

**Calendario (revisado el 27 nov, noche):** WP1 y WP2 ya están en `main`; WP4 está terminado en su rama. Sábado 28 (WP3 y WP5 integrados y en Render, PR de WP4) · domingo 29 por la mañana (evaluación final) · domingo 29 hasta las 18:00 (campaña de feedback, si hay cuota) · domingo 22:00 (congelación) · lunes 30 (check.py en un clon limpio, tag `final`, PR y Blackboard). Detalle en la sección 0.4.

## 5. Reparto propuesto según el tamaño del equipo

| Personas | Reparto |
|---|---|
| 3 | A: WP1 + WP5 · B: WP2 + WP3 · C: WP4 + WP6 + WP7 · WP8 entre todos |
| 4 | A: WP1 + WP5 · B: WP2 + WP3 · C: WP4 + WP8 · D: WP6 + WP7 |
| 5 | A: WP1 · B: WP3 · C: WP2 + WP4 · D: WP5 + WP6 · E: WP7 + WP8 |
| 6 | A: WP1 · B: WP3 · C: WP4 · D: WP5 · E: WP6 · F: WP2 + WP7 · WP8 coordinado por una persona |

Aunque cada uno tenga su parte, **todos tienen que poder explicar todo** en las preguntas de la presentación.

## 6. Brief de diseño para WP7 (elección final dentro de WP7)

Objetivo: aspecto de SaaS industrial excepcionalmente profesional, con identidad corporativa propia (logotipo original y favicon), CSS personalizado, visualizaciones avanzadas e indicadores de negocio y financieros **calculados con datos reales del sistema** (logs y evaluación, nunca cifras inventadas). Fondo definitivo **Cloud Grey `#F1F5F9`** y tarjetas **blancas `#FFFFFF`**. Dos paletas finalistas; los colores se ajustan donde haga falta para cumplir la accesibilidad.

| Paleta | Primario oscuro | Acento | Claro | Gris |
|---|---|---|---|---|
| Aerospace Blue | `#102E4A` | `#007C9E` | `#A8D8EA` | `#718096` |
| Emerald Systems | `#103B35` | `#008F70` | `#A9D5C6` | `#64748B` |

Contraste medido con la fórmula WCAG 2.1. Para texto normal, AA exige 4,5:1.

| Color | Sobre blanco | Sobre `#F1F5F9` | Uso recomendado |
|---|---|---|---|
| `#102E4A` / `#103B35` | 13,9 / 12,4 | 12,7 / 11,3 | Texto principal, cabecera, botones con texto blanco |
| `#007C9E` (Aerospace) | 4,80 ✅ | 4,38 ⚠️ | Enlaces y botones sobre tarjetas blancas; sobre el fondo gris, solo texto grande (≥ 18,66 px en negrita o ≥ 24 px) |
| `#008F70` (Emerald) | 4,07 ⚠️ | 3,71 ⚠️ | Solo texto grande, iconos o rellenos; para texto normal habría que oscurecerlo |
| `#A8D8EA` / `#A9D5C6` | 1,5 | 1,4 | Solo fondos, rellenos y gráficos, **nunca texto** |
| `#718096` (gris Aerospace) | 4,02 ⚠️ | 3,67 ⚠️ | Etiquetas grandes; para texto pequeño usar uno más oscuro |
| `#64748B` (gris Emerald) | 4,76 ✅ | 4,34 ⚠️ | Texto secundario sobre tarjetas blancas |

Restricciones técnicas para WP7:
- Mantener `serve()` y un único campo de texto para el endpoint `/run`: `check.py` envía un solo argumento. El formulario visible construye ese JSON.
- Recursos de Render: 512 MB de memoria y 0,15 CPU. El consumo real **no se puede medir**: las gráficas de *Metrics* solo existen en los planes de pago, y el equipo ha decidido no pagar (28 nov). La estabilidad se comprueba con Events y Logs (`INTEGRATION_CHECKLIST.md`, 6.1). Preferir los gráficos nativos de Gradio antes que añadir librerías pesadas.
- Colores semánticos (bajo / medio / alto / crítico, o revisión) independientes del acento de marca.
- Logo y favicon originales en SVG dentro de `assets/`. Nada que imite marcas existentes.
- Hallazgo de la plantilla: en Gradio 6.31, los handlers con `api_name=False` aparecen publicados como endpoints llamados `false`, `false_1`... (lo hemos visto en `/config` de la app online). Hay que comprobar en la documentación de Gradio cuál es la forma actual de ocultarlos.
