# QIF — Quantum Information Forecaster

**Research interface v0.4.1 · Forecasting engine v0.3**

QIF investigates whether simulated quantum reservoir dynamics offer useful features for short-horizon financial forecasting. It is a classical numerical simulation, not a quantum computer, trading system, or demonstration of quantum advantage.

## Quick access

| Resource | Link | Description |
| --- | --- | --- |
| Public website | [QIF Research](https://qif-research.onrender.com/) | Public landing page and entry point. |
| Research terminal | [Open dashboard](https://qif-research.onrender.com/research) | Password-protected forecasting and analytical workspace. |
| System health | [API health check](https://qif-research.onrender.com/api/health) | JSON response showing backend status, version and cloud environment. |
| Source code | [GitHub — QI-FINMOD](https://github.com/taimuri99/QI-FINMOD) | Project source, documentation and revision history. |

The hosted pilot uses free Render hosting; the first request after inactivity may take longer. Research terminal access requires authorized credentials.

## Research architecture

```mermaid
flowchart TD
 A[Historical OHLCV candles] --> B[Validate and aggregate]
 B --> C[Causal market features]
 C --> D[Training-only standardization]
 D --> E[Quantum reservoir simulation]
 D --> F[Classical benchmarks]
 E --> G[Pauli observables and information diagnostics]
 G --> H[Validated readout and rolling refits]
 F --> H
 H --> I[Held-out predictions and metrics]
 I --> J[Research dashboard and JSON export]
```

### Data and financial variables

The archive downloader retrieves Binance one-minute spot candles for BTCUSDT, ETHUSDT or SOLUSDT, one asset per run. The loader sorts timestamps, rejects duplicates, missing minute steps, invalid prices/volume and unclosed final candles, then aggregates complete intervals (1, 5, 15 or 60 minutes). Local CSV is an alternative. No fabricated fallback is provided.

Let P(t) be the close. The prediction target is the next candle log return, log(P(t+1)/P(t)). Features are current one-step log return, five- and fifteen-step log price differences, rolling standard deviation of returns, change in log(1+volume), and (high-low)/close. Returns-only mode retains the first three. Features are standardized using the initial training segment and clipped to ±8. Predicted price is P(t) × exp(predicted return). The horizon is one selected candle, not an independently configurable parameter.

### Quantum reservoir

For n qubits, the density matrix has dimension 2^n × 2^n. Input features are divided into groups and mapped through bounded tanh transformations to single-qubit amplitudes and phases. Their tensor product defines a pure input state. Remaining qubits retain the reduced memory state, initially maximally mixed.

The simulated Hamiltonian combines seeded random pairwise ZZ couplings and transverse X fields. In units with reduced Planck constant set to one, U = exp(-i τ H). Each step forms the tensor product of input and memory states, evolves it as UρU†, and optionally applies depolarization: ρ ← (1-p)ρ + pI/2^n. The partial trace over input qubits produces the memory for the next step. Single-qubit Z and pairwise ZZ expectation values are the reservoir readout features.

```mermaid
flowchart LR
 X[Market features] --> A[Input state]
 M[Reduced memory] --> B[Joint density matrix]
 A --> B --> C[Unitary evolution and noise]
 C --> D[Pauli observables]
 C --> E[Partial trace]
 E --> M
 C --> F[Information diagnostics]
```

The state dimension grows exponentially; the dense density matrix has 4^n entries. Increasing qubits raises computational cost without guaranteeing improved accuracy.

| Diagnostic | Definition | Interpretation |
|---|---|---|
| Entropy | S(ρ) = −Tr(ρ log₂ρ) | State mixedness in bits, not market uncertainty directly |
| Mutual information | S(A)+S(B)−S(AB) | Total input–memory correlations; not an entanglement measure by itself |
| Purity | Tr(ρ²) | 1 for a pure state; lower for mixed states |
| Fidelity | (Tr √(√ρ σ √ρ))² | Similarity to preceding reservoir state; 1 for identical states |

The dashboard displays diagnostics at test forecast origins. The API does not expose full density matrices, so no density-matrix heatmap is fabricated.

### Evaluation and benchmarks

Usable labeled observations are split chronologically 60% training, 20% validation and 20% testing (integer rounding). Ridge regularization is selected from 0.01, 0.1, 1, 10, 100 on validation; histogram gradient boosting selects between 3 and 7 maximum leaves. During testing, models are refitted periodically using preceding known labels. The final historical forecast refits using all labeled observations. The empirical range applies the 2.5th and 97.5th percentiles of quantum validation return residuals to the next prediction; coverage is not guaranteed.

| Model | Role |
|---|---|
| Random walk | Zero return, last observed price |
| Quantum reservoir | Ridge on interacting quantum observables |
| Non-interacting reservoir | Same construction with zero ZZ coupling |
| Linear regression | Ridge on standardized financial features |
| Classical reservoir | Seeded tanh recurrent state with ridge readout |
| Gradient boosting | Nonlinear benchmark on financial features |
| Quantum + information | Ridge on observables plus information diagnostics |

Return RMSE = sqrt(mean((predicted return − actual return)^2)); lower is better. The interface multiplies it by 10,000 to show basis points. Price MAE is mean absolute price error in quote units. OOS R² = 1 − sum(squared return errors)/sum(actual return²), relative to the zero-return baseline. Negative values mean worse squared error. Direction accuracy is the fraction of matching return signs; the random walk is not assigned a directional score. A value near 50% does not establish predictive skill, particularly if classes are imbalanced.

### Reading results

The overview explains whether the quantum model beats the baseline on squared return error and identifies the lowest RMSE model. Price and signed-error charts show the last 300 test forecasts with an observation inspector; metrics use the entire test segment. Expand In-depth analysis for the complete comparison and run configuration. Quantum diagnostics use separate scales. Saved runs can be reopened and exported as JSON. The historical next forecast is not a current market quote.

Do not infer accuracy from visually overlapping price lines: a last-price baseline can look excellent in a price-level plot. Compare returns and errors instead. A single short run cannot establish statistical significance or quantum advantage. No transaction costs, significance tests, automated sweeps, cross-asset simultaneous encoding or guaranteed interval calibration are implemented. Repeated tuning on the same test window invalidates its role as an untouched test; reserve independent dates for final evaluation.

## Implementation map

| Path | Purpose |
|---|---|
| backend/main.py | FastAPI routes, cloud authentication, limits, JSON storage |
| backend/market_data.py | OHLCV validation and aggregation |
| backend/legacy_qif.py | Archive downloader and original prototype |
| backend/quantum.py | Density matrix simulation and diagnostics |
| backend/model.py | Features, benchmarks, chronological evaluation |
| backend/live.py | Local polling worker and SQLite ledger |
| frontend/index.html | Responsive self-contained interface, no external JS libraries |
| render.yaml | Cloud deployment blueprint |
| data/ | Local datasets and generated results; keep ignored |
| tests/ | Synthetic smoke tests |

API: GET /api/health, POST /api/backtest, GET /api/experiments, GET /api/experiments/{run_id}, GET /api/live, POST /api/live/start and /api/live/stop. The backend health version remains 0.3 intentionally; v0.4 changes presentation only.

## Research workspace (v0.4.1)

Use the sidebar to switch between experiment setup, overview, forecasts, benchmarks, quantum lab, saved experiments, test observations, methodology and live research. The same result remains available across workspaces. Forecast charts support price, log returns in basis points, signed price error and trailing 30-observation OOS R². Returns are reconstructed as log(price / random_walk_price), because the backend random-walk prediction is the last known close. Rolling skill is 100 × (1 − sum of squared quantum return errors / sum of squared actual returns); incomplete windows and zero denominators are unavailable. Overlapping windows are descriptive, not independent tests. Hover over the chart or use the keyboard-accessible observation slider. Toggle series using the legend. Export full test observations as CSV or the full experiment as JSON. Quantum charts can expand individually.

The original quantum implementation calculates entropy and purity on the **full** evolved density matrix, not the reduced memory matrix. For n qubits, entropy is bounded by 0 and n bits and purity by 2⁻ⁿ and 1. Without noise, unitary evolution preserves the spectrum of the input–memory product state; a pure input with two maximally mixed memory qubits can therefore produce full-state entropy near 2 and purity near 0.25. These values do not by themselves establish useful predictive memory.

## v0.5 — Extensible financial intelligence

The feature registry in `backend/features.py` is the single source of truth for feature IDs, groups, descriptions and causal calculations. The `/api/features` endpoint exposes this catalog to the UI. Add a new OHLCV feature by registering a function `(dataframe, lookback) -> Series`; no UI or model edits are required for ordinary additions. External datasets still require adapters and timestamp alignment. The original six-feature `all` preset and `returns` preset remain; `expanded` selects the full registry. Individual selections override presets. Undefined interior values are rejected rather than silently compressing time. Constant-feature correlations are undefined and displayed as missing.

`backend/encoding.py` provides legacy grouped encoding, training-only PCA and seeded random projection. The latter two compress to at most two features per input qubit. Classical benchmarks receive the original standardized features. These comparisons do not establish quantum advantage. The quantum Hamiltonian and live worker remain unchanged.

Forecast horizons are 1–24 candles. The target is log(close[t+h]/close[t]); the random walk predicts zero. Training and validation labels crossing the next split boundary are excluded; rolling refits only use matured labels. Overlapping test targets are dependent. The next forecast uses the latest available feature row. Empirical interval coverage is measured on held-out targets using validation residual quantiles. Direction accuracy is reported for the return model; dedicated classification and volatility targets are deferred.

The Financial intelligence workspace shows the selected features, training-only Pearson correlations, the last 300 feature observations and empirical interval coverage. Feature timestamps denote candle opens; forecast timestamps denote target candle closes. The registry includes price/momentum, risk, volume, information complexity and simple causal regime proxies. No external datasets, cross-asset joins, dedicated volatility model, re-uploading or multi-reservoir implementation are included yet. Existing saved experiments remain readable. Cloud limits and authentication are unchanged.

## Installation and usage

### Existing installation: update to v0.5

Copy only the seven supplied files to their matching paths: `backend/features.py`, `backend/encoding.py`, `backend/model.py`, `backend/main.py`, `frontend/index.html`, `tests/test_features.py`, and `README.md`. Keep the rest of the project. Run `python -m unittest discover -s tests` in the activated environment, then `bash run.sh`. Test locally before committing and pushing. No new dependencies.

### New local installation (macOS)

Install Python 3.12, clone the repository and open the project folder in VS Code. Run:

```bash
bash setup.sh
bash run.sh
```

Open http://127.0.0.1:8000. Keep the terminal running; Ctrl+C stops it. Alternatively `chmod +x Launch-QIF.command` once and double-click the launcher, or run `bash Launch-QIF.command`. Local API documentation: http://127.0.0.1:8000/docs. Local mode is unauthenticated; do not expose it directly to the internet.

### Run an experiment

1. Choose BTCUSDT, January 1 2025, 3 days, 5-minute candles and 4 qubits.
2. Run the experiment; wait for completion. For advanced settings, vary one parameter at a time and retain at least one memory qubit.
3. Read the summary, inspect price/error charts, compare benchmarks and expand the technical results.
4. Export JSON and record the date window, configuration and source. Saved experiments can be reopened from History.
5. For local CSV, put `market.csv` in `data/` with columns `time,open,high,low,close,volume`, contiguous one-minute candle OPEN timestamps in UTC. Local mode uses the entire CSV regardless of date controls; symbol is only a label.

### Local live research

Start the worker in Live research. It polls Binance spot REST every 10 seconds, uses up to 1,000 completed one-minute candles and a fixed three-qubit model. It refits for each forecast, saves only forecasts generated before target close and reconciles actuals from closed candles. SQLite persists locally; restart the worker manually after server restart. Missed deadlines are skipped. Exchange access varies by region. Stop the worker when finished. No trading signals are provided.

### Cloud deployment (existing Render pilot)

The existing service uses `render.yaml`. For a new service, create a Blueprint from GitHub, select the main branch, and supply `QIF_PASSWORD` (unique random password, at least 20 characters) in Render only. Username: `researcher`. Use HTTPS. Public landing page and health endpoint are unauthenticated; research and other API routes require Basic authentication. Preserve the working runtime settings on the existing service.

Cloud limits: archive only, 4 qubits maximum, 3 days maximum, 1,000 aggregated candles maximum and one concurrent backtest per process. Live worker disabled. Free instances may sleep, have limited resources and lose saved experiments on restart; export results. No persistent cloud disk or production-grade rate limiting is provided. Do not share credentials.

For an existing deployment, push only the intended files:

```bash
git add frontend/index.html README.md
git status --short
git commit -m "QIF v0.4 - Research analytics interface"
git push origin main
```

Verify Render deployment, `/api/health`, authenticated `/research`, a historical experiment and JSON export. Anonymous research API requests should return 401. The public landing page is unchanged in this release.

### Tests

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests
```

Synthetic tests check basic behavior, not real-market predictive accuracy. Keep `.venv`, caches, secrets and generated data out of Git.

## Beta 7 — Quantum laboratory (initial increment)

The existing NumPy/SciPy simulator remains the reference. New diagnostics are registered in `backend/quantum_diagnostics.py`: subsystem entropy, negativity, logarithmic negativity, computational-basis L1 coherence and successive-state trace distance. The latest observed state is exported as real/imaginary matrices and eigenvalues. These diagnostics are analysis-only; the original four diagnostic readout features remain unchanged.

`backend/memory.py` measures held-out historical reconstruction of encoded financial inputs using fixed ridge readouts, lags 1–24, and quantum, uncoupled, classical reservoir and current-input controls. Mean squared correlation is descriptive, not intrinsic memory capacity; autocorrelated inputs can inflate it. Qiskit integration, synthetic memory tests, new forecast targets and significance testing remain future work.

Install replacement files at their matching paths, activate the existing virtual environment, run `python -m unittest discover -s tests`, then `bash run.sh`. Existing hosting configuration is unchanged.

## Beta 7.1 — Optional Qiskit and research workspace

Install locally in the existing environment: `python -m pip install -r requirements-qiskit.txt`. Restart QIF with `bash run.sh`, then select Simulation engine in the experiment form. NumPy is the default; Qiskit uses DensityMatrix.evolve and partial_trace with the same SciPy-generated unitary and identical noise, encoding and readout. Qiskit indexes the least significant qubit first, so the input subsystem is traced using the highest indices. This is exact classical simulation, not Aer shot sampling or hardware. In Beta 7.1 Qiskit was local only; Beta 8 enables it on Render.

Financial intelligence now shows the feature catalog before a run and trailing measured statistics after a run. Older saved results without feature_analysis need a new experiment. The quantum lab includes an independent interactive qubit illustration and a memory-flow diagram.

Suggested tests: run the same BTCUSDT archive configuration with both engines, then vary coupling, encoding, and input count one at a time. Compare forecast metrics, density matrices and reconstruction curves. Numerical agreement is expected, not improved accuracy from changing libraries.

Run `python -m unittest discover -s tests`. Qiskit parity tests skip if the optional library is absent.

## Beta 8 — Cloud quantum simulation

Both engines are selectable when installed on the server. NumPy remains the default. Render uses the Free instance and installs both requirements files. Existing authentication, single-worker lock, archive-only limit of four qubits, three days and 1000 candles, and disabled live worker are retained. No IBM account or hardware is used.

### Update and use

Copy the four Beta 8 replacement files to their matching paths in a working Beta 7.1 checkout. Keep requirements-qiskit.txt and backend/simulators.py from Beta 7.1. Commit and push to main. In Render, verify the service Build Command is `python -m pip install -r requirements.txt -r requirements-qiskit.txt` (update manually if Blueprint sync has not applied it). Keep the existing password and Python version settings. Deploy and check `/api/health` reports 0.8, then open `/research` and select Qiskit. Run identical NumPy and Qiskit experiments to check parity. For local use, activate .venv and install requirements-qiskit.txt if needed, then run `bash run.sh`.

Free hosting has 512 MB RAM; Qiskit runtime memory and deployment are not yet verified. If deployment fails, restore the previous successful deploy or revert the Beta 8 commit and restore the old build command. No paid upgrade is required. Review Render billing and build spend limits: https://render.com/docs/free and https://render.com/docs/build-pipeline.

## Beta 8.1 — Research Studio

The frontend uses adaptive frosted-glass workspace themes, native sliders paired with numeric fields, a dedicated memory workspace, and measured overview and benchmark charts. Cumulative log returns are displayed only for one-step forecasts and are not trading profits. The existing quantum laboratory, financial feature catalog, exports, simulator selector and cloud limits remain intact. No new dependencies or backend changes.

### Update and use
Replace `frontend/index.html` and `README.md` only. Restart with `bash run.sh` locally, or commit and push both files to trigger the existing Render deployment. Run a historical experiment before inspecting charts. Older results may lack quantum or financial diagnostics.


## Beta 8.1.1 — Forecast inspector hotfix
The observation slider supports native dragging and keyboard navigation. Click the chart to select an observation; passive pointer movement no longer overrides the slider. Chart headings follow the selected metric. Replace `frontend/index.html` and this README; no backend or hosting changes are required.


## Research Studio interface refinement (8.1.2)
Visible beta branding removed. Forecast inspection updates the marker without rebuilding the chart; arrow buttons and numerical entry provide alternative navigation. Added return scatter, error histogram, signed forecasting skill, density matrix component selector and eigenvalue spectrum. Existing backend and hosting unchanged. Replace `frontend/index.html` and `README.md`, then hard-refresh after deployment.
