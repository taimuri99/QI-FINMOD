# QIF v0.3 — Quantum Information Forecaster

Experimental financial forecasting using simulated quantum reservoir dynamics. No trading, no proven predictive advantage.

## macOS quick start
Install Python 3.12 (already installed for existing users). Open this folder in VS Code. Run `bash setup.sh` once, then `bash run.sh` and visit http://127.0.0.1:8000. Alternatively run `chmod +x Launch-QIF.command` once and double-click that file in Finder. It opens the browser and starts the server. If macOS blocks it, use the terminal command `bash Launch-QIF.command`. Keep the terminal open; Ctrl+C stops the server. API docs: http://127.0.0.1:8000/docs.

## Structure
- setup.sh: master dependency installer, explicitly Python 3.12.
- run.sh: local server launcher.
- Launch-QIF.command: Mac launcher.
- requirements.txt: dependencies.
- backend/main.py: API and experiment storage.
- backend/market_data.py: validated historical OHLCV ingestion.
- backend/legacy_qif.py: original archive downloader and standalone prototype.
- backend/quantum.py: density matrix reservoir, Hamiltonian, partial trace, entropy, mutual information, purity, fidelity.
- backend/model.py: causal features, validation, rolling refits, benchmarks and empirical forecast interval.
- backend/live.py: polling worker and SQLite forecast ledger.
- frontend/index.html: dashboard, laboratory, live history, saved runs.
- data/: ignored local datasets and results.
- tests/: synthetic smoke tests.
- .gitignore: excludes environment, secrets, generated data.
- .vscode/tasks.json: Launch QIF task.

## Research workflow
1. Choose asset, historical dates, interval and quantum parameters. Start with 3 days, 5 minutes, 4 qubits.
2. Download Binance archive candles or place your own contiguous one-minute CSV at data/market.csv (time,open,high,low,close,volume; time is candle OPEN UTC). Local mode uses entire CSV regardless of date controls. Symbol is a label in local mode.
3. Aggregate complete candles, compute causal returns, momentum, volatility, volume and range; fit scaler on training only.
4. Encode feature groups into input qubits; preserve reduced memory state, evolve with Ising Hamiltonian and optional depolarization. Measure Z and ZZ; compute quantum diagnostics.
5. Chronological 60/20/20 split; choose readout hyperparameters on validation; rolling refit using only known targets. Compare random walk, linear, noninteracting quantum, classical reservoir, gradient boosting and quantum with information features.
6. View predictions, diagnostics and errors; export JSON. Forecast interval uses validation residual quantiles, not guaranteed 95% coverage. Historical forecast is not a current quote.
7. Repeat with one parameter changed; reserve an untouched dataset for final conclusions. Automated sweeps, cross-asset simultaneous encoding, volatility targets and statistical significance tests remain future work.

## Live mode
Start the worker in the webpage. Polls Binance spot REST every 10 seconds; uses up to 1,000 recent completed one-minute candles and a fixed 3-qubit configuration. Refits from scratch for each new forecast. Only forecasts generated before target close are inserted; actuals are reconciled from closed candles. SQLite persists across restarts; worker must be restarted manually. Missed deadlines are skipped. Exchange availability varies by region; errors appear in UI. No fabricated fallback. Live forecasts are not trading signals. Local mode is single-user and unauthenticated; do not expose local mode directly to internet. Cloud mode disables live worker.

## GitHub
Create an empty private repository, then from this folder:
```
git init
git add .
git status
git commit -m "QIF v0.3 research platform"
git branch -M main
git remote add origin YOUR_REPOSITORY_URL
git push -u origin main
```
Review staged files before commit. GitHub Pages cannot execute Python. Cloud deployment configuration is included; see below.

## Test
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests`. Synthetic tests do not establish real-market accuracy.

## Cloud deployment (Render, initial pilot)
Push the updated files to GitHub. In Render, create a Blueprint from the repository and select `render.yaml`. Supply a unique random password of at least 20 characters for QIF_PASSWORD in Render only; never commit it. The Python version is pinned to 3.12.10 for hosting. Render assigns the public HTTPS URL. The landing page and health endpoint are public; `/research` and all other API routes require HTTP Basic authentication (username `researcher`). Use HTTPS only. Local mode remains unchanged.

Cloud limits: archive data only, up to 4 qubits, 3 days and 1000 aggregated candles per experiment; one concurrent backtest per process. Start with 3 days, 5 minutes, 4 qubits. Live worker is disabled. Free instances may sleep, have limited CPU/RAM, and lose saved results on restart or redeploy; export JSON immediately. No persistent disk, continuous operation, public research data, or production-grade rate limiting is provided. Exchange archive availability and hosted performance must be verified. Do not share the research password publicly.

After deployment, check `/api/health`, open `/research`, sign in, run a small historical backtest and export results. Confirm anonymous API requests return 401. For local use continue `bash run.sh`.
