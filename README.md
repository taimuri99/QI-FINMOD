# QIF — Quantum Information Forecaster

## Abstract

QIF is a computational research platform for investigating the relationship between quantum information dynamics, temporal memory and short-horizon financial forecasting. It combines historical market observations, causal financial feature engineering, simulated open quantum reservoirs and classical statistical learning within a chronological evaluation framework. Its central question is whether quantum-inspired state representations contain incremental predictive information relative to conventional models. QIF is a classical simulation research environment, not a trading system or evidence of quantum computational advantage.

## Research questions

1. Do interacting quantum reservoirs improve out-of-sample return prediction relative to zero-return, linear and nonlinear classical benchmarks?
2. How do coupling, evolution time, input encoding and subsystem dimensions affect state dynamics and historical input reconstruction?
3. Do quantum information diagnostics provide incremental predictive information beyond Pauli observables?
4. How sensitive are results to financial feature selection, market regimes and experimental configuration?

## Data and forecasting target

Historical Binance spot OHLCV candles are retrieved from the [public archive](https://data.binance.vision/), or supplied through local CSV files. Supported archive assets include BTCUSDT, ETHUSDT and SOLUSDT. The loader checks continuity, duplicate timestamps, valid prices and volume, and aggregates complete intervals. Each experiment considers one asset.

For closing price P(t), the target is the forward log return y(t,h) = log P(t+h) − log P(t). A predicted return is converted to price using P(t) exp(y_hat). The zero-return benchmark predicts the current price. Features are computed using information available at the forecast origin, including lagged returns, volatility, volume and price range. Expanded feature sets include momentum, risk, liquidity proxies, entropy and regime descriptors. The legacy configuration value `all` denotes the six baseline variables; expanded features are a separate selection.

## Methodology

### Financial representation

Features are standardized using the initial training segment and clipped to control extreme values. Grouped encoding, training-fitted principal component analysis and seeded random projection provide alternative representations for the quantum input subsystem. The classical linear, boosting and reservoir models use the standardized financial features; therefore comparisons with compressed quantum inputs are not strictly input-matched.

### Quantum reservoir dynamics

The reservoir contains input and memory qubits. At each observation, financial features determine angles and phases of a product input state. The input density operator is combined with the retained memory state and evolved under a seeded transverse-field Ising Hamiltonian with pairwise ZZ interactions and local X fields. The unitary is U = exp(−i τ H), with evolution time τ. Optional depolarization mixes the evolved density matrix with the maximally mixed state.

The input subsystem is then traced out, leaving a reduced memory density matrix for the next observation. This recurrent state update provides a mechanism for temporal dependence. Z and pairwise ZZ expectation values form the reservoir readout features. Ridge regression maps these features to forward returns. A separate model augments the observables with entropy, mutual information, purity and fidelity.

NumPy/SciPy and Qiskit implement alternative classical simulation paths for the same mathematical dynamics. Changing the simulator is a numerical consistency experiment, not a change in predictive architecture. Neither path requires quantum hardware.

### Quantum information diagnostics

The laboratory reports full-state and subsystem entropy, mutual information, purity, successive-state fidelity, negativity, logarithmic negativity, computational-basis coherence and trace distance. The latest observed density matrix is exported with real and imaginary components and its eigenvalues. The spectrum supports checks of trace normalization, spectral purity, entropy and inverse purity (participation ratio). These are state descriptors, not direct evidence of forecasting skill or quantum advantage.

### Temporal memory

For each historical lag from 1 to 24 candles, a fixed ridge readout reconstructs past encoded financial inputs from current reservoir features. Scores are held-out squared Pearson correlations averaged across nonconstant encoded components. The dashboard compares interacting and uncoupled quantum reservoirs, a classical reservoir and a current-input control. It displays lag curves, a heatmap, lag-band means, peak reconstruction and interacting-minus-uncoupled differences. These descriptive scores are not intrinsic memory capacity: autocorrelation and squared correlation can obscure sign errors or calibration deficiencies. Lag bands are 1–4, 5–12 and 13–24 candles, with available lags weighted equally.

### Chronological evaluation

The initial 60% of labeled observations is used for training, the next 20% for hyperparameter validation and the final 20% for held-out forecasting. Fit boundaries account for the forward target horizon. Readouts are periodically refitted using labels available at the forecast origin; the initial feature transformation remains fixed. Ridge penalties and boosting complexity are selected on validation error. The reservoir is driven chronologically, without resetting at each forecast.

Benchmarks include zero-return random walk, uncoupled quantum reservoir, linear ridge regression, classical recurrent reservoir, histogram gradient boosting and the information-augmented quantum readout when diagnostics are enabled. Reported metrics include return RMSE, price MAE, directional accuracy and out-of-sample R² relative to zero-return prediction. Positive R² indicates lower squared error than that baseline. Empirical forecast intervals use validation residual quantiles; their nominal coverage is not guaranteed under distribution shift.

## Interpretation and limitations

Small differences in forecast error are not sufficient to establish statistical significance. Financial returns are noisy, nonstationary and dependent; overlapping horizons further complicate inference. The current evaluation does not establish economic profitability, account for execution costs, or prove a quantum speedup. Cumulative one-step log returns are descriptive, not strategy P&L. Robust conclusions require repeated independent time windows, multiple seeds, matched-input and matched-complexity controls, synthetic memory probes, uncertainty estimates and correction for multiple comparisons. Density-matrix simulation scales exponentially with qubit count.

## Research environment

- [Research dashboard](https://qif-research.onrender.com/research) (authorized access)
- [Public site](https://qif-research.onrender.com/)
- [API health](https://qif-research.onrender.com/api/health)
- [Source repository](https://github.com/taimuri99/QI-FINMOD)

Local execution requires Python 3.12 and the dependencies in `requirements.txt`; `requirements-qiskit.txt` provides the optional Qiskit engine. From the repository root, activate the virtual environment and run `bash run.sh`. The local dashboard is served at http://127.0.0.1:8000. Tests can be executed with `python -m unittest discover -s tests`.

The hosted research environment limits experiments to archive data, four qubits, three days, 1,000 aggregated candles and one concurrent experiment per process. Live forecasting is disabled on the hosted service. Saved experiments may be lost when ephemeral storage resets; export JSON results for reproducibility. Older exports may not contain all diagnostic fields. Keep credentials and generated data outside source control.

## Selected theoretical references

- Fujii, K. & Nakajima, K. (2017). Harnessing disordered-ensemble quantum dynamics for machine learning. *Physical Review Applied*, 8, 024030. https://doi.org/10.1103/PhysRevApplied.8.024030
- Dambre, J. et al. (2012). Information processing capacity of dynamical systems. *Scientific Reports*, 2, 514. https://doi.org/10.1038/srep00514
- Watrous, J. *The Theory of Quantum Information*. https://cs.uwaterloo.ca/~watrous/TQI-notes/
- Preskill, J. *Quantum Information and Computation lecture notes*. https://theory.caltech.edu/~preskill/ph219/
- Qiskit quantum information API. https://docs.quantum.ibm.com/api/qiskit/quantum_info

These references motivate the mathematical framework; they do not validate QIF's empirical financial results.
