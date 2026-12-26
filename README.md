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


## Conceptual architecture

```mermaid
flowchart TD
 A[Historical OHLCV] --> B[Causal financial features]
 B --> C[Training-fitted standardization]
 C --> D[Quantum input encoding]
 C --> E[Classical benchmarks]
 D --> F[Recurrent density-matrix evolution]
 F --> G[Pauli observables and information diagnostics]
 G --> H[Ridge readout]
 E --> I[Chronological held-out evaluation]
 H --> I
 F --> J[Temporal reconstruction and spectral analysis]
```

### Mathematical formulation and derivations

Let $P_t$ be the closing price and $h$ the forecast horizon. The logarithmic target follows from the price ratio:

```math
y_{t,h}=\log(P_{t+h}/P_t),\qquad \widehat P_{t+h}=P_t e^{\widehat y_{t,h}}.
```

For standardized encoded group $g_j$, the implemented input angles are

```math
\theta_j=\frac{\pi}{2}(1+\tanh(\kappa g_{j,0})),\qquad \phi_j=\pi\tanh(\kappa\,\mathrm{mean}(g_{j,1:})).
```

The phase is zero for a singleton group. The input state is a tensor product of normalized single-qubit states:

```math
|\psi_t\rangle=\bigotimes_j\left(\cos(\theta_j/2)|0\rangle+e^{i\phi_j}\sin(\theta_j/2)|1\rangle\right).
```

For seeded couplings $J_{ij}$ and local fields $b_i$, the Hamiltonian and evolution are

```math
H=c\sum_{i,j:\,i\lt j}J_{ij}Z_iZ_j+\sum_i b_iX_i,\qquad U=e^{-i\tau H}.
```

Hermiticity implies $U^\dagger U=I$. With memory state $M_{t-1}$ and depolarization probability $p$,

```math
R_t=U(|\psi_t\rangle\langle\psi_t|\otimes M_{t-1})U^\dagger,
```

```math
\rho_t=(1-p)R_t+pI_D/D,\qquad M_t=\mathrm{Tr}_A\rho_t.
```

Trace preservation follows from cyclicity: $\mathrm{Tr}(UXU^\dagger)=\mathrm{Tr}(X)$. Partial trace preserves total trace, so normalized initial memory $I_B/B$ remains normalized. In a product basis, $(M_t)_{bb'}=\sum_a(\rho_t)_{ab,ab'}$.

```mermaid
flowchart LR
 A[Encoded input state] --> C[Tensor product]
 B[Previous memory state] --> C
 C --> D[Unitary evolution and optional noise]
 D --> E[Pauli expectation values]
 D --> F[Partial trace over input]
 F --> B
 E --> G[Forecast readout]
 D --> H[Quantum information diagnostics]
```

The readout features are $z_{t,k}=\mathrm{Tr}(\rho_t O_k)$ for single-qubit $Z_i$ and pairwise $Z_iZ_j$. For centered training design $Z$ and target $y$, ridge minimizes

```math
L(w)=\|y-Zw\|_2^2+\alpha\|w\|_2^2.
```

Setting its gradient to zero gives $(Z^\top Z+\alpha I)w=Z^\top y$ and hence $w=(Z^\top Z+\alpha I)^{-1}Z^\top y$ for positive $\alpha$. The intercept is unpenalized; centering gives the corresponding intercept from training means.

### Information measures and spectral interpretation

For eigenvalues $\lambda_i$ of $\rho$, normalization gives $\sum_i\lambda_i=1$. Diagonalizing the density operator yields

```math
S(\rho)=-\sum_i\lambda_i\log_2\lambda_i,\qquad \gamma=\mathrm{Tr}(\rho^2)=\sum_i\lambda_i^2.
```

The participation ratio $1/\gamma$ ranges from 1 for a pure state to $D$ for the maximally mixed state. It is not necessarily the algebraic rank. Mutual information is $I(A:B)=S(A)+S(B)-S(AB)$; it measures total correlations, not entanglement alone. Negativity is $(\|\rho^{T_A}\|_1-1)/2$. Squared Uhlmann fidelity is $F(\rho,\sigma)=(\mathrm{Tr}\sqrt{\sqrt\rho\sigma\sqrt\rho})^2$.

### Memory and forecast evaluation

For lag $\ell$, the memory probe fits a ridge map from current states to past encoded inputs. Its reported score is the mean of squared held-out Pearson correlations over valid components:

```math
m(\ell)=\frac{1}{K_\ell}\sum_{j\in V_\ell}\mathrm{corr}(x_{t-\ell,j},\widehat x_{t-\ell,j})^2.
```

This is not the residual-based coefficient of determination. The interacting-minus-uncoupled contrast is descriptive and does not isolate a causal quantum advantage.

For $N$ held-out returns, the zero-return baseline gives

```math
\mathrm{RMSE}_{bp}=10^4\sqrt{\frac1N\sum_t(y_t-\widehat y_t)^2},\qquad R^2_{OOS}=1-\frac{\sum_t(y_t-\widehat y_t)^2}{\sum_t y_t^2}.
```

The latter is undefined if the denominator is zero. The price interval uses validation return residuals $e=y-\widehat y$ and their 2.5th and 97.5th percentiles:

```math
[L,U]=[P_t e^{\widehat y+q_{.025}(e)},\ P_t e^{\widehat y+q_{.975}(e)}].
```

```mermaid
flowchart LR
 A[First 60%: initial training] --> B[Next 20%: validation]
 B --> C[Final 20%: held-out forecasts]
 C --> D[Report error and interval coverage]
 B --> E[Residual quantiles and model selection]
 E --> C
```

The overview interval marker is a fixed representation of the forecast, not an adjustable model parameter. The forecast explorer separately allows selection of historical observations. All diagrams describe the implemented architecture rather than empirical findings.

## Interpretation and limitations

Small differences in forecast error are not sufficient to establish statistical significance. Financial returns are noisy, nonstationary and dependent; overlapping horizons further complicate inference. The current evaluation does not establish economic profitability, account for execution costs, or prove a quantum speedup. Cumulative one-step log returns are descriptive, not strategy P&L. Robust conclusions require repeated independent time windows, multiple seeds, matched-input and matched-complexity controls, synthetic memory probes, uncertainty estimates and correction for multiple comparisons. Density-matrix simulation scales exponentially with qubit count.

## Local forecast comparison

Price-level curves can conceal small forecast differences. The forecast explorer therefore includes selectable local windows and two paired diagnostics. For quantum prediction $P_Q$, random-walk prediction $P_R$, and realized price $P_A$, the divergence is

```math
D_t=10^4\log(P_Q/P_R).
```

The relative absolute price error is

```math
G_t=|P_R-P_A|-|P_Q-P_A|.
```

Positive $G_t$ indicates a smaller absolute price error for the quantum model. The window reports wins, losses and ties; these are descriptive counts, not independent statistical trials or evidence of profitability. The divergence and error charts use symmetric zero-centered axes, while the local price chart uses a window-specific scale.

## Financial feature catalogue and input scope

The current registry contains 31 engineered variables, all derived from the selected asset's OHLCV history. They are not 31 independent data sources. The forecast target remains the forward log return; selecting a different input does not change that target.

| Group | Feature identifiers | Interpretation |
| --- | --- | --- |
| Baseline (6) | `r`, `r5`, `r15`, `vol`, `volume`, `range` | One-, five- and fifteen-bar returns, rolling return standard deviation, log volume change and normalized high-low range |
| Momentum (6) | `acceleration`, `rsi`, `ema_deviation`, `macd`, `bollinger`, `slope` | Changes in returns, rolling return-based RSI, moving-average deviations and trend |
| Risk (6) | `realized_vol`, `ewma_vol`, `parkinson`, `garman_klass`, `atr`, `downside` | Trailing return dispersion and range-based risk estimates |
| Volume (5) | `relative_volume`, `volume_momentum`, `obv_change`, `illiquidity`, `money_flow` | Relative activity, signed volume and liquidity proxies |
| Information (5) | `shannon`, `permutation`, `autocorrelation`, `skewness`, `kurtosis` | Return-sign entropy, ordinal-pattern entropy and distributional dependence |
| Regime (3) | `trend_regime`, `vol_regime`, `volume_regime` | Trailing trend, relative volatility and above-average volume |

The `returns` selection uses the three baseline returns; `all` uses six baseline features; `expanded` uses the full registry. A nonempty explicit `selected_features` list overrides the preset. Features with undefined values inside the usable series cause the experiment to fail rather than silently impute observations.

## Experimental reproducibility and controls

A reproducible reference configuration is BTCUSDT, 1 January 2025, three days, five-minute candles, four qubits, two input qubits, coupling 1, evolution time 0.7, encoding strength 1, noise 0, seed 42, lookback 20 bars, refit every 60 bars, horizon one bar, grouped encoding, baseline features and NumPy with diagnostics enabled. This is an example protocol, not a claim of measured performance.

| Controlled comparison | Hold fixed | Scientific question |
| --- | --- | --- |
| NumPy versus Qiskit | Data, seed, parameters and features | Are the numerical implementations consistent within floating-point tolerance? |
| Coupling zero versus nonzero | Input representation, seed and readout procedure | How does interaction affect reconstruction and prediction? |
| Returns versus baseline versus expanded | Asset, time window, horizon and architecture | Does additional engineered information improve held-out results? |
| Different historical windows and assets | Evaluation protocol and configuration | Are findings stable across market conditions? |

Retain the exported JSON, exact configuration, run identifier, source, date range, repository commit and dependency versions. Preserve the original data or its checksum separately where possible; the current export is not a complete data-provenance manifest. Report all tested configurations, including negative results. Reserve independent windows for confirmation rather than repeatedly selecting models on the same test set.

## Scope of generalization

The reservoir consumes numerical feature vectors, not asset-specific semantics. The current data layer supports single-asset crypto OHLCV experiments and local CSV input; synchronized cross-asset features, macroeconomic releases and alternative prediction targets are not implemented in this documented configuration. Extending the data layer requires explicit observation availability timestamps, causal alignment, missing-data policies and train-only transformations. The same quantum state update can then be investigated without assuming that its predictive performance transfers across markets.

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
