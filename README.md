# Label Smoothing Trades Away Conformal Set Efficiency at Matched Accuracy

Code, logged probabilities, and paper source for the FMLDS 2026 submission.

**Finding.** Isolating label smoothing at matched top-1 accuracy (~0.848) on CIFAR-10,
mean APS/RAPS prediction-set size still inflates ~25% from eps=0 to 0.1 (Spearman rho=0.94,
p<1e-6), marginal coverage drifts conservative (0.941 to 0.958), and size-stratified coverage
violation rises (monotone and significant for RAPS), while top-label ECE does not improve.
Every stratum deviation is in the conservative, over-covering direction: an adaptivity and
efficiency loss, decoupled from what calibration metrics report.

## Layout

```
paper/     LaTeX source + compiled PDF (IEEEtran, 4pp)
src/       training, conformal estimators, analysis
results/   per-epoch test-set softmax probabilities for every (eps, seed) run + metrics
figures/   generated figures (plotnine, grayscale, series by linetype/shape)
```

## Reproduce the paper's numbers (no training needed)

The logged probabilities ship in `results/` (one `probs_eps{eps}_seed{s}.npz` per run:
`P` is float16 `(epochs, 10000, 10)` per-epoch test softmax, `acc` per-epoch accuracy).
Regenerate metrics, Table I, and both figures directly from them:

```
python3 src/analyze.py
```

Dependencies: numpy, scipy, pandas, plotnine. Writes `results/metrics.json`,
`paper/table_main.tex`, `figures/fig_trend.png`, `figures/fig_strata.png`.

The binding-penalty RAPS robustness check (lambda=0.1, k_reg=2, Sec. IV-C of the paper)
is reproduced by the same estimators in `src/conformal.py`; its outputs are in
`results/upgrade_numbers.json`.

## Retrain from scratch (optional)

`src/train_and_log.py` trains the compact CNN (~0.4M params, 30 epochs, SGD one-cycle,
MPS/CUDA/CPU) and logs per-epoch test probabilities:

```
EPS_LIST="0.0,0.05,0.1" SEEDS="0,1,2,3,4" EPOCHS=30 N_TRAIN=20000 python3 src/train_and_log.py
```

It expects a cached CIFAR-10 npz at `$CIFAR_NPZ_DIR/cifar10n.npz` with fields
`X (50000,32,32,3) uint8`, `clean` (clean training labels), `Xte`, `yte` (the standard
10k test set), i.e. CIFAR-10 images with the CIFAR-10N release's clean label vector.
eps=0.2 was training-unstable in this compact model and is excluded from the paper;
`analyze.py` filters to eps in {0, 0.05, 0.1} (`EPS_KEEP`).

## Citation

Krishna Harish, "Label Smoothing Trades Away Conformal Set Efficiency at Matched
Accuracy," submitted to IEEE FMLDS 2026.
