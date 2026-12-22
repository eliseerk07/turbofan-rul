# Jet engine failure prediction (turbofan RUL)

Predicting how many cycles a jet engine has left before it fails, from its sensor readings. Built on NASA's C-MAPSS turbofan degradation data (subset FD001: 100 training engines run to failure, 100 unseen test engines).

![Sensor trends](results/figures/sensor_trends.png)

## Approach

1. **Target.** For each training row, Remaining Useful Life (RUL) = last cycle of that engine − current cycle, capped at 125 cycles. Early in life an engine is simply "healthy", so the cap stops the model chasing noise.
2. **Cleaning.** 7 sensors that barely change in FD001 are dropped (s1, s5, s6, s10, s16, s18, s19), decided on training data only.
3. **Features.** For the 14 remaining sensors: rolling mean and standard deviation over the last 5 and 10 cycles, and the slope over the last 10 cycles. All computed per engine using only past cycles (85 features in total).
4. **Validation.** 5-fold cross-validation split by engine, so no engine appears in both training and validation.
5. **Models.** A mean baseline, ridge regression, a random forest and gradient boosting, all compared on the same folds.
6. **Final test.** The best cross-validation model is retrained on all 100 training engines and scored at the last recorded cycle of each of the 100 test engines, against NASA's true RUL values.

## Results

<!-- RESULTS:START -->
| Model | CV RMSE (cycles) |
|---|---|
| Baseline (mean RUL) | 41.67 ± 0.00 |
| Ridge regression | 19.53 ± 1.17 |
| Random forest | 16.16 ± 0.59 |
| Gradient boosting | 16.17 ± 0.60 |

**Final test (Random forest, 100 unseen engines):**

| Metric | Value |
|---|---|
| RMSE vs true RUL | 18.27 cycles |
| RMSE vs true RUL capped at 125 | 17.09 cycles |
| NASA score (lower is better) | 591 |
| Mean error (predicted - true) | -0.36 cycles |
<!-- RESULTS:END -->

The RMSE "capped" row compares against true RUL clipped at 125, which is how many papers report FD001. Both are shown so the comparison is honest.

| Predicted vs true | Error vs true RUL |
|---|---|
| ![](results/figures/pred_vs_true.png) | ![](results/figures/error_vs_true.png) |

![Feature importance](results/figures/feature_importance.png)

**What the results show**

- Every learned model beats the baseline by a wide margin, and the tree models beat ridge regression, which suggests the link between sensors and wear isn't linear.
- Predictions are most accurate close to failure, which is when they matter most. Engines with lots of life left are harder, partly because of the 125-cycle cap.
- The average error is close to zero, so the model isn't systematically early or late.
- The cycle count is the strongest single input, followed by smoothed readings of sensors s4, s9, s11 and s15.

## Limitations

- C-MAPSS is simulated data, not real engines.
- FD001 has one operating condition and one fault mode. The harder subsets (FD002–FD004) mix conditions and would need per-condition normalisation.
- The 125-cycle cap is a modelling choice: the model can't predict more than 125 cycles left.
- Cross-validation scores every row of each validation engine; the test score uses one row per engine, so the two numbers aren't directly comparable.

## Run it

```bash
pip install -r requirements.txt
# put train_FD001.txt, test_FD001.txt and RUL_FD001.txt in data/raw/ (see data/README.md)
python -m src.train      # cross-validation, about 2 minutes on a laptop
python -m src.evaluate   # final test, figures and this README's results table
pytest                   # checks for leakage and correct targets
```

## Project layout

```
src/config.py     settings: paths, RUL cap, windows, seed
src/data.py       loading files, building the RUL target
src/features.py   dropping flat sensors, rolling features
src/models.py     the four models
src/metrics.py    RMSE and the NASA score
src/train.py      cross-validation by engine
src/evaluate.py   final test, figures, results table
tests/            pytest checks
notebooks/        first data exploration
```

Data: A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008, NASA Ames Prognostics Data Repository.
