# LEARN.md: understanding this project

This guide is for you, Elisee. Work through it before you put the project on your CV. The goal: you can explain every file and every number without looking.

Suggested order: read section 1, run the code, read section 2 next to the code, then do the exercises in section 5 without looking at the answers.

---

## 1. The big picture

**Problem.** Jet engines wear out. If you can predict how many flights (cycles) an engine has left, you can plan maintenance before it fails instead of after. This is called predictive maintenance, and the number we predict is the **Remaining Useful Life (RUL)**.

**Data.** NASA simulated 100 engines from healthy until failure (training set) and 100 other engines that stop at some random point before failure (test set). For each cycle we get 3 operating settings and 21 sensor readings (temperatures, pressures, speeds).

**What the pipeline does**

1. Load the files (`data.py`)
2. Work out the true RUL for every training row (`data.py`)
3. Drop sensors that never change (`features.py`)
4. Smooth the noisy sensors and measure their trends (`features.py`)
5. Compare 4 models fairly with cross-validation (`train.py`)
6. Retrain the best one and test it on the 100 unseen engines (`evaluate.py`)

**Your real results** (from `results/metrics.json`)

| Model | Cross-validation RMSE |
|---|---|
| Baseline (always predict the average) | 41.67 cycles |
| Ridge regression | 19.53 |
| Random forest | 16.16 |
| Gradient boosting | 16.17 |

Final test with the random forest: **RMSE 18.27 cycles** against the true RUL (17.09 if the true RUL is also capped at 125), NASA score 591, average error −0.36 cycles.

In plain words: on engines it has never seen, the model's guess of "cycles left" is typically off by about 18 cycles, and it's much more accurate when the engine is close to failure.

---

## 2. What each file does

| File | Job |
|---|---|
| `src/config.py` | All settings in one place: file paths, the RUL cap (125), rolling windows (5 and 10), the seed (42). Change an experiment here, not inside the code. |
| `src/data.py` | Reads the NASA text files and builds the RUL target. |
| `src/features.py` | Decides which sensors to keep, and builds rolling mean, rolling std and slope features. |
| `src/models.py` | Defines the 4 models. Each is a scikit-learn pipeline: scaler then model. |
| `src/metrics.py` | RMSE and the NASA score. |
| `src/pipeline.py` | One function that loads training data and builds features, shared by train and evaluate. |
| `src/train.py` | 5-fold cross-validation split by engine, writes the scores to `metrics.json`. |
| `src/evaluate.py` | Retrains the best model on all engines, predicts the test engines, makes the plots, fills the README table. |
| `tests/test_pipeline.py` | Automatic checks for the mistakes that would silently ruin the results. |

---

## 3. Walkthrough of the 5 most important pieces

### 3.1 The target: `add_rul` in `data.py`

```python
last_cycle = out.groupby("unit")["cycle"].transform("max")
out["rul"] = last_cycle - out["cycle"]
if cap is not None:
    out["rul"] = out["rul"].clip(upper=cap)
```

- `groupby("unit")` splits the table into one group per engine.
- `["cycle"].transform("max")` finds each engine's last cycle and writes it on **every row** of that engine. `transform` keeps the table the same length, unlike `.max()`, which would give one row per engine.
- `last_cycle - cycle`: engine 1 failed at cycle 192, so at cycle 1 it had 191 left, at cycle 192 it had 0.
- `.clip(upper=125)`: anything above 125 becomes 125.

**Why cap at 125?** Early in an engine's life the sensors look the same whether it has 300 or 180 cycles left. Asking the model to tell those apart is asking it to learn noise. With the cap, the model learns two things: "healthy" (125) and the countdown once wear starts showing. This is standard in C-MAPSS papers.

### 3.2 Rolling features: `build_features` in `features.py`

```python
g = out.groupby("unit", group_keys=False)
new_cols[f"{s}_mean{w}"] = g[s].transform(lambda x, w=w: x.rolling(w, min_periods=1).mean())
```

- Sensors are noisy (see the sensor trends plot). A rolling mean over the last 5 or 10 cycles smooths the noise so the trend shows.
- `.rolling(w)` looks at the current row and the `w − 1` rows **before** it, never after. That's why the features are fair: in real life you don't have tomorrow's readings.
- `min_periods=1` means the first rows still get a value (the mean of however many cycles exist so far) instead of being empty.
- Doing it inside `groupby("unit")` stops engine 1's last readings from being mixed into engine 2's first ones.
- Rolling std measures how jumpy a sensor is. The slope (next part) measures which way it's heading.

### 3.3 The slope: `_rolling_slope` in `features.py`

```python
cov = r(t * x) - r(t) * r(x)
var = r(t * t) - r(t) ** 2
return (cov / var.replace(0, np.nan)).fillna(0.0)
```

- The slope of the best straight line through points (t, x) is cov(t, x) / var(t). That's the formula behind `np.polyfit` for a line.
- `r(...)` is a rolling mean over the last 10 rows. Using the identities cov = mean(tx) − mean(t)·mean(x) and var = mean(t²) − mean(t)², we get the slope for every row at once, without a slow loop.
- On the very first row there's only one point, so var = 0. Dividing by zero would give infinity, so we turn 0 into NaN and then fill with 0.
- A test checks this: if a sensor equals the cycle number, its slope must be exactly 1.

### 3.4 Splitting by engine: `engine_folds` in `train.py`

```python
GroupKFold(n_splits=5).split(df, groups=df["unit"])
```

- Cross-validation trains on part of the data and scores on the rest, 5 times, so every engine gets scored once.
- `groups=df["unit"]` keeps all rows of one engine together. Without it, cycle 50 of engine 7 could be in training and cycle 51 in validation. They're almost identical, so the model would look much better than it really is. This mistake is called **data leakage**, and it's one of the most common in ML projects.
- A test checks that no engine is ever on both sides.

### 3.5 Final test and the NASA score: `evaluate.py` and `metrics.py`

```python
test = build_features(load_raw("test"), sensors)
last = last_cycle_rows(test)
y_pred = np.clip(model.predict(last[cols]), 0, None)
```

- Test engines stop before they fail. NASA tells us the true RUL **at their last recorded cycle** only, so we predict on that one row per engine.
- `np.clip(..., 0, None)` stops negative predictions (an engine can't have −3 cycles left).
- The `sensors` list comes from the training data. We never look at the test set to make choices.

```python
d = y_pred - y_true
np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
```

- RMSE treats early and late errors the same. In maintenance they aren't the same: saying "50 cycles left" when there are 40 means the engine could fail in service. The NASA score punishes late predictions (d > 0) more, because dividing by 10 grows faster than dividing by 13.

---

## 4. Design choices to be able to defend

| Choice | Why |
|---|---|
| Cap RUL at 125 | Early-life RUL isn't learnable from sensors; standard in the literature. |
| Drop flat sensors | They carry no information and only add noise. Decided on training data only. |
| Scaler inside the pipeline | During cross-validation the scaler only sees training folds, so nothing leaks. Trees don't need scaling, but ridge does. |
| Split by engine | Rows from the same engine are nearly identical; splitting by row would inflate scores. |
| Report RMSE two ways | Many papers compare against capped truth, which looks better. Showing both is honest. |
| Random forest chosen | Lowest CV RMSE (16.16), but gradient boosting (16.17) is effectively tied. Either is a fair choice; gradient boosting ran about 7 times faster in cross-validation (14 s vs 95 s). |
| Fixed seed (42) | Anyone who reruns the code gets the same numbers. |

**One thing to be ready for:** `cycle` is the most important feature. An interviewer may ask whether that's cheating. It isn't: the cycle count is known for a real engine. But it does mean the model partly learns "older engines have less life left", and sensor features do the rest. Shuffling `cycle` makes RMSE about 12 cycles worse, while the best sensor feature (s4 mean over 10 cycles) adds about 4.

---

## 5. Exercises (do these without looking)

1. Rewrite `add_rul` from memory in a new file. Test it on the toy data in `tests/`.
2. Change `RUL_CAP` to 100 and then 150 in `config.py`. Rerun both scripts. What happens to CV RMSE and test RMSE, and why?
3. Remove the slope features (comment out the line in `build_features` and `feature_columns`). Does performance change? What does that tell you?
4. Replace `GroupKFold` with a normal `KFold(shuffle=True)`. Write down the new CV RMSE. Explain why it's misleadingly good.
5. Run the project on FD002 (change `SUBSET`). It has 6 operating conditions. Explain why the results get worse, and suggest a fix (hint: normalise sensors per operating condition).
6. Add a plot showing the predicted RUL over the whole life of one test engine, cycle by cycle.

---

## 6. Interview questions and model answers

**1. Explain the project in 30 seconds.**
I built a model that predicts how many cycles a jet engine has left before failure, using NASA's simulated turbofan data. I engineered rolling features from 14 sensors, compared four models with cross-validation split by engine, and the best one predicts the remaining life of unseen engines with an RMSE of about 18 cycles, and much more accurately close to failure.

**2. What is RUL and how did you calculate it?**
Remaining Useful Life: cycles left before failure. Training engines run to failure, so for each row it's the engine's last cycle minus the current cycle, capped at 125.

**3. Why cap at 125?**
Early in life the sensors don't change, so the model can't tell 300 cycles left from 180. The cap turns that region into one "healthy" value and lets the model focus on the countdown. It's a common choice in C-MAPSS papers.

**4. What's data leakage, and how did you avoid it?**
When information the model wouldn't have in real life sneaks into training. I split cross-validation by engine so rows from the same engine never appear on both sides, used only past cycles for rolling features, and fitted the scaler inside the pipeline so it only sees training folds. There are tests for the first two.

**5. Why RMSE? Any other metric?**
RMSE is in the same unit as the target (cycles) and punishes big errors. I also report the NASA score, which punishes late predictions more than early ones, because predicting failure too late is the dangerous mistake.

**6. Why did tree models beat ridge regression?**
Wear doesn't change the sensors in a straight line: they're flat for a long time and then change faster near failure. Trees can model that bend; a linear model can't without extra features.

**7. Why is the test RMSE (18.3) higher than the CV RMSE (16.2)?**
They measure different things. CV scores every row of each validation engine, including lots of easy "healthy" rows. The test scores one row per engine, often in the middle of its life, where it's hardest. The test truth also isn't capped, so engines with more than 125 cycles left add error the model can't avoid.

**8. Which features matter most?**
The cycle count, then smoothed readings from sensors s4, s9, s11 and s15. I measured this with permutation importance: shuffle one feature and see how much RMSE gets worse.

**9. Is using `cycle` as a feature cheating?**
No, an operator knows how many cycles an engine has done. But I checked how much the model relies on it, and the sensor features still add a lot on top.

**10. What would you do next?**
Try a 1D-CNN or LSTM on windows of the last 30 cycles, move to FD002–FD004 with per-condition normalisation, and serve the model as an API.

**11. What are the limits of this project?**
Simulated data, one operating condition and one fault type, and the 125 cap means it can't predict long lives. Real engine data is messier and has missing values.

**12. What did you learn?**
How easy it is to fool yourself with leakage, why you need a dumb baseline to compare against, and that a well-chosen target (the cap) can matter as much as the model.

---

## 7. CV bullets (only use once you can answer section 6)

- Built a jet engine remaining-life model on NASA C-MAPSS data (100 engines, 20,631 recorded cycles), engineering 85 rolling features from 14 sensors and comparing four models with engine-grouped cross-validation.
- Random forest predicted the remaining life of 100 unseen engines with an RMSE of 18.3 cycles, against 41.7 for a baseline, with leakage and target checks covered by automated tests.
