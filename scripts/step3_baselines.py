# =============================================================================
# STEP 3 - Baselines: what does a lazy forecast score?
# =============================================================================
# A model only means something if we know what a no-effort guess achieves. Three naive forecasters
# are scored on exactly the same test days the LSTM/GRU will face. No learning is involved.
#
# Needs  : `data`, `FOLDS`, `loads_kw`, `CATS`, `N_OUT`, `offs_out` from step 2b.
# Output : `BASELINES`, `score()` (reused for the models in step 5), `true_test` (the real kW answers
#          for every fold's test days), `preds` (every baseline's forecast), and the table `res`.
# =============================================================================
import numpy as np
import pandas as pd

# Needs from step 2b: data, FOLDS, loads_kw, CATS, N_OUT, offs_out
WEEK = 7 * 96            # 672 bins = one week back

# ---- 1. The three baseline forecasters (all in kW) ---------------------------------
# t = array of forecast origins (position of the first bin to predict). Each returns (n, 96, 3):
# n test days x 96 bins x 3 loads.
def persistence(t):
    """Repeat the last value we saw, for all 96 bins."""
    # loads_kw[t - 1] is the last bin BEFORE the forecast starts; repeat it 96 times.
    return np.repeat(loads_kw[t - 1][:, None, :], N_OUT, axis=1)

def daily_naive(t):
    """Tomorrow = today: repeat the last 96 bins."""
    # The 96 bins just before the origin are "yesterday". Their positions are t-96 ... t-1.
    return loads_kw[t[:, None] + np.arange(-N_OUT, 0)]

def weekly_naive(t):
    """Tomorrow = same day last week. Can be NaN if that week had a gap, or fall before the data starts."""
    # Positions of the same 96 bins one week earlier.
    pos_ = t[:, None] + np.arange(-WEEK, -WEEK + N_OUT)
    out = np.full((len(t), N_OUT, 3), np.nan)         # start with NaN everywhere
    ok = (pos_ >= 0).all(axis=1)                      # skip origins whose "last week" is before Jan 1
    out[ok] = loads_kw[pos_[ok]]
    return out

BASELINES = {'persistence': persistence, 'daily_naive': daily_naive, 'weekly_naive': weekly_naive}

# ---- 2. Scoring (reused for the models in step 5) ------------------------------------
def score(pred_kw, true_kw):
    """RMSE and MAE in kW for each load and for the total; MAPE on the total only
    (a single load such as elastic can sit at 0 kW, which makes % error meaningless)."""
    out = {}
    for i, c in enumerate(CATS):
        e = pred_kw[..., i] - true_kw[..., i]                    # forecast error of this load, in kW
        # RMSE punishes big misses more (square, average, square root); MAE is the plain average miss.
        out[f'RMSE_{c}'], out[f'MAE_{c}'] = np.sqrt(np.mean(e**2)), np.mean(np.abs(e))
    # "Total" = sum of the three loads, forecast and actual.
    p, y = pred_kw.sum(axis=2), true_kw.sum(axis=2)
    out['RMSE_total'], out['MAE_total'] = np.sqrt(np.mean((p - y)**2)), np.mean(np.abs(p - y))
    # MAPE = average of |error| / actual, in percent. Safe here because total load is never near 0.
    out['MAPE_total_%'] = 100 * np.mean(np.abs(p - y) / y)
    return out

# ---- 3. Run every baseline on every fold's test window ------------------------------------
# The real kW answers for every test day, per fold: shape (14 days, 96, 3).
true_test = {n: loads_kw[d['t_test'][:, None] + offs_out] for n, d in data.items()}   # real kW answers
# Each baseline's forecast for every fold's test days.
preds = {n: {b: f(data[n]['t_test']) for b, f in BASELINES.items()} for n in data}

rows = []
for n in data:
    # Weekly-naive can be unavailable for a day (its week-ago data had a gap). To compare fairly, score
    # all three baselines only on days where ALL of them exist.
    usable = ~np.isnan(preds[n]['weekly_naive']).any(axis=(1, 2))      # days where all three baselines can be scored
    for b in BASELINES:
        r = score(preds[n][b][usable], true_test[n][usable])
        rows.append(dict(fold=n, baseline=b, days=int(usable.sum()), **r))
res = pd.DataFrame(rows)

# ---- 4. Report -------------------------------------------------------------------------------------
show = ['fold', 'baseline', 'days', 'RMSE_total', 'MAE_total', 'MAPE_total_%']
print(res[show].round(2).to_string(index=False))
print("\nAverage over folds:")
print(res.groupby('baseline')[['RMSE_total', 'MAE_total', 'MAPE_total_%']].mean().round(2).to_string())
print("\nPer-load MAE (kW), average over folds:")
print(res.groupby('baseline')[[f'MAE_{c}' for c in CATS]].mean().round(2).to_string())
