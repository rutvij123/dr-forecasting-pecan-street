# =============================================================================
# STEP 2b - Turn the community curve into training examples for the LSTM/GRU
# =============================================================================
# Input : `community` from step 2a (35,040 bins x [shiftable, elastic, inelastic, total]) and `CATS`.
# Output: `data[fold]` for four seasonal folds. Each holds, for train / val / test:
#           X_*  (n, 384, 6)  the QUESTION: 4 days of history, 6 features per 15-minute bin
#           y_*  (n,  96, 3)  the ANSWER:   the next day, the 3 loads (scaled 0..1)
#           t_*  the position in `community` where each forecast starts
#         plus `lo`/`hi` (the scaling min/max, needed to turn forecasts back into kW).
#         `to_kw(y_scaled, fold)` converts scaled values back to kW.
#
# How a fold is cut (spring as the example):
#   Jan 1 ........... Mar 18 | Mar 18 ...... Apr 1 | Apr 1 ........ Apr 15
#        TRAIN (study)       |   VALIDATION         |   TEST (the exam)
# A "window" is one example: 4 days of history followed by 1 day to predict.
# =============================================================================
import numpy as np
import pandas as pd

# ---- 1. Settings ------------------------------------------------------------
N_IN, N_OUT  = 384, 96     # 4 days of history in, 1 day (96 x 15 min) out
TRAIN_STRIDE = 4           # a window every 4 steps = hourly origins (more training samples; the test uses midnight only)
TZ = 'America/Chicago'

# Walk-forward folds. Each fold trains on everything BEFORE val_start, validates on the 14 days
# before the test period (to decide when to stop training), then tests on 14 days it never saw.
# Summer was moved to mid-August because of the July data gaps.
FOLDS = {
    'spring': dict(val_start='2018-03-18', test_start='2018-04-01', test_end='2018-04-15'),
    'summer': dict(val_start='2018-07-29', test_start='2018-08-12', test_end='2018-08-26'),
    'fall':   dict(val_start='2018-09-17', test_start='2018-10-01', test_end='2018-10-15'),
    'winter': dict(val_start='2018-12-01', test_start='2018-12-15', test_end='2018-12-29'),
}

# ---- 2. Arrays from the community curve ------------------------------------------
idx = community.index                                       # local time, 35,040 bins
T = len(idx)
# Plain NumPy array of the three loads, shape (T, 3). NaN stays NaN where a bin is missing.
loads_kw = community[CATS].to_numpy(dtype='float64')        # (T, 3) kW, NaN where missing
# One True/False per bin: True only if ALL THREE loads are present (not a missing bin).
step_ok = ~np.isnan(loads_kw).any(axis=1)                   # is this bin fully valid?

# Time-of-day features. The model only sees numbers, so we tell it what the clock says.
# hour = hour of day as a decimal, e.g. 18:45 -> 18.75.
hour = np.asarray(idx.hour) + np.asarray(idx.minute) / 60
# sin and cos place the time on a circle: 23:45 and 00:00 end up next to each other, which a plain
# 0..23.75 number would not do. We need BOTH, because sin alone is the same for two times of day.
time_feats = np.column_stack([np.sin(2*np.pi*hour/24),      # hour of day as a circle, so 23:45 is "near" 00:00
                              np.cos(2*np.pi*hour/24),
                              (np.asarray(idx.dayofweek) >= 5).astype(float)])   # 1 on Sat/Sun

# Prefix-sum trick for "does this window contain a missing bin?":
#   bad_cs[k] = how many bad bins there are among the first k bins.
# So the number of bad bins in any stretch [a, b) is bad_cs[b] - bad_cs[a] - one subtraction,
# however long the window is. (The leading 0 makes bad_cs[0] = 0.)
bad_cs = np.concatenate([[0], np.cumsum(~step_ok)])         # running count of bad bins, to test any window in O(1)
def window_ok(t):
    """True if the whole window [t-N_IN, t+N_OUT) has no missing bin."""
    return (bad_cs[t + N_OUT] - bad_cs[t - N_IN]) == 0

def pos(date):
    # Position (row number) in the community index of local midnight on a given date.
    return idx.searchsorted(pd.Timestamp(date, tz=TZ))      # position of a local date in the index

def make_origins(lo, hi, midnight_only=False):
    """Forecast origins t (first predicted bin) whose 96-bin target lies inside [lo, hi) and whose window is gap-free."""
    # Every possible origin: the history needs N_IN bins before t, the answer needs N_OUT bins from t.
    t = np.arange(max(lo, N_IN), hi - N_OUT + 1)
    if midnight_only:
        # Test: one forecast per day, made at local midnight (hour 0, minute 0), as a real forecaster would.
        t = t[(np.asarray(idx[t].hour) == 0) & (np.asarray(idx[t].minute) == 0)]   # one forecast per day, at local midnight
    else:
        # Train / validation: one window every 4 bins = every hour. The window "slides" 1 hour at a time.
        t = t[t % TRAIN_STRIDE == 0]                         # on the hour
    return t[window_ok(t)]                                  # throw away windows that touch a data gap

# Offsets relative to the origin t: history = t-384 ... t-1, answer = t ... t+95.
offs_in, offs_out = np.arange(-N_IN, 0), np.arange(0, N_OUT)
def build(feats, scaled, t):
    # Fancy indexing: t[:, None] + offs gives, for every origin, the row numbers of its whole window,
    # so one line cuts out ALL windows at once. Result shapes: X (n, 384, 6), y (n, 96, 3).
    X = feats[t[:, None] + offs_in]                          # (n, 384, 6)
    y = scaled[t[:, None] + offs_out]                        # (n, 96, 3)
    return X.astype('float32'), y.astype('float32')          # float32: what TensorFlow expects, half the memory

# ---- 3. Build every fold ----------------------------------------------------------
data = {}
for name, f in FOLDS.items():
    # Row numbers where the validation and test periods start and end.
    v0, s0, s1 = pos(f['val_start']), pos(f['test_start']), pos(f['test_end'])
    # MinMax scaling to 0..1, using ONLY the training bins (everything before v0). Using validation or
    # test data here would leak future information into training.
    train_part = loads_kw[:v0]                               # scaler sees TRAINING bins only (no leakage)
    lo, hi = np.nanmin(train_part, axis=0), np.nanmax(train_part, axis=0)
    scaled = (loads_kw - lo) / (hi - lo)                     # each load scaled to 0..1 using its own training min/max
    # The 6 input features per bin: 3 scaled loads + 3 time features.
    feats = np.concatenate([scaled, time_feats], axis=1)     # 3 loads + 3 time features = 6 features

    # Origins for each period. Train and validation slide hourly; test uses one origin per local midnight.
    t_tr, t_va = make_origins(0, v0), make_origins(v0, s0)
    t_te = make_origins(s0, s1, midnight_only=True)
    d = dict(lo=lo, hi=hi, t_train=t_tr, t_val=t_va, t_test=t_te)
    d['X_train'], d['y_train'] = build(feats, scaled, t_tr)
    d['X_val'],   d['y_val']   = build(feats, scaled, t_va)
    d['X_test'],  d['y_test']  = build(feats, scaled, t_te)
    data[name] = d

def to_kw(y_scaled, name):
    """Scaled 0..1 values back to kW, using that fold's training min/max."""
    return y_scaled * (data[name]['hi'] - data[name]['lo']) + data[name]['lo']

# ---- 4. Checks and report -----------------------------------------------------------
# `assert` stops the run with an error if a condition is False, so a silent mistake cannot slip through.
rows = {}
for name, f in FOLDS.items():
    d = data[name]
    v0, s0, s1 = pos(f['val_start']), pos(f['test_start']), pos(f['test_end'])
    # 1. No missing values in any array the model will see.
    for k in ('X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test'):
        assert not np.isnan(d[k]).any(), f"{name}: NaN in {k}"
    # 2. No leakage: every answer day ends inside its own period (train < val < test).
    assert d['t_train'].max() + N_OUT <= v0 and d['t_val'].max() + N_OUT <= s0 and d['t_test'].max() + N_OUT <= s1   # targets never leak across periods
    # 3. Scaling round-trips: converting the scaled test answers back to kW gives the original kW values.
    assert np.allclose(to_kw(d['y_test'], name), loads_kw[d['t_test'][:, None] + offs_out], atol=1e-3)         # scaling round-trips to kW
    rows[name] = dict(train=len(d['t_train']), val=len(d['t_val']), test=len(d['t_test']),
                      X_train=str(d['X_train'].shape), y_train=str(d['y_train'].shape),
                      test_days=f"{f['test_start']} to {f['test_end']}")
print(pd.DataFrame(rows).T.to_string())
print("\nFeature order in X:", CATS + ['hour_sin', 'hour_cos', 'is_weekend'])
