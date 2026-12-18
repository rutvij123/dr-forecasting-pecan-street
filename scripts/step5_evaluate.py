# =============================================================================
# STEP 5 - Evaluation: do the LSTM/GRU models beat the baselines?
# =============================================================================
# This is "the exam". Every method (3 baselines + the LSTM and GRU ensembles) is scored on the SAME
# 56 unseen test days (14 per season), in kW, using `score()` from step 3.
#
# An ENSEMBLE here = the average of the 3 seeds' forecasts for one architecture. Averaging several
# trained copies smooths out the luck of any single run.
#
# Needs  : `data`, `FOLDS`, `CATS`, `true_test`, `preds`, `score` (step 3), `model_preds`, `ARCHS`,
#          `SEEDS` (step 4).
# Output : the tables below, `res5` (every score), `methods` (every forecast), and two plots.
# =============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Needs from steps 2b, 3, 4: data, FOLDS, CATS, true_test, preds, score, model_preds, ARCHS, SEEDS

# ---- 1. Score everything on the same test days --------------------------------------------------
methods, daily_mae = {}, {}              # methods[(fold, name)] = forecast in kW, shape (days, 96, 3)
for fold in FOLDS:
    # Same day filter as step 3, so baselines and models are compared on identical days.
    usable = ~np.isnan(preds[fold]['weekly_naive']).any(axis=(1, 2))      # same days as the baselines in step 3
    true = true_test[fold][usable]
    for b in ('persistence', 'daily_naive', 'weekly_naive'):
        methods[(fold, b)] = preds[fold][b][usable]
    for arch in ARCHS:
        # Stack the seeds' forecasts into (seeds, days, 96, 3) and average over the seeds axis.
        runs = np.stack([model_preds[(fold, arch, s)][usable] for s in SEEDS])   # (seeds, days, 96, 3)
        methods[(fold, f'{arch}_ensemble')] = runs.mean(axis=0)                 # average of the seeds' forecasts

rows = []
for (fold, name), p in methods.items():
    true = true_test[fold][~np.isnan(preds[fold]['weekly_naive']).any(axis=(1, 2))]
    rows.append(dict(fold=fold, method=name, days=len(p), **score(p, true)))
res5 = pd.DataFrame(rows)
order = ['persistence', 'weekly_naive', 'daily_naive'] + [f'{a}_ensemble' for a in ARCHS]   # display order

# ---- 2. Report -------------------------------------------------------------------------------------------
# Average over the 4 folds (one fold alone has only 14 test days, so one odd day can swing it).
avg = res5.groupby('method')[['RMSE_total', 'MAE_total', 'MAPE_total_%']].mean().loc[order]
best_rmse = avg.loc['daily_naive', 'RMSE_total']
# Skill = how much lower the error is than the best baseline (daily-naive). Positive = better.
avg['skill_vs_daily_naive_%'] = 100 * (1 - avg['RMSE_total'] / best_rmse)       # positive = better than daily-naive
print("Average over folds (total load):")
print(avg.round(2).to_string())

print("\nBy fold, RMSE_total (kW):")
print(res5.pivot(index='fold', columns='method', values='RMSE_total')[order].loc[list(FOLDS)].round(2).to_string())

print("\nPer-load MAE (kW), average over folds:")
print(res5.groupby('method')[[f'MAE_{c}' for c in CATS]].mean().loc[order].round(2).to_string())

# Day by day: on how many test days does each model beat daily-naive (lower MAE on the total)?
# This is more honest than an average alone: it shows whether the gain is consistent.
def day_mae(fold, name):
    true = true_test[fold][~np.isnan(preds[fold]['weekly_naive']).any(axis=(1, 2))]
    # MAE of the TOTAL load for each test day separately: shape (days,)
    return np.abs(methods[(fold, name)].sum(2) - true.sum(2)).mean(axis=1)
print("\nTest days where the model beats daily-naive (lower MAE on total load):")
for arch in ARCHS:
    name = f'{arch}_ensemble'
    wins = sum((day_mae(f, name) < day_mae(f, 'daily_naive')).sum() for f in FOLDS)
    total = sum(len(methods[(f, name)]) for f in FOLDS)
    print(f"  {name}: {wins} of {total} days")

# ---- 3. Plots ----------------------------------------------------------------------------------------------------
# Plot 1: average RMSE per method (lower is better).
fig, ax = plt.subplots(figsize=(7, 4))
avg['RMSE_total'].plot.bar(ax=ax, color=['#999', '#999', '#17706E'] + ['#E0A030'] * len(ARCHS))
ax.set_ylabel('RMSE of total load (kW), avg over folds'); ax.set_xlabel(''); plt.xticks(rotation=20)
plt.tight_layout(); plt.show()

# Plot 2: one test day per season, actual vs forecasts. We deliberately pick the MEDIAN day (by model
# error) rather than the best-looking one, so the picture is not cherry-picked.
fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
for ax, fold in zip(axes.ravel(), FOLDS):
    true = true_test[fold][~np.isnan(preds[fold]['weekly_naive']).any(axis=(1, 2))].sum(2)
    day = int(np.argsort(day_mae(fold, f'{ARCHS[0]}_ensemble'))[len(true) // 2])   # the MEDIAN day, not the best-looking one
    hrs = np.arange(96) / 4                                  # x axis: hours after local midnight
    ax.plot(hrs, true[day], 'k', lw=2, label='actual')
    ax.plot(hrs, methods[(fold, 'daily_naive')].sum(2)[day], '--', color='#999', label='daily_naive')
    for arch, c in zip(ARCHS, ['#17706E', '#E0A030']):
        ax.plot(hrs, methods[(fold, f'{arch}_ensemble')].sum(2)[day], color=c, label=f'{arch} ensemble')
    ax.set_title(f'{fold}: a median test day'); ax.set_ylabel('total kW')
axes[1, 0].set_xlabel('hour after local midnight'); axes[1, 1].set_xlabel('hour after local midnight')
axes[0, 0].legend(); plt.tight_layout(); plt.show()
