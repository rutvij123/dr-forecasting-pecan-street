# =============================================================================
# STEP 6 - Demand-response (DR) simulation: what is the forecast FOR?
# =============================================================================
# A load aggregator forecasts tomorrow, then pays homes to move some use out of the expensive evening
# peak. We simulate that on the 56 test days and measure the effect on the REAL load.
#
# The rules of the simulation (see the README for the picture):
#   1. PLAN on the forecast: ask homes to move shiftable load (and switch off elastic load) during 4-8 pm.
#   2. REALITY: in each peak bin, what really moves = participation x min(forecast, actual).
#      You can only move what was both requested AND really running.
#   3. Moved energy is spread evenly over the cheap hours (10 pm - 6 am) and is conserved. Elastic load
#      that is switched off is simply saved.
#   4. SCORE on the actual load: peak reduction, share of the request that was delivered, customer saving.
# It runs this for four forecasts: a PERFECT one (the ceiling), daily-naive, and the LSTM and GRU ensembles,
# so we can see how much forecast quality matters.
#
# Needs  : `FOLDS`, `CATS`, `N_OUT`, `SEEDS`, `ARCHS`, `true_test`, `preds` (step 3), `model_preds` (step 4).
# Output : `res6` (results table), `after_curves` (the load curve after DR), and two plots.
# =============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Needs from earlier steps: FOLDS, CATS, N_OUT, SEEDS, ARCHS, true_test (step 3), preds (step 3), model_preds (step 4)

# ---- 1. Assumptions (illustrative, change freely) ---------------------------------------------------
# None of these come from a real Austin tariff: they are plausible numbers, so dollar results should
# be read as comparisons between scenarios, not as real bills.
PEAK_HOURS    = (16, 20)                      # peak window: 4 pm to 8 pm
OFFPEAK_HOURS = (22, 6)                       # cheap hours: 10 pm to 6 am
RATES         = dict(off=0.08, mid=0.12, peak=0.25)    # $/kWh time-of-use tariff
INCENTIVE     = 0.10                          # $/kWh paid for each kWh actually moved or cut
PARTICIPATION = [0.25, 0.50, 1.00]            # share of shiftable/elastic load that really responds
ELASTIC_CURTAIL = True                        # also switch off elastic load in the peak (not moved, just saved)
DT, N_HOMES   = 0.25, 25                      # hours per bin, homes in the community

# Boolean masks over the 96 bins of a day: which bins are peak, which are cheap overnight hours.
hrs     = np.arange(N_OUT) / 4                                  # 0.00, 0.25, ... 23.75 (hours after local midnight)
is_peak = (hrs >= PEAK_HOURS[0]) & (hrs < PEAK_HOURS[1])
is_off  = (hrs >= OFFPEAK_HOURS[0]) | (hrs < OFFPEAK_HOURS[1])     # "or" because the window wraps past midnight
# The tariff for each of the 96 bins, in $/kWh.
rate    = np.where(is_peak, RATES['peak'], np.where(is_off, RATES['off'], RATES['mid']))   # $/kWh for each of the 96 bins
si, ei  = CATS.index('shiftable'), CATS.index('elastic')       # column numbers of those two loads

# ---- 2. Real loads and the forecasts that DR is planned on, stacked over all 56 test days -------------
A = np.concatenate([true_test[f] for f in FOLDS])               # (days, 96, 3) real kW
day_fold = np.concatenate([[f] * len(true_test[f]) for f in FOLDS])   # which season each day belongs to
def ens(fold, arch): return np.mean([model_preds[(fold, arch, s)] for s in SEEDS], axis=0)   # average of the 3 seeds
# The forecasts DR can be planned on. 'perfect_forecast' = the real load itself: the best case.
sources = {'perfect_forecast': A,
           'daily_naive': np.concatenate([preds[f]['daily_naive'] for f in FOLDS])}
for a in ARCHS:
    sources[f'{a}_ensemble'] = np.concatenate([ens(f, a) for f in FOLDS])

# ---- 3. The DR program on one set of days ---------------------------------------------------------------
def run_dr(F, p):
    """Plan on forecast F, apply to the real loads A. In each peak bin the amount that really moves is
    p * min(forecast, actual): you can only move what you asked for AND what was really running."""
    moved = p * np.minimum(F[..., si], A[..., si]) * is_peak                         # shiftable kW taken out of the peak
    cut   = p * np.minimum(F[..., ei], A[..., ei]) * is_peak if ELASTIC_CURTAIL else np.zeros_like(moved)
    # What the plan REQUESTED (used for the "delivery rate": delivered / requested).
    asked = p * (F[..., si] + (F[..., ei] if ELASTIC_CURTAIL else 0)) * is_peak      # what the plan requested
    before = A.sum(axis=2)                                                           # real total load per bin, no DR
    after  = before - moved - cut                                                    # take it out of the peak ...
    # ... and put the moved energy into the cheap hours: total moved kW is divided equally among the
    # overnight bins, so the kWh moved equals the kWh added.
    after  = after + is_off * (moved.sum(axis=1, keepdims=True) / is_off.sum())      # ... and put the moved energy into the cheap hours
    # check: moved energy is conserved, only the elastic cut disappears
    assert np.allclose(before.sum(1) - after.sum(1), cut.sum(1), atol=1e-6)
    delivered_kwh = (moved + cut).sum(1) * DT                                        # kW x hours = kWh
    # Electricity bill of the whole community for the day, before and after, at the time-of-use rates.
    bill_b, bill_a = (before * rate * DT).sum(1), (after * rate * DT).sum(1)
    out = dict(peak_before_kW=before.max(1), peak_after_kW=after.max(1),
               range_before_kW=before.max(1) - before.min(1), range_after_kW=after.max(1) - after.min(1),
               delivered_kWh=delivered_kwh, asked_kWh=asked.sum(1) * DT,
               incentive_paid=INCENTIVE * delivered_kwh,
               customer_saving=bill_b - bill_a + INCENTIVE * delivered_kwh)           # cheaper bill + incentive received
    return out, after

# Run every forecast source at every participation level and collect one row of results for each.
rows, after_curves = [], {}
for name, F in sources.items():
    for p in PARTICIPATION:
        d, after = run_dr(F, p)
        after_curves[(name, p)] = after
        rows.append(dict(forecast=name, participation=p,
                         peak_before_kW=d['peak_before_kW'].mean(), peak_after_kW=d['peak_after_kW'].mean(),
                         # % reduction of the daily peak, computed over all 56 days
                         peak_cut_pct=100 * (1 - d['peak_after_kW'].sum() / d['peak_before_kW'].sum()),
                         range_cut_pct=100 * (1 - d['range_after_kW'].sum() / d['range_before_kW'].sum()),
                         # share of the requested load that was really there to move
                         delivery_pct=100 * d['delivered_kWh'].sum() / d['asked_kWh'].sum(),
                         kWh_moved_per_day=d['delivered_kWh'].mean(),
                         saving_per_home_per_day=d['customer_saving'].mean() / N_HOMES,
                         incentive_per_day=d['incentive_paid'].mean()))
res6 = pd.DataFrame(rows)

# ---- 4. Report -------------------------------------------------------------------------------------------------
print(f"Peak window {PEAK_HOURS[0]}:00-{PEAK_HOURS[1]}:00, cheap hours {OFFPEAK_HOURS[0]}:00-{OFFPEAK_HOURS[1]}:00, "
      f"rates {RATES} $/kWh, incentive {INCENTIVE} $/kWh, {len(A)} test days\n")
print("Peak-load reduction (% of the daily peak), by forecast used and participation:")
print(res6.pivot(index='forecast', columns='participation', values='peak_cut_pct').round(1).to_string())
print("\nShare of the requested load that was really delivered (%):")
print(res6.pivot(index='forecast', columns='participation', values='delivery_pct').round(1).to_string())
print("\nFull table:")
print(res6.round(3).to_string(index=False))

# ---- 5. Plots -------------------------------------------------------------------------------------------------------
# Plot 1: peak reduction for every forecast and participation level.
fig, ax = plt.subplots(figsize=(8, 4))
res6.pivot(index='forecast', columns='participation', values='peak_cut_pct').plot.bar(ax=ax)
ax.set_ylabel('peak reduction (%)'); ax.set_xlabel(''); plt.xticks(rotation=15); plt.tight_layout(); plt.show()

# Plot 2: one day per season, before and after DR (GRU/LSTM forecast, 50% participation).
main = [a for a in ARCHS][0] + '_ensemble'
fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
for ax, fold in zip(axes.ravel(), FOLDS):
    ix = np.where(day_fold == fold)[0]                                          # the days of this season
    d = ix[np.argsort(A[ix].sum(2).max(1))[len(ix) // 2]]                       # the day with the median peak
    ax.plot(hrs, A[d].sum(1), 'k', lw=2, label='actual (no DR)')
    ax.plot(hrs, after_curves[(main, 0.5)][d], color='#17706E', label='with DR (50% participation)')
    ax.axvspan(*PEAK_HOURS, color='#E0A030', alpha=0.15)                        # shade the peak window
    ax.set_title(f'{fold}: median-peak day'); ax.set_ylabel('total kW')
axes[1, 0].set_xlabel('hour after local midnight'); axes[1, 1].set_xlabel('hour after local midnight')
axes[0, 0].legend(); plt.tight_layout(); plt.show()
