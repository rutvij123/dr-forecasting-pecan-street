# Demand-response forecasting on a year of Pecan Street data

LSTM and GRU forecasting of next-day community electricity load, and a demand-response (DR) simulation
built on those forecasts. It is a rebuild of an IIT Guwahati BTP (phase II, Jan to Apr 2021) on the full
real [Pecan Street Dataport](https://www.pecanstreet.org/dataport/) 1-minute data: **25 Austin homes, all
of 2018, 13.1 million rows** (the original used 7 homes and one month).

![Pipeline](docs/figures/pipeline.png)

## Results at a glance

- **Forecasting:** LSTM and GRU cut next-day RMSE on the total load by **14%** against the best naive
  baseline (6.7 kW versus 7.8 kW for "repeat yesterday"), averaged over four seasonal folds and
  56 unseen test days. They beat the baseline on 38 (LSTM) and 40 (GRU) of the 56 days.
- **Demand response:** moving shiftable load out of 4 to 8 pm lowers the daily peak by 1.9%, 3.5% and
  5.8% at 25%, 50% and 100% participation, planned on the GRU forecast. A perfect forecast would give
  2.6%, 4.6% and 6.7%.
- **LSTM and GRU are indistinguishable** within the noise of the test set.

| Method (average over 4 folds, total load) | RMSE (kW) | MAE (kW) | MAPE | RMSE vs daily-naive |
| --- | --- | --- | --- | --- |
| GRU (3-seed average) | 6.68 | 5.18 | 24.8% | 14.2% lower |
| LSTM (3-seed average) | 6.69 | 5.19 | 25.0% | 14.2% lower |
| Daily-naive (repeat yesterday) | 7.79 | 5.76 | 25.3% | reference |
| Weekly-naive (same day last week) | 10.47 | 8.06 | 34.5% | 34.4% higher |
| Persistence (repeat last value) | 12.91 | 10.61 | 43.6% | 65.7% higher |

| Daily peak reduction | 25% join | 50% join | 100% join | Requested load really delivered |
| --- | --- | --- | --- | --- |
| Perfect forecast (ceiling) | 2.6% | 4.6% | 6.7% | 100% |
| GRU ensemble | 1.9% | 3.5% | 5.8% | 73.7% |
| LSTM ensemble | 1.9% | 3.5% | 5.8% | 73.7% |
| Daily-naive | 1.7% | 3.1% | 5.6% | 68.9% |

![RMSE by method](docs/figures/results_rmse_by_method.png)

![Forecast versus actual on a median test day per season](docs/figures/forecast_vs_actual_median_days.png)

The models predict the typical shape of a day, not individual spikes. They are weakest in spring, the fold
with the least training data and no weather input.

## How it works

### Data and cleaning (steps 1 and 2a)

Every circuit is assigned to one of three loads: **shiftable** (can be moved, e.g. EV charging; 11.7% of
the load), **elastic** (can be reduced; 5.7%) and **inelastic** (must run; 82.6%). Minutes are averaged
into 15-minute bins and the 25 homes are summed into one community curve of 35,040 bins (96.1% valid).
592 sensor glitches (a single circuit above 20 kW) are zeroed and gaps of up to 1 hour are interpolated.
Timestamps are kept in UTC and converted to America/Chicago for the time-of-day features.

### Windows and folds (step 2b)

Each training example is **4 days of history (384 bins x 6 features) and the next day (96 bins x 3 loads)**.
The six features are the three scaled loads, hour of day as a sine/cosine pair, and a weekend flag.

![Sliding window](docs/figures/sliding_window.png)

Four walk-forward folds, one per season. Each trains only on data before its validation period and is
tested on 14 days it never saw. Scaling uses the training data only, and no answer day crosses into
another period.

![Folds](docs/figures/folds.png)

### Models and baselines (steps 3 and 4)

Three naive baselines (persistence, daily-naive, weekly-naive) set the bar. The models are a single
LSTM or GRU layer (64 units) followed by a dense layer that outputs the whole next day at once, trained
with Adam, early stopping on the validation period, and 3 seeds per setting (24 runs). The test forecast
is the average of the 3 seeds.

### Demand-response simulation (step 6)

The aggregator plans on the **forecast** and is scored on the **actual** load. In each peak bin
(4 to 8 pm) the load that really moves is `participation x min(forecast, actual)`: only load that was both
requested and really running can be moved. Moved energy is spread over the cheap hours (10 pm to 6 am),
and switched-off elastic load is saved.

![DR schematic](docs/figures/dr_schematic.png)

![DR before and after](docs/figures/dr_before_after.png)

*One median-peak test day per season, actual load versus the load after DR (LSTM-ensemble forecast, 50% participation). The shaded band is the 4 to 8 pm peak window.*

The tariff ($0.08 off-peak, $0.12 mid, $0.25 peak per kWh) and the $0.10/kWh incentive are **illustrative
assumptions**, not a real Austin tariff, so dollar figures only compare scenarios with each other. At 50%
participation with the GRU forecast the net customer saving is about $0.13 per home per day.

![Peak reduction](docs/figures/dr_peak_reduction.png)

## What changed from the original thesis

| Original | This version |
| --- | --- |
| 7 homes, 1 month | 25 homes, a full year |
| Trained on 27 days, tested on 1 day (Feb 28) | 4 seasonal walk-forward folds, 56 test days |
| No baseline | Three naive baselines on the same days |
| GRU row with MAE (12.2) above RMSE (3.1), MAPE 1.914% | Metrics in kW from one scoring function; MAPE reported on the total only |
| Cost table where "new cost" is exactly 10 x the original load for every home | Costs computed from the shifted load and the time-of-use rates, plus the incentive |

The 1.914% MAPE of the original is not reproducible: on this data even the best model is near 25% MAPE.

## Limitations

- One year, 25 homes, 56 test days: differences of a few percent (such as LSTM against GRU) are within noise.
- No weather input, which is the most likely missing signal, especially in spring.
- The spring fold trains on 1,160 windows against 6,898 for winter.
- Each model forecast averages 3 seeds, so it is slightly better than a single trained model.
- The DR tariff, incentive, participation levels and fixed peak window are assumptions. Some days peak
  after 8 pm, where this program cannot reduce the peak.
- Moved load goes into the 10 pm to 6 am window of the same day, so part of it runs earlier, not later.

## Repository layout

```
notebooks/dr_forecasting_colab.ipynb   the full pipeline, top to bottom, with outputs
scripts/step1_extract.py ...           the same code as commented scripts, one per step
scripts/step6_demand_response.py
docs/figures/                          diagrams and result charts used above
docs/make_diagrams.py                  regenerates the schematic diagrams (needs matplotlib)
requirements.txt
```

## Running it

1. Get the Pecan Street 1-minute Austin data (see below) and put the CSV in Google Drive.
2. Open `notebooks/dr_forecasting_colab.ipynb` in Google Colab with a **GPU runtime** (T4 is enough).
3. Set `DRIVE_FILE` in the first cell to your file, and run the cells in order. Each training run took about 1 to 2
   minutes on a T4 in our runs. Finished runs are saved to Drive and re-loaded instead of retrained, so a
   disconnect only costs the run in progress.

The scripts in `scripts/` share variables the way notebook cells do (each needs the output of the one
before it), so run them in order in one session or use the notebook.

## Data

The Pecan Street Dataport data is **not included** in this repository: it is licensed by Pecan Street Inc.
and must be obtained from them under their terms. The pipeline expects the file with 79 columns
(`dataid`, `localminute`, one column per circuit) for the 25 homes listed in `scripts/step1_extract.py`.

## Tech

Python, pandas, NumPy, TensorFlow/Keras, matplotlib, Google Colab.
