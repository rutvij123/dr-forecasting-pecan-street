# =============================================================================
# STEP 2a - Clean the minute data and build ONE community load curve
# =============================================================================
# Input : `homes` from step 1 (25 DataFrames of minute readings, UTC index, one column per circuit).
# Output: `home15`     {home id -> 35,040 x 3 DataFrame}: that home's shiftable / elastic / inelastic
#                      load in kW for every 15-minute bin of 2018.
#         `community`  35,040 x 4 DataFrame (shiftable, elastic, inelastic, total): the sum of all 25
#                      homes, indexed by LOCAL time (America/Chicago).
#
# The idea in one line:
#   circuits --sum--> 3 loads --average--> 15-minute bins --fill short gaps--> --sum over homes--> community
# =============================================================================
import numpy as np
import pandas as pd

# ---- 1. Which circuit belongs to which load category ----------------------
# The raw file has one column per circuit (dishwasher, air conditioner, bedroom lights ...).
# We sort every circuit into one of three kinds of load, as in the original thesis:
#   shiftable : the use can be moved to another time of day (washers, dryers, EV charger ...)
#   elastic   : the use can be reduced or switched off if asked (spare-room lights, jacuzzi ...)
#   inelastic : must run when it runs (fridge, AC, kitchen, main lights ...)
SHIFTABLE = ["clotheswasher1", "clotheswasher_dryg1", "drye1", "dryg1", "dishwasher1",
             "car1", "car2", "poolpump1", "sprinkler1", "icemaker1", "pool2"]
ELASTIC = ["bedroom2", "bedroom3", "bedroom4", "bedroom5", "livingroom2", "diningroom2",
           "garage1", "garage2", "outsidelights_plugs1", "outsidelights_plugs2", "poollight1",
           "winecooler1", "jacuzzi1", "housefan1", "heater2", "heater3",
           "lights_plugs2", "lights_plugs3", "lights_plugs4", "lights_plugs5", "lights_plugs6"]
INELASTIC = ["refrigerator1", "refrigerator2", "freezer1", "furnace1", "furnace2",
             "air1", "air2", "air3", "airwindowunit1", "waterheater1", "waterheater2",
             "security1", "sewerpump1", "wellpump1", "sumppump1", "kitchen1", "kitchen2",
             "kitchenapp1", "kitchenapp2", "lights_plugs1", "bedroom1", "bathroom1", "bathroom2",
             "livingroom1", "diningroom1", "microwave1", "oven1", "oven2", "range1", "venthood1",
             "office1", "utilityroom1", "aquarium1", "circpump1", "pump1", "pool1", "shed1",
             "heater1", "disposal1"]
# Columns that are NOT consumption: solar/battery/grid are generation or net flow, and leg1v/leg2v
# are the ~120 V line voltages. Adding these to the load would be wrong, so they are excluded.
NOT_LOADS = {"grid", "solar", "solar2", "battery1", "leg1v", "leg2v"}   # generation / voltage, not consumption

# CATEGORY maps a circuit name to its category, e.g. CATEGORY["dishwasher1"] == "shiftable".
# (The underscore names _cat, _c are throw-away loop variables.)
CATEGORY = {}
for _cat, _cols in (("shiftable", SHIFTABLE), ("elastic", ELASTIC), ("inelastic", INELASTIC)):
    for _c in _cols:
        CATEGORY[_c] = _cat
CATS = ["shiftable", "elastic", "inelastic"]     # fixed order, used for every array from here on

# Safety check: every column present in the data must be classified or deliberately excluded.
# If a home has a circuit we forgot, it would silently be left out of the load, so we list them here.
all_cols = set().union(*[set(d.columns) for d in homes.values()])     # union of all column names
unclassified = sorted(all_cols - set(CATEGORY) - NOT_LOADS)           # set difference
print("Unclassified columns (should be empty):", unclassified)

# ---- 2. Settings -----------------------------------------------------------
# These three numbers are judgement calls. A sensitivity check showed they barely matter:
# MIN_MINUTES in {1,5,8,12,15} gave identical results, and MAX_GAP in {0..16} changed the number
# of valid bins by under 0.2%.
GLITCH_KW   = 20.0    # a single circuit above this (in absolute value) is a sensor glitch
MIN_MINUTES = 8       # a 15-min bin needs at least 8 of its 15 minutes, else it is missing
MAX_GAP     = 4       # fill gaps of up to 4 bins (1 hour) by interpolation; longer stay missing

# The master timeline every home is aligned to: 35,040 bins of 15 minutes covering 2018 local time.
# It starts at 06:00 UTC because local midnight in Austin on Jan 1 is 06:00 UTC (UTC-6 in winter).
# Using one shared timeline is what lets us stack all homes into one array later.
FULL_IDX = pd.date_range('2018-01-01 06:00', '2019-01-01 05:45', freq='15min', tz='UTC')  # 35,040 bins

def fill_short_gaps(s, max_len=MAX_GAP):
    """Linearly interpolate runs of NaN no longer than max_len; leave longer runs untouched.
    (pandas' own limit= argument would fill the FIRST max_len points of a long gap, which we don't want.)"""
    isna = s.isna()                                       # True where the value is missing
    # Give every run of consecutive equal flags its own number: a change in `isna` starts a new run.
    run_id = (isna != isna.shift()).cumsum()
    # For every point, how long is the run it belongs to? (sum of True flags within the run)
    run_len = isna.groupby(run_id).transform('sum')       # length of the NaN run each point is in
    # Interpolate everything, but only BETWEEN two real values, never beyond the first/last one.
    filled = s.interpolate(limit_area='inside')           # 'inside': never extrapolate past the ends
    # Keep the interpolated value only where the point was missing AND its gap is short enough;
    # everywhere else take the original value `s` (real data, or a NaN left in a long gap).
    return filled.where(~isna | (run_len <= max_len), s)

# ---- 3. One home: minute circuits -> 3 loads -> 15-minute bins ---------------
def home_loads_15min(df):
    # Only keep columns we classified (drops solar, grid, voltages ...).
    circuits = [c for c in df.columns if c in CATEGORY]
    x = df[circuits]
    # A minute where EVERY circuit is blank means the logger was off: that minute is unknown,
    # so we drop the row instead of treating it as "zero use".
    x = x[x.notna().any(axis=1)]                 # a minute with every circuit blank counts as missing, not as zero use
    # Inside a real minute, a blank circuit means that appliance used nothing (or the home lacks it).
    # float64 avoids precision loss when summing many float32 values.
    x = x.fillna(0.0).astype('float64')          # a blank circuit inside a real minute counts as 0 kW
    # Sensor glitches: any single reading above GLITCH_KW is impossible for one circuit, so set it to 0.
    glitch = x.abs() > GLITCH_KW
    n_glitch = int(glitch.to_numpy().sum())      # how many readings we zeroed (reported later)
    x = x.mask(glitch, 0.0)                      # glitch readings -> 0

    # Sum the circuits of each category into one column per load (axis=1: across the columns).
    loads = pd.DataFrame(index=x.index)
    for cat in CATS:                             # sum the circuits of each category (axis=1: across columns)
        cols = [c for c in circuits if CATEGORY[c] == cat]
        loads[cat] = x[cols].sum(axis=1) if cols else 0.0    # a home with no circuit in a category gets 0
    # A column of ones. Summing it per bin later counts how many real minutes the bin contains.
    loads['n'] = 1                               # minutes counter

    # Group the minutes into 15-minute bins. Done in UTC: the offset to Austin is a whole number of
    # hours, so UTC bins line up exactly with local bins.
    r = loads.resample('15min')                  # still UTC here; UTC bins line up with local ones (whole-hour offsets)
    mean = r[CATS].mean()                        # average kW over the minutes present in each bin
    # A bin built from fewer than MIN_MINUTES real minutes is not trustworthy: mark it missing.
    mean = mean.where(r['n'].sum() >= MIN_MINUTES)   # too few minutes in the bin -> missing
    # Put the home on the shared 35,040-bin timeline. Bins the home never had become NaN rows.
    mean = mean.reindex(FULL_IDX)                # same 35,040-bin timeline for every home
    # Fill gaps of up to one hour, separately for each of the three load columns.
    mean = mean.apply(fill_short_gaps)           # fill <= 1 hour gaps, per load column
    return mean, n_glitch

# ---- 4. Run for all homes ---------------------------------------------------
home15, rows = {}, {}
for hid, df in homes.items():
    home15[hid], n_glitch = home_loads_15min(df)
    # Per-home quality report: how many glitches were zeroed, and the share of bins with all 3 loads present.
    rows[hid] = {'glitches_zeroed': n_glitch,
                 'valid_bins_%': round(100 * home15[hid].notna().all(axis=1).mean(), 2)}
print(pd.DataFrame(rows).T.sort_index().to_string())

# ---- 5. Community curve = sum over homes (any missing home -> bin missing) ---
ids = sorted(home15)
# Stack the 25 tables into one 3-D array: (homes, 35040 bins, 3 loads). This only works because every
# home was reindexed to the same FULL_IDX above.
stack = np.stack([home15[h].to_numpy() for h in ids])      # shape (homes, bins, 3)
# Sum over the homes axis. NaN + anything = NaN, so a bin is missing if ANY home is still missing.
# We prefer that to a partial sum, which would look like a sudden drop in community load.
community = pd.DataFrame(stack.sum(axis=0), index=FULL_IDX, columns=CATS)   # NaN propagates through the sum
# Total = the three loads added. skipna=False matters: pandas would otherwise treat a missing load as 0
# and make `total` look valid (an earlier version of this code had exactly that bug).
community['total'] = community[CATS].sum(axis=1, skipna=False)    # skipna=False: a missing bin must stay missing, not become 0
# Relabel the same bins with Austin clock time. The data does not change, only the labels. Local time is
# what the hour-of-day and weekend features need (people live by the local clock, with daylight saving).
community.index = community.index.tz_convert('America/Chicago')              # local time from here on

# ---- 6. Report ----------------------------------------------------------------
ok = community['total'].notna()              # True for every valid community bin
print(f"\nCommunity bins: {len(community):,}   valid: {ok.sum():,} ({100*ok.mean():.1f}%)")
# Find the gaps: label each run of equal True/False values, then count the False (missing) ones per run.
runs = (ok != ok.shift()).cumsum()
gap_lens = (~ok).groupby(runs).sum()
gap_lens = gap_lens[gap_lens > 0]            # keep only the runs that are gaps
print(f"Remaining gaps: {len(gap_lens)}   longest: {gap_lens.max() if len(gap_lens) else 0} bins "
      f"({(gap_lens.max()*15/60 if len(gap_lens) else 0):.1f} h)")
print(community.describe().round(2).to_string())
# Mean community load, converted to kWh per home per day: kW x 24 h / number of homes.
print(f"\nMean total load: {community['total'].mean():.1f} kW  "
      f"= {community['total'].mean()*24/len(ids):.1f} kWh/day per home")
print("Share of load:", (community[CATS].mean() / community['total'].mean()).round(3).to_dict())
