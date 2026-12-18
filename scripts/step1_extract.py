# =============================================================================
# STEP 1 - Extract the 25 homes from the raw 2.5 GB Pecan Street file
# =============================================================================
# Input : the raw 1-minute CSV (13.1 million rows, one row per home per minute) on Google Drive.
# Output: `homes`, a dict {home id -> DataFrame}. Each DataFrame is indexed by UTC time and has one
#         column per circuit (kW). About 1 GB in memory for all 25 homes.
#
# Run in Google Colab (the first part mounts Google Drive). The raw data is NOT part of this
# repository: it is licensed by Pecan Street Inc., see the README.
# =============================================================================

# ----- Cell 1: copy the raw file from Drive to Colab's local disk -------------
from google.colab import drive
import shutil, os
drive.mount('/content/drive')

DRIVE_FILE = '/content/drive/MyDrive/1minute_data_austin/1minute_data_austin.csv'
LOCAL_FILE = '/content/raw.csv'

if not os.path.exists(LOCAL_FILE):
    shutil.copy(DRIVE_FILE, LOCAL_FILE)      # a few minutes; much faster than reading from Drive
print(f"{os.path.getsize(LOCAL_FILE)/1e9:.2f} GB on local disk")

# ----- Cell 2: read the big file in chunks and split it by home ---------------
import pandas as pd
from collections import defaultdict

# ---- Settings ---------------------------------------------------------
# The 25 homes we want. The raw file may contain others; they get filtered out.
HOME_IDS = [7901, 8156, 3039, 4767, 7719, 9019, 4031, 7536, 8565, 9278, 7951, 661, 2335,
            9160, 2818, 9922, 4373, 7800, 8386, 3456, 3538, 1642, 2361, 6139, 5746]
TS_COL = 'localminute'   # name of the timestamp column in the raw file
CHUNK = 500_000          # rows per chunk (500_000 is just 500000; the _ is for readability)

# ---- Check the file layout before the long read ------------------------
# nrows=0 reads only the header row, so this takes about a second.
header = pd.read_csv(LOCAL_FILE, nrows=0).columns.tolist()

# assert: if the condition is False, stop immediately and print the message.
# This catches a wrong column name now, not minutes into the loop.
assert 'dataid' in header and TS_COL in header, f"Unexpected columns: {header[:10]}"

# Every column except the id and timestamp is a circuit reading (kW).
value_cols = [c for c in header if c not in ('dataid', TS_COL)]

# Read circuits as float32 (half the memory of the default float64; precision is
# plenty for kW readings). dataid is a whole number, so int32.
dtypes = {c: 'float32' for c in value_cols}
dtypes['dataid'] = 'int32'

# ---- Main loop: read the file in chunks --------------------------------
# pieces maps home id -> LIST of small DataFrames, one per chunk the home appeared in.
# defaultdict(list): if we use a key that doesn't exist yet, it creates an empty list
# for it automatically, so pieces[hid].append(...) works on the first use.
# (The list is empty to begin with; the DataFrames get in via .append below.)
pieces = defaultdict(list)
rows_seen = 0

# With chunksize, read_csv returns an iterator: each pass gives a DataFrame of up to
# CHUNK rows. Only one chunk is in memory at a time, so a 2.5GB file never has to fit.
for chunk in pd.read_csv(LOCAL_FILE, chunksize=CHUNK, dtype=dtypes):
    rows_seen += len(chunk)

    # Keep only rows from our 25 homes. .copy() avoids pandas' SettingWithCopy warning
    # when we modify the filtered result on the next lines.
    chunk = chunk[chunk['dataid'].isin(HOME_IDS)].copy()
    if chunk.empty:
        continue    # nothing from our homes in this chunk; go to the next one

    # Text like '2018-01-01 00:00:00-06' becomes a real datetime, converted to UTC.
    chunk[TS_COL] = pd.to_datetime(chunk[TS_COL], utc=True)

    # groupby('dataid') returns a groupby object; looping over it yields (key, sub-table)
    # pairs. hid = the home id for this group, g = the rows of THIS chunk for that home.
    for hid, g in chunk.groupby('dataid'):
        # g.drop(columns='dataid')        : the dict key already records the home
        # .dropna(axis=1, how='all')      : axis=1 means drop COLUMNS; how='all' means only
        #     columns that are entirely NaN in this piece (circuits the home doesn't have).
        #     how='any' would wrongly delete real circuits that merely have gaps.
        # If a circuit is all-NaN in this piece but has data in another piece, it is fine:
        # pd.concat below re-adds the column and fills this piece's rows with NaN, which
        # is what they were anyway. No real data is lost.
        pieces[hid].append(g.drop(columns='dataid').dropna(axis=1, how='all'))

print(f"Scanned {rows_seen:,} rows")

# ---- Assemble one DataFrame per home -----------------------------------
homes = {}   # home id -> one DataFrame, indexed by UTC timestamp, one column per circuit
for hid, parts in pieces.items():    # parts = the list of that home's DataFrames
    # pd.concat stacks the pieces. By default it joins columns by NAME (outer join):
    # the result has the union of all columns, with NaN where a piece lacked one.
    # ignore_index=True replaces the leftover file row labels with 0, 1, 2, ...
    df = pd.concat(parts, ignore_index=True)

    # Put rows in time order (pieces arrive in file order, which may not be sorted by home),
    # drop any repeated timestamp, and make the timestamp the row index.
    homes[hid] = df.sort_values(TS_COL).drop_duplicates(TS_COL).set_index(TS_COL)

del pieces   # free the memory; homes now holds everything we need

# ----- Cell 3: sanity report (did we find all 25 homes? how complete is each?) ---
EXPECTED = 525_600   # minutes in 2018
rep = pd.DataFrame({
    hid: {'rows': len(d), 'coverage_%': round(100*len(d)/EXPECTED, 1),
          'start': d.index.min().strftime('%Y-%m-%d %H:%M'),
          'end': d.index.max().strftime('%Y-%m-%d %H:%M'),
          'circuits': d.shape[1]}
    for hid, d in sorted(homes.items())
}).T
print(rep.to_string())
print(f"\nHomes found: {len(homes)}/{len(HOME_IDS)}; missing: {sorted(set(HOME_IDS)-set(homes))}")
print("RAM used: %.2f GB" % (sum(d.memory_usage().sum() for d in homes.values())/1e9))
