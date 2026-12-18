"""Draws the explanatory diagrams used in the README (docs/figures/*.png).
Run:  python docs/make_diagrams.py        (needs only matplotlib)
These are schematics, not results; the result charts come from the notebook outputs."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

NAVY, TEAL, AMBER, GREY, BG = '#12202F', '#17706E', '#E0A030', '#8A93A0', '#F6F4EE'
plt.rcParams['font.family'] = 'DejaVu Sans'

def box(ax, x, y, w, h, text, fc=TEAL, tc='white', fs=11, weight='bold'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                fc=fc, ec='none'))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', color=tc, fontsize=fs,
            fontweight=weight, linespacing=1.35)

def arrow(ax, x1, y1, x2, y2, color=NAVY):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=18,
                                 color=color, lw=2))

# ---------------------------------------------------------------- 1. pipeline
fig, ax = plt.subplots(figsize=(15, 5.2), facecolor=BG)
ax.set_xlim(0, 15); ax.set_ylim(0, 5.2); ax.axis('off'); ax.set_facecolor(BG)
ax.text(0.2, 4.85, 'From a 2.5 GB file to a demand-response result', fontsize=17, fontweight='bold', color=NAVY)
steps = [
    ('Raw data', '2.5 GB CSV\n13.1M rows\n25 homes, 2018', GREY),
    ('Step 1\nExtract\n ', 'read in chunks,\none table\nper home', TEAL),
    ('Step 2a\nClean and\ncombine', '3 loads, 15-min bins,\nfill gaps <= 1 h,\nsum 25 homes', TEAL),
    ('Step 2b\nWindows\n ', '4 days in,\n1 day out,\n4 seasonal folds', TEAL),
    ('Steps 3-4\nBaselines\nand models', '3 naive forecasts,\nLSTM and GRU\n(24 runs)', AMBER),
    ('Step 5\nEvaluate\n ', 'RMSE / MAE in kW\non 56 unseen days', AMBER),
    ('Step 6\nDemand\nresponse', 'move shiftable load\nout of 4-8 pm', NAVY),
]
w, gap, x0 = 1.75, 0.38, 0.3
for i, (title, body, col) in enumerate(steps):
    x = x0 + i * (w + gap)
    tc = NAVY if col == AMBER else 'white'
    box(ax, x, 2.2, w, 1.55, title, fc=col, tc=tc, fs=10.5)
    ax.text(x + w / 2, 1.9, body, ha='center', va='top', fontsize=9.5, color=NAVY, linespacing=1.4)
    if i < len(steps) - 1:
        arrow(ax, x + w + 0.03, 2.98, x + w + gap - 0.03, 2.98)
ax.text(0.25, 0.35, 'community = the summed load of all 25 homes, one value per 15 minutes (35,040 per year)',
        fontsize=10.5, color=GREY, style='italic')
fig.savefig('figures/pipeline.png', dpi=150, bbox_inches='tight', facecolor=BG); plt.close(fig)

# ---------------------------------------------------------------- 2. sliding window
fig, ax = plt.subplots(figsize=(14, 4.8), facecolor=BG)
ax.set_xlim(0, 14); ax.set_ylim(0, 4.8); ax.axis('off')
ax.text(0.2, 4.45, 'One training example = 4 days of history + the next day. The frame slides 1 hour at a time.',
        fontsize=15, fontweight='bold', color=NAVY)
day = 1.7      # width of one day on the drawing
arrow(ax, 0.5, 0.6, 9.5, 0.6, color=GREY)
ax.text(0.5, 0.25, 'time (the training period starts on Jan 1)', fontsize=10, color=GREY)
rows = [(3.35, 0.0, 'Example 1'), (2.55, 0.12, 'Example 2  (+1 hour)'), (1.75, 0.24, 'Example 3  (+2 hours)')]
for y, shift, label in rows:
    x = 0.5 + shift
    ax.add_patch(Rectangle((x, y), 4 * day * 0.75, 0.5, fc=TEAL, ec='none'))
    ax.add_patch(Rectangle((x + 4 * day * 0.75, y), day * 0.75, 0.5, fc=AMBER, ec='none'))
    ax.text(x + 2 * day * 0.75, y + 0.25, 'question: 4 days of history (384 bins x 6 features)', ha='center',
            va='center', color='white', fontsize=10, fontweight='bold')
    ax.text(x + 4.5 * day * 0.75, y + 0.25, 'answer:\nnext day', ha='center', va='center',
            color=NAVY, fontsize=9.5, fontweight='bold')
    ax.text(x + 5 * day * 0.75 + 0.25, y + 0.25, label, va='center', fontsize=10, color=NAVY)
ax.text(0.5, 1.15, '... and so on until the answer day would run past the end of the training period',
        fontsize=10.5, color=GREY, style='italic')
fig.savefig('figures/sliding_window.png', dpi=150, bbox_inches='tight', facecolor=BG); plt.close(fig)

# ---------------------------------------------------------------- 3. folds on the calendar
import datetime as dt
d = lambda s: dt.date.fromisoformat(s).toordinal()
start, end = d('2018-01-01'), d('2018-12-31')
folds = [('Spring', '2018-03-18', '2018-04-01', '2018-04-15', '1,160 train windows'),
         ('Summer', '2018-07-29', '2018-08-12', '2018-08-26', '3,953 train windows'),
         ('Fall',   '2018-09-17', '2018-10-01', '2018-10-15', '5,097 train windows'),
         ('Winter', '2018-12-01', '2018-12-15', '2018-12-29', '6,898 train windows')]
fig, ax = plt.subplots(figsize=(14, 5), facecolor=BG)
ax.set_xlim(start, end + 150); ax.set_ylim(-0.4, 4.6); ax.axis('off')
ax.text(start, 4.3, 'Four walk-forward folds: each trains only on the past and is tested on 14 unseen days',
        fontsize=15, fontweight='bold', color=NAVY)
for i, (name, v0, s0, s1, note) in enumerate(folds):
    y = 3.2 - i * 0.95
    ax.add_patch(Rectangle((start, y), d(v0) - start, 0.5, fc=TEAL))
    ax.add_patch(Rectangle((d(v0), y), d(s0) - d(v0), 0.5, fc=GREY))
    ax.add_patch(Rectangle((d(s0), y), d(s1) - d(s0), 0.5, fc=AMBER))
    ax.text(start + 4, y + 0.25, name, va='center', color='white', fontsize=11, fontweight='bold')
    ax.text(d(s1) + 5, y + 0.25, f'{note}, test {s0[5:]} to {s1[5:]}', va='center', fontsize=10, color=NAVY)
for lab, col, x in (('train (study)', TEAL, 0), ('validation (when to stop)', GREY, 110), ('test (the exam)', AMBER, 280)):
    ax.add_patch(Rectangle((start + x, -0.3), 12, 0.25, fc=col)); ax.text(start + x + 16, -0.18, lab, va='center', fontsize=10, color=NAVY)
for m, name in zip(range(1, 13), 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()):
    ax.text(d(f'2018-{m:02d}-01') + 14, 3.95, name, ha='center', fontsize=9, color=GREY)
fig.savefig('figures/folds.png', dpi=150, bbox_inches='tight', facecolor=BG); plt.close(fig)

# ---------------------------------------------------------------- 4. DR idea (schematic)
h = np.arange(0, 24, 0.25)
base = 30 + 14 * np.exp(-((h - 18.3) / 2.6) ** 2) + 5 * np.exp(-((h - 8) / 2) ** 2) - 10 * np.exp(-((h - 4) / 3) ** 2)
peak = (h >= 16) & (h < 20)
night = (h >= 22) | (h < 6)
# smooth taper so the schematic has no kinks at the window edges
w_peak = np.where(peak, np.sin(np.pi * (h - 16) / 4).clip(0), 0.0)
w_night = np.where(night, np.sin(np.pi * ((h - 22) % 24) / 8).clip(0), 0.0)
moved = 0.30 * (base - 26).clip(0) * w_peak
after = base - moved + moved.sum() * w_night / w_night.sum()
fig, ax = plt.subplots(figsize=(11, 4.6), facecolor=BG)
ax.axvspan(16, 20, color=AMBER, alpha=0.2); ax.axvspan(22, 24, color=TEAL, alpha=0.12); ax.axvspan(0, 6, color=TEAL, alpha=0.12)
ax.plot(h, base, color=NAVY, lw=2.5, label='load without DR')
ax.plot(h, after, color=TEAL, lw=2.5, label='load with DR')
ax.text(18, base.max() + 2.2, 'peak window\n4-8 pm: load moved OUT', ha='center', fontsize=10, color=NAVY)
ax.text(3, after[night].max() + 6, 'cheap hours\n10 pm-6 am: load moved IN', ha='center', fontsize=10, color=TEAL)
ax.set_xlim(0, 24); ax.set_ylim(10, 54); ax.set_xlabel('hour of day'); ax.set_ylabel('community load (kW)')
ax.set_title('Demand response, schematic (illustrative curve, not data)', fontsize=13, fontweight='bold', color=NAVY, loc='left')
ax.legend(loc='upper left', frameon=False); ax.set_facecolor(BG)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.savefig('figures/dr_schematic.png', dpi=150, bbox_inches='tight', facecolor=BG); plt.close(fig)
print('done')
