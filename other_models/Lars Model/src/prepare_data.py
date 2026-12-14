"""Step 1: select a store and 3 SKUs from M5 and build the project dataset.

Run from anywhere:   python src/prepare_data.py
Reads:               data/raw/
Writes:              data/processed/   and   results/figures/
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. PATHS AND LOAD DATA
# ============================================================

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # pasted into a notebook cell
    ROOT = Path.cwd()

RAW_DIR = ROOT / 'data' / 'raw'
OUT_DIR = ROOT / 'data' / 'processed'
FIG_DIR = ROOT / 'results' / 'figures'

# Only 3 of the 5 M5 files are needed.
NEEDED = ['sales_train_evaluation.csv', 'calendar.csv', 'sell_prices.csv']

missing = [f for f in NEEDED if not (RAW_DIR / f).exists()]
if missing:
    raise FileNotFoundError(f'Missing in {RAW_DIR}: {missing}')

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

sales = pd.read_csv(RAW_DIR / 'sales_train_evaluation.csv')

calendar = pd.read_csv(
    RAW_DIR / 'calendar.csv',
    parse_dates=['date']
)

prices = pd.read_csv(RAW_DIR / 'sell_prices.csv')

print(
    'Sales:', sales.shape,
    '| Calendar:', calendar.shape,
    '| Prices:', prices.shape
)


# ============================================================
# 2. PREPARE DATES AND CHRONOLOGICAL SPLIT
# ============================================================

day_cols = sorted(
    [c for c in sales if c.startswith('d_')],
    key=lambda c: int(c[2:])
)

cal = calendar.set_index('d').loc[day_cols].reset_index()

assert cal['date'].is_monotonic_increasing
assert cal['date'].is_unique
assert len(cal) == len(day_cols)

assert not sales.duplicated(
    ['store_id', 'item_id']
).any()

assert not prices.duplicated(
    ['store_id', 'item_id', 'wm_yr_wk']
).any()

assert sales[day_cols].notna().all().all()
assert (sales[day_cols] >= 0).all().all()

N = len(day_cols)

a = int(N * 0.70)
b = int(N * 0.85)

cal['Period'] = np.select(
    [
        np.arange(N) < a,
        np.arange(N) < b
    ],
    [
        'Calibration',
        'Validation'
    ],
    default='Testing'
)

cal_days = day_cols[:a]

split_summary = (
    cal.groupby('Period', sort=False)
    .agg(
        Days=('d', 'size'),
        Start=('date', 'min'),
        End=('date', 'max')
    )
    .reset_index()
)

print(split_summary)


# ============================================================
# 3. STORE SELECTION BASED ON CALIBRATION REVENUE
# ============================================================

cal_weeks = (
    cal.set_index('d')
    .loc[cal_days, 'wm_yr_wk']
)

store_records = []

for store_id, group in sales.groupby('store_id', sort=True):

    daily = group.set_index('item_id')[cal_days]

    weekly = daily.T.groupby(cal_weeks).sum().T

    weekly.index.name = 'item_id'
    weekly.columns.name = 'wm_yr_wk'

    weekly = (
        weekly.stack()
        .rename('Units')
        .reset_index()
    )

    weekly = weekly.loc[
        weekly['Units'] > 0
    ].copy()

    p = prices.loc[
        prices['store_id'].eq(store_id),
        ['item_id', 'wm_yr_wk', 'sell_price']
    ]

    weekly = weekly.merge(
        p,
        on=['item_id', 'wm_yr_wk'],
        how='left',
        validate='one_to_one'
    )

    valid = (
        weekly['sell_price'].gt(0)
        & np.isfinite(weekly['sell_price'])
    )

    store_records.append({
        'store_id': store_id,

        'Estimated_Revenue': (
            weekly.loc[valid, 'Units']
            * weekly.loc[valid, 'sell_price']
        ).sum(),

        'Total_Units': weekly['Units'].sum(),

        'Priced_Unit_Share': (
            weekly.loc[valid, 'Units'].sum()
            / weekly['Units'].sum()
            if weekly['Units'].sum()
            else np.nan
        )
    })

store_ranking = (
    pd.DataFrame(store_records)
    .sort_values('Estimated_Revenue', ascending=False)
    .reset_index(drop=True)
)

store_ranking['Rank'] = np.arange(
    1, len(store_ranking) + 1
)

# Store with the highest calibration revenue
STORE = store_ranking.loc[0, 'store_id']

print('Selected store:', STORE)

print(store_ranking)


# ============================================================
# 4. STORE REVENUE VISUALIZATION
# ============================================================

ax = store_ranking.set_index('store_id')[
    'Estimated_Revenue'
].plot.bar(
    figsize=(9, 4),
    color=[
        'tab:orange' if s == STORE else 'tab:blue'
        for s in store_ranking['store_id']
    ]
)

ax.set(
    title='Estimated Calibration Revenue by Store',
    ylabel='Revenue (USD)',
    xlabel='Store'
)

plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(FIG_DIR / 'store_revenue.png', dpi=150)
plt.close()


# ============================================================
# 5. DEMAND EXPLORATORY DATA ANALYSIS
# ============================================================

store_sales = (
    sales.loc[sales['store_id'].eq(STORE)]
    .copy()
    .set_index('item_id')
)

x = store_sales[cal_days].astype(float)

positive = x.where(x > 0)

eda = store_sales[
    ['store_id', 'dept_id', 'cat_id', 'state_id']
].copy()

eda['Days'] = len(cal_days)

eda['Nonzero_Days'] = x.gt(0).sum(axis=1)

eda['Zero_Demand_Pct'] = (
    100 * x.eq(0).mean(axis=1)
)

eda['Mean_Daily_Demand'] = x.mean(axis=1)

eda['Std_Daily_Demand'] = x.std(
    axis=1,
    ddof=1
)

eda['Daily_CV'] = (
    eda['Std_Daily_Demand']
    / eda['Mean_Daily_Demand'].replace(0, np.nan)
)

eda['Mean_Positive_Demand'] = positive.mean(axis=1)

eda['Std_Positive_Demand'] = positive.std(
    axis=1,
    ddof=1
)

# Average Demand Interval
eda['ADI'] = (
    eda['Days']
    / eda['Nonzero_Days'].replace(0, np.nan)
)

# Squared Coefficient of Variation
eda['CV2'] = (
    eda['Std_Positive_Demand']
    / eda['Mean_Positive_Demand'].replace(0, np.nan)
) ** 2

eda = eda.reset_index()


# ============================================================
# 6. ADI-CV2 DEMAND CLASSIFICATION
# ============================================================

ADI_LIMIT = 1.32
CV2_LIMIT = 0.49

valid = (
    eda['ADI'].notna()
    & np.isfinite(eda['ADI'])
    & eda['CV2'].notna()
    & np.isfinite(eda['CV2'])
)

a_low = eda['ADI'] < ADI_LIMIT
c_low = eda['CV2'] < CV2_LIMIT

eda['Demand_Pattern'] = np.select(
    [
        valid & a_low & c_low,
        valid & a_low & ~c_low,
        valid & ~a_low & c_low,
        valid & ~a_low & ~c_low
    ],
    [
        'Smooth',
        'Erratic',
        'Intermittent',
        'Lumpy'
    ],
    default='Unclassified'
)

print(
    eda['Demand_Pattern']
    .value_counts()
    .rename('SKU_Count')
)


# ============================================================
# 7. ADI-CV2 VISUALIZATION
# ============================================================

plot_data = eda.loc[valid]

fig, ax = plt.subplots(figsize=(8, 5))

for pattern, g in plot_data.groupby('Demand_Pattern'):

    ax.scatter(
        g['ADI'],
        g['CV2'],
        s=10,
        alpha=0.4,
        label=pattern
    )

ax.axvline(
    ADI_LIMIT,
    color='black',
    linestyle='--'
)

ax.axhline(
    CV2_LIMIT,
    color='black',
    linestyle='--'
)

ax.set(
    xscale='log',
    yscale='symlog',
    xlabel='ADI',
    ylabel='CV²',
    title=f'Calibration Demand Patterns — {STORE}'
)

ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / 'adi_cv2.png', dpi=150)
plt.close()


# ============================================================
# 8. PRICE COVERAGE AND SKU ELIGIBILITY
# ============================================================

week_counts = (
    cal_weeks.value_counts()
    .rename_axis('wm_yr_wk')
    .rename('Week_Days')
    .reset_index()
)

p = prices.loc[
    prices['store_id'].eq(STORE)
    & prices['sell_price'].gt(0)
    & np.isfinite(prices['sell_price'])
].merge(
    week_counts,
    on='wm_yr_wk',
    how='inner'
)

covered_days = (
    p.groupby('item_id')['Week_Days']
    .sum()
)

weighted_price = (
    p['sell_price'] * p['Week_Days']
).groupby(p['item_id']).sum() / covered_days

eda['Price_Coverage_Pct'] = (
    100
    * eda['item_id'].map(covered_days).fillna(0)
    / len(cal_days)
)

eda['Mean_Calibration_Sell_Price'] = (
    eda['item_id'].map(weighted_price)
)

eligible = eda.loc[
    (eda['Price_Coverage_Pct'] >= 100 - 1e-9)
    & (eda['Mean_Daily_Demand'] > 0)
    & (eda['Std_Daily_Demand'] > 0)
    & eda['Demand_Pattern'].ne('Unclassified')
].copy()

print(
    eligible.groupby('Demand_Pattern')
    .size()
    .rename('Eligible_SKUs')
)


# ============================================================
# 9. SELECT REPRESENTATIVE SKUS
# ============================================================

patterns = [
    'Smooth',
    'Erratic',
    'Intermittent'
]

selected_rows = []

for pattern in patterns:

    g = eligible.loc[
        eligible['Demand_Pattern'].eq(pattern)
    ].copy()

    if g.empty:
        raise ValueError(
            f'No eligible {pattern} SKU; '
            'review the calibration eligibility criteria.'
        )

    # Percentile ranks
    g['ADI_Percentile'] = (
        (g['ADI'].rank(method='average') - 0.5)
        / len(g)
    )

    g['CV2_Percentile'] = (
        (g['CV2'].rank(method='average') - 0.5)
        / len(g)
    )

    # Distance from the class median
    g['Median_Distance'] = np.hypot(
        g['ADI_Percentile'] - 0.5,
        g['CV2_Percentile'] - 0.5
    )

    selected_rows.append(
        g.sort_values(
            ['Median_Distance', 'item_id']
        ).iloc[0]
    )

selected = (
    pd.DataFrame(selected_rows)
    .reset_index(drop=True)
)

assert len(selected) == 3
assert selected['item_id'].nunique() == 3

selected['SKU_Label'] = [
    'SKU_1',
    'SKU_2',
    'SKU_3'
]

print(
    selected[
        [
            'SKU_Label',
            'item_id',
            'store_id',
            'Demand_Pattern',
            'ADI',
            'CV2',
            'Mean_Daily_Demand',
            'Std_Daily_Demand',
            'Zero_Demand_Pct',
            'Price_Coverage_Pct',
            'Median_Distance'
        ]
    ]
)


# ============================================================
# 10. PLOT SELECTED SKU DEMAND
# ============================================================

for _, row in selected.iterrows():

    y = pd.Series(
        store_sales.loc[row['item_id'], cal_days]
        .to_numpy(dtype=float),
        index=cal.loc[:a-1, 'date']
    )

    fig, ax = plt.subplots(figsize=(11, 3))

    ax.plot(
        y.index,
        y.values,
        alpha=0.55,
        label='Daily sales'
    )

    ax.plot(
        y.index,
        y.rolling(30, min_periods=1).mean(),
        label='30-day moving average'
    )

    ax.axhline(
        y.mean(),
        linestyle='--',
        color='gray',
        label='Calibration mean'
    )

    ax.set(
        title=(
            f"{row['SKU_Label']} — "
            f"{row['item_id']} "
            f"({row['Demand_Pattern']})"
        ),
        ylabel='Units/day'
    )

    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"demand_{row['SKU_Label']}.png", dpi=150)
    plt.close()


# ============================================================
# 11. CREATE FINAL DATASET
# ============================================================

selected_ids = selected['item_id'].tolist()

final = (
    store_sales.loc[selected_ids, day_cols]
    .reset_index()
    .melt(
        id_vars='item_id',
        var_name='d',
        value_name='Demand'
    )
)

# SNAP flag of the selected store's state
snap_col = f"snap_{store_sales['state_id'].iloc[0]}"

calendar_cols = [
    'd', 'date', 'wm_yr_wk', 'Period',
    'wday', 'month', 'event_name_1', 'event_name_2', snap_col
]

final = final.merge(
    cal[calendar_cols].rename(columns={snap_col: 'snap'}),
    on='d',
    how='left',
    validate='many_to_one'
)

final = final.merge(
    selected[
        ['item_id', 'store_id', 'SKU_Label', 'Demand_Pattern']
    ],
    on='item_id',
    how='left',
    validate='many_to_one'
)

final = final.merge(
    prices[
        ['store_id', 'item_id', 'wm_yr_wk', 'sell_price']
    ],
    on=['store_id', 'item_id', 'wm_yr_wk'],
    how='left',
    validate='many_to_one'
)

final = final[
    [
        'SKU_Label',
        'store_id',
        'item_id',
        'Demand_Pattern',
        'date',
        'd',
        'Period',
        'Demand',
        'sell_price',
        'wm_yr_wk',
        'wday',
        'month',
        'event_name_1',
        'event_name_2',
        'snap'
    ]
].sort_values(
    ['SKU_Label', 'date']
).reset_index(drop=True)

event_cols = ['event_name_1', 'event_name_2']
final[event_cols] = final[event_cols].fillna('NoEvent')

assert len(final) == 3 * N
assert not final.duplicated(['item_id', 'date']).any()
assert final['Demand'].notna().all()

print(final.head())


# ============================================================
# 12. VALIDATE FINAL DATASET
# ============================================================

print(
    final.groupby(
        ['SKU_Label', 'Period'],
        sort=False
    ).agg(
        Days=('Demand', 'size'),
        Missing_Price=(
            'sell_price',
            lambda s: s.isna().sum()
        )
    ).reset_index()
)


# ============================================================
# 13. EXPORT RESULTS
# ============================================================

out = OUT_DIR

final.to_csv(
    out / 'final_filtered_dataset.csv',
    index=False
)

for period in [
    'Calibration',
    'Validation',
    'Testing'
]:

    final.loc[
        final['Period'].eq(period)
    ].to_csv(
        out / f'{period.lower()}_demand.csv',
        index=False
    )

selected.to_csv(
    out / 'selected_sku_parameters.csv',
    index=False
)

eda.to_csv(
    out / 'adi_cv2_all_skus.csv',
    index=False
)

store_ranking.to_csv(
    out / 'store_revenue_ranking.csv',
    index=False
)

split_summary.to_csv(
    out / 'split_summary.csv',
    index=False
)

print('Exported to:', out)
print('Total observations:', len(final))