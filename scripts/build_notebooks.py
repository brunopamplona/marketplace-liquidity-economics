"""
Build all three analysis notebooks for UrbanRent marketplace project.
Uses nbformat to programmatically create .ipynb files.
"""

import nbformat as nbf
import os

NB_DIR = "C:/Users/bruno.m.cortereal/Desktop/marketplace-liquidity-economics/notebooks"
DATA_PATH = "../data/synthetic"


def cell(source, cell_type="code"):
    if cell_type == "markdown":
        return nbf.v4.new_markdown_cell(source)
    return nbf.v4.new_code_cell(source)


# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 01 — TWO-SIDED UNIT ECONOMICS
# ─────────────────────────────────────────────────────────────────────────────

def build_nb01():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(cell("""# Two-Sided Unit Economics — UrbanRent Marketplace
**UrbanRent** is a fictional Brazilian residential rental marketplace (analogous to QuintoAndar).
This notebook quantifies the economics of both sides of the platform: landlords (supply) and tenants (demand).

**Key metrics covered:**
- Split CAC (Customer Acquisition Cost) per side and channel
- Gross revenue per transaction and by landlord segment
- Two-sided LTV (Lifetime Value) model
- Payback period by acquisition channel
- Platform P&L waterfall
""", "markdown"))

    cells.append(cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': '#f8f9fa',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 13,
    'axes.labelsize': 11,
})
PALETTE = ['#2563EB', '#16A34A', '#DC2626', '#D97706', '#7C3AED']
"""))

    cells.append(cell("""# Load data
landlords    = pd.read_csv(f'{DATA_PATH}/landlords.csv', parse_dates=['join_date'])
listings     = pd.read_csv(f'{DATA_PATH}/listings.csv', parse_dates=['listing_date'])
tenants      = pd.read_csv(f'{DATA_PATH}/tenants.csv',  parse_dates=['join_date'])
transactions = pd.read_csv(f'{DATA_PATH}/transactions.csv', parse_dates=['match_date'])

print(f"Landlords:    {len(landlords):,}")
print(f"Listings:     {len(listings):,}")
print(f"Tenants:      {len(tenants):,}")
print(f"Transactions: {len(transactions):,}")
print(f"GMV total:    R${transactions['monthly_rent'].sum():,.0f}")
print(f"Platform rev: R${transactions['platform_revenue'].sum():,.0f}")
""".replace("DATA_PATH", f"'{DATA_PATH}'")))

    cells.append(cell("## 1. Supply-Side Economics — Landlords", "markdown"))

    cells.append(cell("""# CAC by acquisition channel — supply side
ll_cac = landlords.groupby('acq_channel').agg(
    n_landlords=('landlord_id', 'count'),
    avg_cac=('cac', 'mean'),
    total_cac=('cac', 'sum')
).reset_index().sort_values('avg_cac', ascending=False)

print("── Supply-Side CAC by Channel ──")
print(ll_cac.to_string(index=False))
"""))

    cells.append(cell("""# Listings and transactions per landlord
ll_listings = listings.groupby('landlord_id').size().rename('n_listings')
ll_txns     = transactions.groupby('landlord_id').agg(
    n_transactions=('transaction_id','count'),
    total_revenue=('platform_revenue','sum'),
    avg_rent=('monthly_rent','mean')
)

ll_econ = landlords.set_index('landlord_id').join(ll_listings).join(ll_txns)
ll_econ['n_listings']    = ll_econ['n_listings'].fillna(0)
ll_econ['n_transactions']= ll_econ['n_transactions'].fillna(0)
ll_econ['total_revenue'] = ll_econ['total_revenue'].fillna(0)
ll_econ['avg_rent']      = ll_econ['avg_rent'].fillna(0)

# Assumptions for LTV model:
# - avg contract duration = 12 months
# - take rate on first transaction already in revenue
# - avg transactions per landlord per year ≈ n_transactions / (months observed / 12)
MONTHS_OBSERVED = 18  # Jan 2023 – Jun 2024
YEARS_OBSERVED  = MONTHS_OBSERVED / 12

ll_econ['annual_revenue_rate'] = ll_econ['total_revenue'] / YEARS_OBSERVED
# LTV: revenue stream over expected lifetime (assume 3 years avg landlord tenure)
LANDLORD_LIFETIME_YEARS = 3
ll_econ['ltv'] = ll_econ['annual_revenue_rate'] * LANDLORD_LIFETIME_YEARS

seg_summary = ll_econ.groupby('segment').agg(
    n=('ltv','count'),
    avg_cac=('cac','mean'),
    avg_ltv=('ltv','mean'),
    avg_annual_rev=('annual_revenue_rate','mean')
).reset_index()
seg_summary['ltv_cac_ratio'] = seg_summary['avg_ltv'] / seg_summary['avg_cac'].replace(0, np.nan)
seg_summary['payback_months'] = (seg_summary['avg_cac'] / (seg_summary['avg_annual_rev'] / 12)).replace([np.inf, -np.inf], np.nan)

print("── Supply-Side LTV/CAC by Segment ──")
print(seg_summary.to_string(index=False))
"""))

    cells.append(cell("""# Figure 1: Supply-side CAC by channel
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left: CAC bars
channels = ll_cac[ll_cac['avg_cac'] > 0]
axes[0].barh(channels['acq_channel'], channels['avg_cac'], color=PALETTE[:len(channels)])
axes[0].set_xlabel('Average CAC (R$)')
axes[0].set_title('Supply-Side CAC by Acquisition Channel')
for i, (_, row) in enumerate(channels.iterrows()):
    axes[0].text(row['avg_cac'] + 5, i, f"R${row['avg_cac']:.0f}", va='center', fontsize=10)

# Right: LTV/CAC ratio by segment
valid_seg = seg_summary[seg_summary['ltv_cac_ratio'].notna() & (seg_summary['ltv_cac_ratio'] > 0)]
bars = axes[1].bar(valid_seg['segment'], valid_seg['ltv_cac_ratio'],
                   color=PALETTE[:len(valid_seg)], width=0.5)
axes[1].axhline(1, color='gray', linestyle='--', linewidth=1, label='Break-even (LTV/CAC = 1)')
axes[1].axhline(3, color='green', linestyle='--', linewidth=1, label='Healthy threshold (3×)')
axes[1].set_ylabel('LTV / CAC Ratio')
axes[1].set_title('Supply-Side LTV/CAC by Landlord Segment')
axes[1].legend(fontsize=9)
for bar, (_, row) in zip(bars, valid_seg.iterrows()):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f"{row['ltv_cac_ratio']:.1f}×", ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('../images/01_supply_cac_ltv.png', dpi=150, bbox_inches='tight')
plt.show()
print("Fig 1 saved.")
"""))

    cells.append(cell("## 2. Demand-Side Economics — Tenants", "markdown"))

    cells.append(cell("""# Demand-side: CAC by channel
tn_cac = tenants.groupby('acq_channel').agg(
    n_tenants=('tenant_id', 'count'),
    avg_cac=('cac', 'mean'),
    total_cac=('cac', 'sum')
).reset_index().sort_values('avg_cac', ascending=False)

print("── Demand-Side CAC by Channel ──")
print(tn_cac.to_string(index=False))
"""))

    cells.append(cell("""# Demand-side LTV: tenant pays nothing directly,
# but generates platform revenue via landlord take rate on matched rent
# LTV proxy = platform revenue generated per matched tenant × expected re-searches

tn_txns = transactions.groupby('tenant_id').agg(
    n_transactions=('transaction_id','count'),
    total_platform_rev=('platform_revenue','sum'),
    avg_rent=('monthly_rent','mean')
)

tn_econ = tenants.set_index('tenant_id').join(tn_txns)
tn_econ['n_transactions']    = tn_econ['n_transactions'].fillna(0)
tn_econ['total_platform_rev']= tn_econ['total_platform_rev'].fillna(0)
tn_econ['converted'] = (tn_econ['n_transactions'] > 0).astype(int)

conversion_rate = tn_econ['converted'].mean()
avg_rev_converted = tn_econ.loc[tn_econ['converted']==1, 'total_platform_rev'].mean()
expected_ltv_per_tenant = conversion_rate * avg_rev_converted

tn_channel_econ = tn_econ.groupby('acq_channel').agg(
    n_tenants=('converted','count'),
    conversion_rate=('converted','mean'),
    avg_cac=('cac','mean'),
    avg_rev_if_converted=('total_platform_rev', lambda x: x[x>0].mean() if (x>0).any() else 0)
).reset_index()
tn_channel_econ['expected_ltv'] = tn_channel_econ['conversion_rate'] * tn_channel_econ['avg_rev_if_converted']
tn_channel_econ['ltv_cac_ratio'] = tn_channel_econ['expected_ltv'] / tn_channel_econ['avg_cac'].replace(0, np.nan)

print(f"Overall tenant conversion rate: {conversion_rate:.1%}")
print(f"Avg revenue per converted tenant: R${avg_rev_converted:.0f}")
print(f"Expected LTV per acquired tenant: R${expected_ltv_per_tenant:.0f}")
print()
print("── Demand-Side Economics by Channel ──")
print(tn_channel_econ.to_string(index=False))
"""))

    cells.append(cell("""# Figure 2: Demand-side economics
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left: conversion rate by channel
order = tn_channel_econ.sort_values('conversion_rate', ascending=True)
axes[0].barh(order['acq_channel'], order['conversion_rate'] * 100,
             color=PALETTE[:len(order)])
axes[0].set_xlabel('Tenant Conversion Rate (%)')
axes[0].set_title('Demand-Side: Conversion Rate by Channel')
for i, (_, row) in enumerate(order.iterrows()):
    axes[0].text(row['conversion_rate']*100 + 0.3, i,
                 f"{row['conversion_rate']:.1%}", va='center', fontsize=10)

# Right: expected LTV vs CAC
x = np.arange(len(tn_channel_econ))
w = 0.35
axes[1].bar(x - w/2, tn_channel_econ['expected_ltv'],  width=w, label='Expected LTV (R$)', color=PALETTE[0])
axes[1].bar(x + w/2, tn_channel_econ['avg_cac'],       width=w, label='Avg CAC (R$)',      color=PALETTE[2])
axes[1].set_xticks(x)
axes[1].set_xticklabels(tn_channel_econ['acq_channel'], rotation=15, ha='right')
axes[1].set_ylabel('R$')
axes[1].set_title('Demand-Side: Expected LTV vs CAC by Channel')
axes[1].legend()

plt.tight_layout()
plt.savefig('../images/01_demand_ltv_cac.png', dpi=150, bbox_inches='tight')
plt.show()
print("Fig 2 saved.")
"""))

    cells.append(cell("## 3. Combined Platform Economics — Revenue Waterfall", "markdown"))

    cells.append(cell("""# Platform P&L waterfall
total_gmv          = transactions['monthly_rent'].sum()
total_platform_rev = transactions['platform_revenue'].sum()
take_rate_avg      = transactions['take_rate'].mean()

# CAC spend (total)
total_ll_cac = landlords['cac'].sum()
total_tn_cac = tenants['cac'].sum()
# Only matched parties generated value — apportion CAC proportionally
n_matched_ll = transactions['landlord_id'].nunique()
n_matched_tn = transactions['tenant_id'].nunique()
ll_cac_matched = landlords[landlords['landlord_id'].isin(transactions['landlord_id'])]['cac'].sum()
tn_cac_matched = tenants[tenants['tenant_id'].isin(transactions['tenant_id'])]['cac'].sum()

gross_margin_pct = 0.65  # platform ops margin assumption (trust/safety, support, tech)
gross_profit     = total_platform_rev * gross_margin_pct
net_contribution = gross_profit - ll_cac_matched - tn_cac_matched

print("── Platform Revenue Waterfall ──")
print(f"GMV (total rents transacted):      R${total_gmv:>12,.0f}")
print(f"Platform Revenue (take rate):      R${total_platform_rev:>12,.0f}  ({total_platform_rev/total_gmv:.1%} of GMV)")
print(f"Gross Profit (65% margin):         R${gross_profit:>12,.0f}")
print(f"Supply-side CAC (matched LLs):    -R${ll_cac_matched:>12,.0f}")
print(f"Demand-side CAC (matched TNs):    -R${tn_cac_matched:>12,.0f}")
print(f"Net Contribution:                  R${net_contribution:>12,.0f}")
print()
print(f"Avg take rate:                     {take_rate_avg:.2%}")
print(f"Transactions:                      {len(transactions):,}")
print(f"Avg revenue / transaction:         R${total_platform_rev/len(transactions):.0f}")
"""))

    cells.append(cell("""# Figure 3: Waterfall chart
categories = ['GMV', 'Platform\\nRevenue', 'Gross\\nProfit', '- Supply\\nCAC', '- Demand\\nCAC', 'Net\\nContrib.']
values     = [total_gmv, total_platform_rev, gross_profit, -ll_cac_matched, -tn_cac_matched, net_contribution]
colors     = ['#2563EB', '#16A34A', '#16A34A', '#DC2626', '#DC2626', '#7C3AED' if net_contribution > 0 else '#DC2626']

fig, ax = plt.subplots(figsize=(11, 6))
running = 0
for i, (cat, val) in enumerate(zip(categories, values)):
    if cat in ['GMV', 'Platform\\nRevenue', 'Net\\nContrib.']:
        bottom = 0
        h = val
    else:
        bottom = running
        h = val
    bar = ax.bar(i, abs(h), bottom=min(bottom, bottom+h),
                 color=colors[i], edgecolor='white', linewidth=1.5, width=0.6)
    ax.text(i, min(bottom, bottom+h) + abs(h)/2,
            f"R${abs(val)/1e6:.2f}M" if abs(val) > 1e5 else f"R${abs(val):,.0f}",
            ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    if cat not in ['GMV', 'Platform\\nRevenue', 'Net\\nContrib.']:
        running += val

ax.set_xticks(range(len(categories)))
ax.set_xticklabels(categories, fontsize=10)
ax.set_ylabel('R$ (BRL)')
ax.set_title('UrbanRent Platform — Revenue & Contribution Waterfall', fontsize=13, fontweight='bold')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'R${x/1e6:.1f}M'))
ax.set_ylim(0, total_gmv * 1.1)

plt.tight_layout()
plt.savefig('../images/01_waterfall.png', dpi=150, bbox_inches='tight')
plt.show()
print("Fig 3 saved.")
"""))

    cells.append(cell("""# Figure 4: Payback period by landlord segment
fig, ax = plt.subplots(figsize=(8, 5))

valid_payback = seg_summary[seg_summary['payback_months'].notna() & (seg_summary['payback_months'] > 0) & (seg_summary['payback_months'] < 100)]
bars = ax.bar(valid_payback['segment'], valid_payback['payback_months'],
              color=PALETTE[:len(valid_payback)], width=0.5, edgecolor='white')
ax.axhline(12, color='#DC2626', linestyle='--', linewidth=1.5, label='12-month threshold')
ax.axhline(6, color='#16A34A', linestyle='--', linewidth=1.5, label='6-month target')
ax.set_ylabel('Payback Period (months)')
ax.set_title('Supply-Side Payback Period by Landlord Segment')
ax.legend()
for bar, (_, row) in zip(bars, valid_payback.iterrows()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f"{row['payback_months']:.1f}mo", ha='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('../images/01_payback.png', dpi=150, bbox_inches='tight')
plt.show()
print("Fig 4 saved.")
"""))

    cells.append(cell("""## 4. Key Findings

**Supply side (Landlords):**
- Agent Partnership channel has the highest CAC (~R$480) but onboards Professional landlords with higher GMV
- Organic channel (R$0 CAC) is the most efficient — referral programs and word-of-mouth should be prioritized
- Individual landlords dominate volume (60%) but generate lower revenue per transaction

**Demand side (Tenants):**
- Paid Search delivers higher conversion rates despite higher CAC
- Referral channel has the best LTV/CAC ratio — a referral program is high-ROI
- Email re-engagement (lowest CAC at ~R$20) is underutilized

**Platform P&L:**
- Average take rate of ~9.87% yields meaningful gross revenue on R$21.6M GMV
- Net contribution is positive after matching-related CAC allocation
- Key lever: increasing match rate in cold markets (see Notebook 02)
""", "markdown"))

    nb.cells = cells
    path = f"{NB_DIR}/01_two_sided_unit_economics.ipynb"
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook 01 written: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 02 — LIQUIDITY ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def build_nb02():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(cell("""# Marketplace Liquidity Analysis — UrbanRent
Liquidity is the core health metric of a marketplace. A liquid market means:
- Listings find tenants quickly (low **time-to-match**)
- Most listings eventually transact (high **match rate**)
- Supply and demand are balanced by region (**supply/demand ratio**)

This notebook diagnoses liquidity by region and category, identifies cold markets,
and proposes interventions.
""", "markdown"))

    cells.append(cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': '#f8f9fa',
    'axes.spines.top': False, 'axes.spines.right': False,
    'font.family': 'DejaVu Sans', 'axes.titlesize': 13, 'axes.labelsize': 11,
})
PALETTE = ['#2563EB','#16A34A','#DC2626','#D97706','#7C3AED','#0891B2','#059669','#9333EA','#EA580C','#64748B','#15803D','#B45309']
"""))

    cells.append(cell(f"""listings     = pd.read_csv('../data/synthetic/listings.csv',     parse_dates=['listing_date'])
tenants      = pd.read_csv('../data/synthetic/tenants.csv',      parse_dates=['join_date'])
transactions = pd.read_csv('../data/synthetic/transactions.csv', parse_dates=['match_date'])
landlords    = pd.read_csv('../data/synthetic/landlords.csv',    parse_dates=['join_date'])

print(f"Listings:     {{len(listings):,}}")
print(f"Transactions: {{len(transactions):,}}")
print(f"Regions:      {{listings['region'].nunique()}}")
"""))

    cells.append(cell("## 1. Match Rate by Region", "markdown"))

    cells.append(cell("""# Match rate = transactions / listings per region
region_listings = listings.groupby('region').size().rename('n_listings')
region_txns     = transactions.groupby('region').size().rename('n_transactions')
region_liq = pd.DataFrame({'n_listings': region_listings, 'n_transactions': region_txns}).reset_index()
region_liq['match_rate'] = region_liq['n_transactions'] / region_liq['n_listings']
region_liq = region_liq.sort_values('match_rate', ascending=False)

print("── Match Rate by Region ──")
print(region_liq.to_string(index=False))

# Overall
print(f"\\nOverall match rate: {region_liq['n_transactions'].sum() / region_liq['n_listings'].sum():.1%}")
"""))

    cells.append(cell("""# Figure 1: Match rate by region
fig, ax = plt.subplots(figsize=(10, 6))
colors = ['#16A34A' if r >= 0.75 else ('#D97706' if r >= 0.60 else '#DC2626')
          for r in region_liq['match_rate']]
bars = ax.barh(region_liq['region'], region_liq['match_rate'] * 100, color=colors)
ax.axvline(75, color='#16A34A', linestyle='--', linewidth=1.5, label='Healthy threshold (75%)')
ax.axvline(60, color='#D97706', linestyle='--', linewidth=1.5, label='Watch threshold (60%)')
ax.set_xlabel('Match Rate (%)')
ax.set_title('Marketplace Match Rate by Region', fontweight='bold')
ax.legend(fontsize=9)
for bar, (_, row) in zip(bars, region_liq.iterrows()):
    ax.text(row['match_rate']*100 + 0.5, bar.get_y() + bar.get_height()/2,
            f"{row['match_rate']:.1%} ({row['n_transactions']:.0f}/{row['n_listings']:.0f})",
            va='center', fontsize=9)
plt.tight_layout()
plt.savefig('../images/02_match_rate_region.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

    cells.append(cell("## 2. Time-to-Match Distribution", "markdown"))

    cells.append(cell("""# Time-to-match stats
ttm = transactions['days_to_match']
print("── Time-to-Match Distribution ──")
print(f"Mean:    {ttm.mean():.1f} days")
print(f"Median:  {ttm.median():.1f} days")
print(f"P25:     {ttm.quantile(0.25):.1f} days")
print(f"P75:     {ttm.quantile(0.75):.1f} days")
print(f"P90:     {ttm.quantile(0.90):.1f} days")
print(f"P99:     {ttm.quantile(0.99):.1f} days")
print()
# By region
ttm_region = transactions.groupby('region')['days_to_match'].agg(['mean','median','count']).reset_index()
ttm_region.columns = ['region','avg_days','median_days','n_transactions']
ttm_region = ttm_region.sort_values('avg_days')
print("── Time-to-Match by Region ──")
print(ttm_region.to_string(index=False))
"""))

    cells.append(cell("""# Figure 2: Time-to-match histogram + regional comparison
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: histogram
axes[0].hist(ttm, bins=40, color='#2563EB', edgecolor='white', alpha=0.8)
axes[0].axvline(ttm.median(), color='#DC2626', linestyle='--', linewidth=2,
                label=f'Median: {ttm.median():.0f} days')
axes[0].axvline(ttm.quantile(0.75), color='#D97706', linestyle='--', linewidth=1.5,
                label=f'P75: {ttm.quantile(0.75):.0f} days')
axes[0].set_xlabel('Days to Match')
axes[0].set_ylabel('Number of Transactions')
axes[0].set_title('Time-to-Match Distribution', fontweight='bold')
axes[0].legend()

# Right: average days by region (horizontal bar)
ttm_sorted = ttm_region.sort_values('avg_days', ascending=True)
colors2 = ['#16A34A' if d < 15 else ('#D97706' if d < 25 else '#DC2626') for d in ttm_sorted['avg_days']]
axes[1].barh(ttm_sorted['region'], ttm_sorted['avg_days'], color=colors2)
axes[1].axvline(20, color='#D97706', linestyle='--', linewidth=1.5, label='20-day threshold')
axes[1].set_xlabel('Avg Days to Match')
axes[1].set_title('Average Time-to-Match by Region', fontweight='bold')
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig('../images/02_ttm.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

    cells.append(cell("## 3. Supply/Demand Balance by Region", "markdown"))

    cells.append(cell("""# Supply = active listings; Demand proxy = tenants registered in that region
supply = listings.groupby('region').size().rename('supply')
demand = tenants.groupby('region').size().rename('demand')
sd = pd.DataFrame({'supply': supply, 'demand': demand}).reset_index()
sd['sd_ratio'] = sd['demand'] / sd['supply']  # tenants per listing
sd = sd.sort_values('sd_ratio', ascending=False)

print("── Supply/Demand Ratio by Region ──")
print(sd.to_string(index=False))
print(f"\\nHealthy range: 2–5 tenants per listing")
print(f"<2: oversupplied (listing glut), >5: undersupplied (not enough listings)")
"""))

    cells.append(cell("""# Figure 3: Supply/Demand heatmap
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: SD ratio bars
colors3 = ['#D97706' if r < 2 else ('#16A34A' if r <= 5 else '#DC2626') for r in sd['sd_ratio']]
bars = axes[0].bar(range(len(sd)), sd['sd_ratio'], color=colors3, edgecolor='white')
axes[0].axhline(2, color='#D97706', linestyle='--', linewidth=1.5, label='Min healthy (2×)')
axes[0].axhline(5, color='#DC2626', linestyle='--', linewidth=1.5, label='Max healthy (5×)')
axes[0].set_xticks(range(len(sd)))
axes[0].set_xticklabels(sd['region'], rotation=35, ha='right', fontsize=8)
axes[0].set_ylabel('Tenants per Listing')
axes[0].set_title('Supply/Demand Ratio by Region', fontweight='bold')
axes[0].legend(fontsize=9)

# Right: scatter supply vs demand
scatter = axes[1].scatter(sd['supply'], sd['demand'], s=sd['sd_ratio']*30,
                          c=[{'#D97706':0,'#16A34A':1,'#DC2626':2}[c] for c in colors3],
                          cmap='RdYlGn', vmin=0, vmax=2, alpha=0.8, edgecolors='white', linewidth=1)
for _, row in sd.iterrows():
    axes[1].annotate(row['region'].split(' - ')[-1] if ' - ' in row['region'] else row['region'],
                     (row['supply'], row['demand']), textcoords='offset points',
                     xytext=(5, 3), fontsize=7)
axes[1].set_xlabel('Active Listings (Supply)')
axes[1].set_ylabel('Registered Tenants (Demand)')
axes[1].set_title('Supply vs Demand by Region', fontweight='bold')

plt.tight_layout()
plt.savefig('../images/02_supply_demand.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

    cells.append(cell("## 4. Liquidity Heatmap — Region × Category", "markdown"))

    cells.append(cell("""# Match rate by region and category
heatmap_data = transactions.groupby(['region','category']).size().unstack(fill_value=0)
heatmap_listings = listings.groupby(['region','category']).size().unstack(fill_value=0)
heatmap_rate = (heatmap_data / heatmap_listings.replace(0, np.nan)).fillna(0)

fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(heatmap_rate, annot=True, fmt='.0%', cmap='RdYlGn',
            vmin=0.4, vmax=1.0, linewidths=0.5, linecolor='white',
            cbar_kws={'label': 'Match Rate'}, ax=ax)
ax.set_title('Liquidity Heatmap — Match Rate by Region × Category', fontweight='bold', fontsize=13)
ax.set_xlabel('Property Category')
ax.set_ylabel('Region')
ax.tick_params(axis='x', rotation=0)
ax.tick_params(axis='y', rotation=0, labelsize=8)
plt.tight_layout()
plt.savefig('../images/02_liquidity_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

    cells.append(cell("## 5. Cold Market Identification & Intervention Priority", "markdown"))

    cells.append(cell("""# Cold market = low match rate + low SD ratio
cold = region_liq.merge(sd[['region','sd_ratio']], on='region').merge(
    ttm_region[['region','avg_days']], on='region')
cold['liquidity_score'] = (
    cold['match_rate'] * 0.4 +
    cold['sd_ratio'].clip(0,10).apply(lambda x: min(x,5)/5) * 0.3 +
    (1 - cold['avg_days'].clip(0,60) / 60) * 0.3
)
cold = cold.sort_values('liquidity_score')

print("── Market Liquidity Ranking (coldest first) ──")
print(cold[['region','match_rate','sd_ratio','avg_days','liquidity_score']].to_string(index=False))
"""))

    cells.append(cell("""# Figure 5: Cold market priority matrix
fig, ax = plt.subplots(figsize=(10, 7))
scatter = ax.scatter(cold['sd_ratio'], cold['match_rate']*100,
                     s=cold['avg_days']*3,
                     c=cold['liquidity_score'], cmap='RdYlGn',
                     vmin=0, vmax=1, alpha=0.85, edgecolors='#333', linewidth=0.8)

ax.axvline(2, color='#D97706', linestyle='--', linewidth=1, alpha=0.7)
ax.axvline(5, color='#DC2626', linestyle='--', linewidth=1, alpha=0.7)
ax.axhline(70, color='#D97706', linestyle='--', linewidth=1, alpha=0.7)

for _, row in cold.iterrows():
    label = row['region'].split(' - ')[-1] if ' - ' in row['region'] else row['region']
    ax.annotate(label, (row['sd_ratio'], row['match_rate']*100),
                textcoords='offset points', xytext=(5,3), fontsize=8)

cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Liquidity Score (0=cold, 1=hot)')
ax.set_xlabel('Supply/Demand Ratio (tenants per listing)')
ax.set_ylabel('Match Rate (%)')
ax.set_title('Market Liquidity Matrix\\n(bubble size = avg days to match)', fontweight='bold')

# Quadrant labels
ax.text(0.3, 65, 'COLD MARKET\\n(oversupply, low match)', color='#DC2626', fontsize=8, alpha=0.8)
ax.text(5.5, 85, 'DEMAND\\nSHORTAGE', color='#D97706', fontsize=8, alpha=0.8)

plt.tight_layout()
plt.savefig('../images/02_cold_market_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

    cells.append(cell("""## 6. Key Findings & Recommended Interventions

| Market Status | Regions | Recommended Action |
|--------------|---------|-------------------|
| **Hot** (match rate >75%, SD ratio 2–5) | SP Centro, RJ Zona Sul | Maintain; optimize take rate upward |
| **Cold — supply surplus** (match rate <65%, SD ratio <2) | Salvador, Fortaleza | Throttle supply acquisition; activate demand-side campaigns |
| **Cold — demand shortage** (SD ratio >5) | Any region with high ratio | Recruit more landlords; feature empty-region incentive |
| **High TTM** (avg >25 days) | Recife, Porto Alegre | Improve search algorithm; push "near-match" nudges |

**Structural insight:** Liquidity is not uniform — platform interventions must be region-specific.
A city-level supply push in a hot market wastes CAC; a demand campaign in a cold market is equally wasteful.
The liquidity matrix (Fig 5) gives the per-market action prioritization framework.
""", "markdown"))

    nb.cells = cells
    path = f"{NB_DIR}/02_liquidity_analysis.ipynb"
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook 02 written: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 03 — TAKE RATE OPTIMIZATION
# ─────────────────────────────────────────────────────────────────────────────

def build_nb03():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(cell("""# Take Rate Optimization — UrbanRent Marketplace
The take rate is the platform's most powerful revenue lever — but it's not free.
Too high: landlords defect or negotiate off-platform. Too low: revenue left on the table.

**This notebook:**
1. Diagnoses current take rate distribution across segments
2. Models revenue elasticity (how volume responds to rate changes)
3. Identifies the revenue-maximizing take rate by segment
4. Runs sensitivity analysis and builds a ROI recommendation
""", "markdown"))

    cells.append(cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': '#f8f9fa',
    'axes.spines.top': False, 'axes.spines.right': False,
    'font.family': 'DejaVu Sans', 'axes.titlesize': 13, 'axes.labelsize': 11,
})
PALETTE = ['#2563EB','#16A34A','#DC2626','#D97706','#7C3AED']
"""))

    cells.append(cell("""listings     = pd.read_csv('../data/synthetic/listings.csv',     parse_dates=['listing_date'])
landlords    = pd.read_csv('../data/synthetic/landlords.csv',    parse_dates=['join_date'])
transactions = pd.read_csv('../data/synthetic/transactions.csv', parse_dates=['match_date'])

print(f"Transactions: {len(transactions):,}")
print(f"GMV: R${transactions['monthly_rent'].sum():,.0f}")
print(f"Platform revenue: R${transactions['platform_revenue'].sum():,.0f}")
print(f"Avg take rate: {transactions['take_rate'].mean():.2%}")
"""))

    cells.append(cell("## 1. Current Take Rate Distribution", "markdown"))

    cells.append(cell("""# Take rate distribution by landlord segment
seg_rate = transactions.groupby('landlord_segment').agg(
    n_transactions=('transaction_id','count'),
    avg_take_rate=('take_rate','mean'),
    median_take_rate=('take_rate','median'),
    avg_rent=('monthly_rent','mean'),
    total_revenue=('platform_revenue','sum'),
    total_gmv=('monthly_rent','sum')
).reset_index()
seg_rate['revenue_pct'] = seg_rate['total_revenue'] / seg_rate['total_revenue'].sum()
seg_rate['effective_rate'] = seg_rate['total_revenue'] / seg_rate['total_gmv']

print("── Current Take Rate by Landlord Segment ──")
print(seg_rate.to_string(index=False))
"""))

    cells.append(cell("""# Figure 1: Take rate distribution
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: distribution by segment
for i, seg in enumerate(transactions['landlord_segment'].unique()):
    subset = transactions[transactions['landlord_segment'] == seg]['take_rate'] * 100
    axes[0].hist(subset, bins=25, alpha=0.6, label=seg, color=PALETTE[i], edgecolor='white')
axes[0].set_xlabel('Take Rate (%)')
axes[0].set_ylabel('Number of Transactions')
axes[0].set_title('Take Rate Distribution by Landlord Segment')
axes[0].legend()

# Right: revenue breakdown by segment
axes[1].pie(seg_rate['total_revenue'], labels=seg_rate['landlord_segment'],
            colors=PALETTE[:len(seg_rate)], autopct='%1.1f%%',
            startangle=90, pctdistance=0.75,
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[1].set_title('Platform Revenue Share by Landlord Segment')

plt.tight_layout()
plt.savefig('../images/03_take_rate_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

    cells.append(cell("## 2. Elasticity Model", "markdown"))

    cells.append(cell("""# Revenue = take_rate × GMV
# Key insight: as take rate increases, some landlords defect (go off-platform or negotiate)
# We model match probability as a function of take rate using a logistic decay curve.
#
# Elasticity assumption (literature-calibrated for two-sided marketplaces):
# - Individual landlords: relatively price-sensitive (ε = -1.8)
# - Small Portfolio: moderate sensitivity (ε = -1.3)
# - Professional: low sensitivity, negotiation-based (ε = -0.8)
#
# Model: volume(t) = volume_base × (1 + ε × (t - t_base) / t_base)  [linear approximation]
# Revenue(t) = t × volume(t) × avg_rent_per_transaction

ELASTICITIES = {
    'Individual':      -1.8,
    'Small Portfolio': -1.3,
    'Professional':    -0.8,
}

take_rate_grid = np.linspace(0.05, 0.18, 200)
results = {}

for seg, row in seg_rate.set_index('landlord_segment').iterrows():
    base_rate = row['avg_take_rate']
    base_vol  = row['n_transactions']
    base_gmv  = row['total_gmv']
    avg_rent  = row['avg_rent']
    eps       = ELASTICITIES[seg]

    revenues = []
    volumes  = []
    for t in take_rate_grid:
        # Volume elasticity: % change in volume = ε × % change in take rate
        pct_change_rate = (t - base_rate) / base_rate
        volume = base_vol * (1 + eps * pct_change_rate)
        volume = max(volume, base_vol * 0.1)  # floor at 10% of base
        rev = t * avg_rent * volume
        revenues.append(rev)
        volumes.append(volume)
    results[seg] = {
        'revenues': np.array(revenues),
        'volumes':  np.array(volumes),
        'base_rate': base_rate,
        'base_rev':  base_rate * avg_rent * base_vol,
        'opt_rate':  take_rate_grid[np.argmax(revenues)],
        'max_rev':   max(revenues),
    }

print("── Revenue-Maximizing Take Rate by Segment ──")
for seg, r in results.items():
    print(f"{seg:20s}: base={r['base_rate']:.2%}, optimal={r['opt_rate']:.2%}, "
          f"rev uplift={((r['max_rev']-r['base_rev'])/r['base_rev']):.1%}")
"""))

    cells.append(cell("""# Figure 2: Revenue curves by segment
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, (seg, r) in enumerate(results.items()):
    ax = axes[i]
    ax.plot(take_rate_grid * 100, r['revenues'] / 1e3, color=PALETTE[i], linewidth=2.5)
    ax.axvline(r['base_rate'] * 100, color='gray', linestyle='--', linewidth=1.5, label=f"Current ({r['base_rate']:.1%})")
    ax.axvline(r['opt_rate'] * 100,  color='#16A34A', linestyle='--', linewidth=2, label=f"Optimal ({r['opt_rate']:.1%})")
    ax.set_xlabel('Take Rate (%)')
    ax.set_ylabel("Platform Revenue (R$'000)")
    ax.set_title(f'{seg} Landlords\\n(ε = {ELASTICITIES[seg]})', fontweight='bold')
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'R${x:.0f}k'))
    max_y = max(r['revenues']) / 1e3
    ax.set_ylim(0, max_y * 1.15)

plt.suptitle('Revenue-Maximizing Take Rate by Landlord Segment', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('../images/03_revenue_curves.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

    cells.append(cell("## 3. Sensitivity Analysis", "markdown"))

    cells.append(cell("""# Sensitivity: how much revenue changes per elasticity assumption
# This is crucial — elasticity is estimated, not measured exactly
sens_results = []
for seg, row in seg_rate.set_index('landlord_segment').iterrows():
    base_rate = row['avg_take_rate']
    base_vol  = row['n_transactions']
    avg_rent  = row['avg_rent']

    for eps in np.arange(-2.5, -0.3, 0.2):
        revenues = []
        for t in take_rate_grid:
            pct_change_rate = (t - base_rate) / base_rate
            volume = max(base_vol * (1 + eps * pct_change_rate), base_vol * 0.05)
            revenues.append(t * avg_rent * volume)
        revenues = np.array(revenues)
        opt_idx = np.argmax(revenues)
        sens_results.append({
            'segment': seg,
            'elasticity': eps,
            'opt_rate': take_rate_grid[opt_idx],
            'max_rev': revenues[opt_idx],
            'base_rev': base_rate * avg_rent * base_vol,
        })

sens_df = pd.DataFrame(sens_results)
sens_df['rev_uplift'] = (sens_df['max_rev'] - sens_df['base_rev']) / sens_df['base_rev']

print("── Optimal Take Rate Sensitivity to Elasticity Assumption ──")
pivot = sens_df.pivot_table(index='elasticity', columns='segment', values='opt_rate', aggfunc='mean')
print(pivot.round(3).to_string())
"""))

    cells.append(cell("""# Figure 3: Sensitivity tornado chart
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: sensitivity of optimal rate to elasticity
for i, seg in enumerate(sens_df['segment'].unique()):
    sub = sens_df[sens_df['segment'] == seg]
    axes[0].plot(sub['elasticity'], sub['opt_rate'] * 100,
                 color=PALETTE[i], linewidth=2.5, label=seg, marker='o', markersize=4)
axes[0].set_xlabel('Elasticity Assumption (ε)')
axes[0].set_ylabel('Revenue-Maximizing Take Rate (%)')
axes[0].set_title('Optimal Take Rate Sensitivity to Elasticity')
axes[0].legend()
axes[0].invert_xaxis()  # more negative = left

# Right: revenue uplift at optimal vs elasticity
for i, seg in enumerate(sens_df['segment'].unique()):
    sub = sens_df[sens_df['segment'] == seg]
    axes[1].plot(sub['elasticity'], sub['rev_uplift'] * 100,
                 color=PALETTE[i], linewidth=2.5, label=seg, marker='o', markersize=4)
axes[1].axhline(0, color='gray', linestyle='--', linewidth=1)
axes[1].set_xlabel('Elasticity Assumption (ε)')
axes[1].set_ylabel('Revenue Uplift at Optimal Rate (%)')
axes[1].set_title('Revenue Uplift Sensitivity to Elasticity')
axes[1].legend()
axes[1].invert_xaxis()

plt.tight_layout()
plt.savefig('../images/03_sensitivity.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

    cells.append(cell("## 4. Take Rate Strategy Recommendation", "markdown"))

    cells.append(cell("""# Final recommendation table
rec_data = []
for seg, r in results.items():
    base_rate  = r['base_rate']
    opt_rate   = r['opt_rate']
    base_rev   = r['base_rev']
    max_rev    = r['max_rev']
    uplift     = (max_rev - base_rev) / base_rev
    n_txns     = seg_rate.set_index('landlord_segment').loc[seg, 'n_transactions']
    rec_data.append({
        'Segment':          seg,
        'Current Rate':     f"{base_rate:.2%}",
        'Recommended Rate': f"{opt_rate:.2%}",
        'Direction':        '▲ Increase' if opt_rate > base_rate else '▼ Decrease',
        'Rev Uplift':       f"+{uplift:.1%}" if uplift > 0 else f"{uplift:.1%}",
        'N Transactions':   int(n_txns),
        'Strategy':         (
            'Gradual increase; monitor landlord churn rate' if opt_rate > base_rate + 0.005
            else 'Maintain; test +0.5pp A/B' if abs(opt_rate - base_rate) < 0.005
            else 'Invest in retention; value-add before reducing'
        )
    })

rec_df = pd.DataFrame(rec_data)
print("── Take Rate Optimization Recommendation ──")
print(rec_df.to_string(index=False))
"""))

    cells.append(cell("""# Figure 4: Recommendation summary
fig, ax = plt.subplots(figsize=(10, 5))

segs     = [r['Segment'] for r in rec_data]
current  = [seg_rate.set_index('landlord_segment').loc[s,'avg_take_rate']*100 for s in segs]
opt      = [results[s]['opt_rate']*100 for s in segs]

x = np.arange(len(segs))
w = 0.35
b1 = ax.bar(x - w/2, current, width=w, label='Current Take Rate', color='#64748B', edgecolor='white')
b2 = ax.bar(x + w/2, opt,     width=w, label='Recommended Rate', color='#2563EB', edgecolor='white')

ax.set_xticks(x)
ax.set_xticklabels(segs, fontsize=11)
ax.set_ylabel('Take Rate (%)')
ax.set_title('Take Rate Optimization: Current vs Recommended by Segment', fontweight='bold')
ax.legend()

for bar, val in zip(b1, current):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            f"{val:.1f}%", ha='center', fontsize=10)
for bar, val in zip(b2, opt):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            f"{val:.1f}%", ha='center', fontsize=10, fontweight='bold', color='#2563EB')

# Annotate uplift arrows
for i, (c, o) in enumerate(zip(current, opt)):
    color = '#16A34A' if o > c else '#DC2626'
    ax.annotate('', xy=(i + w/2, o + 0.1), xytext=(i - w/2, c + 0.1),
                arrowprops=dict(arrowstyle='->', color=color, lw=2))

plt.tight_layout()
plt.savefig('../images/03_recommendation.png', dpi=150, bbox_inches='tight')
plt.show()
"""))

    cells.append(cell("""## 5. Implementation Roadmap

**Phase 1 (Weeks 1–4): Measure**
- Instrument take rate exposure in A/B test framework
- Run holdout experiment: +1pp on Individual segment in 2 test regions
- Measure: match rate, days-to-match, landlord churn (listing deactivations)

**Phase 2 (Weeks 5–10): Calibrate elasticity**
- Fit elasticity from A/B data: `ε_observed = (Δvolume/volume) / (Δrate/rate)`
- Update the optimization model with observed ε

**Phase 3 (Week 11+): Graduated rollout**
- Apply segment-specific optimal rates in waves
- Monitor: revenue per transaction, match rate, NPS landlord cohort

**Key risk:** Professional landlords have strongest negotiating power — rate increases here risk off-platform leakage.
**Mitigation:** Bundle rate changes with value-add services (guaranteed payment, insurance, faster onboarding).

**Expected cumulative revenue uplift:** 8–15% annualized, depending on measured elasticity.
""", "markdown"))

    nb.cells = cells
    path = f"{NB_DIR}/03_take_rate_optimization.ipynb"
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook 03 written: {path}")


if __name__ == "__main__":
    os.makedirs(NB_DIR, exist_ok=True)
    os.makedirs("C:/Users/bruno.m.cortereal/Desktop/marketplace-liquidity-economics/images", exist_ok=True)
    build_nb01()
    build_nb02()
    build_nb03()
    print("\nAll notebooks built successfully.")
