"""
Sales Trend & Revenue Forecasting Analysis
Author: Mehtab Khan
Description: End-to-end EDA and ARIMA forecasting on 3 years of monthly sales data
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_percentage_error
import warnings
warnings.filterwarnings('ignore')

# ── CONFIG ────────────────────────────────────────────────────────────────────
COLORS = {
    'Electronics':    '#2563EB',
    'Clothing':       '#7C3AED',
    'Home & Kitchen': '#059669',
    'Sports':         '#D97706',
    'Books':          '#DC2626',
    'highlight':      '#1E4FA0',
    'muted':          '#94A3B8',
    'bg':             '#F8FAFC',
    'panel':          '#FFFFFF',
}
sns.set_style('whitegrid')
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.4,
    'figure.facecolor': COLORS['bg'],
    'axes.facecolor': COLORS['panel'],
})

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
df = pd.read_csv('data/sales_data.csv', parse_dates=['date'])
total_records = len(df)
total_revenue = df['revenue'].sum()
print(f"Loaded {total_records} records | Total Revenue: ${total_revenue:,.0f}")

# Aggregate monthly total
monthly = df.groupby('date')['revenue'].sum().reset_index().set_index('date')

# ── ANALYSIS 1: Category revenue share ───────────────────────────────────────
cat_revenue = df.groupby('category')['revenue'].sum().sort_values(ascending=False)
top2_share = cat_revenue.iloc[:2].sum() / cat_revenue.sum() * 100
print(f"\nTop 2 categories drive {top2_share:.1f}% of total revenue")

# ── ANALYSIS 2: Q3 seasonal dip ──────────────────────────────────────────────
df['month'] = df['date'].dt.month
df['quarter'] = df['date'].dt.quarter
df['year'] = df['date'].dt.year

monthly_avg = df.groupby('month')['revenue'].mean()
q3_months = monthly_avg[[7, 8, 9]].mean()
non_q3 = monthly_avg[[1,2,3,4,5,6,10,11,12]].mean()
q3_dip_pct = (non_q3 - q3_months) / non_q3 * 100
print(f"Q3 seasonal dip: {q3_dip_pct:.1f}% below non-Q3 average")

# ── ANALYSIS 3: Return rate by category ──────────────────────────────────────
return_analysis = df.groupby('category').agg(
    avg_return_rate=('return_rate', 'mean'),
    total_revenue=('revenue', 'sum')
).sort_values('total_revenue', ascending=False)
print("\nReturn rate analysis:")
print(return_analysis.to_string())

# ── ANALYSIS 4: YoY growth ───────────────────────────────────────────────────
yoy = df.groupby('year')['revenue'].sum()
yoy_growth = yoy.pct_change() * 100
print(f"\nYoY Revenue Growth: {yoy_growth.dropna().values}")

# ── STL DECOMPOSITION ─────────────────────────────────────────────────────────
stl = STL(monthly['revenue'], period=12, robust=True)
stl_result = stl.fit()
trend_component    = stl_result.trend
seasonal_component = stl_result.seasonal
residual_component = stl_result.resid

# ── ARIMA FORECASTING ─────────────────────────────────────────────────────────
# Train on first 30 months, test on last 6
train = monthly['revenue'].iloc[:30]
test  = monthly['revenue'].iloc[30:]

model = ARIMA(train, order=(1, 1, 1), seasonal_order=(1, 1, 0, 12))
fitted = model.fit()
forecast_result = fitted.forecast(steps=len(test))

mape = mean_absolute_percentage_error(test.values, forecast_result.values) * 100
print(f"\nARIMA MAPE on test set: {mape:.1f}%")

# Forecast next 6 months beyond dataset
full_model = ARIMA(monthly['revenue'], order=(1, 1, 1), seasonal_order=(1, 1, 0, 12))
full_fitted = full_model.fit()
future_forecast = full_fitted.forecast(steps=6)
future_dates = pd.date_range(start='2024-01-01', periods=6, freq='MS')

# ── FIGURE: 6-panel stakeholder dashboard ─────────────────────────────────────
fig = plt.figure(figsize=(18, 14), facecolor=COLORS['bg'])
fig.suptitle(
    'Sales Trend & Revenue Forecasting Analysis  |  2021–2023',
    fontsize=16, fontweight='bold', color='#1E293B', y=0.98
)

gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.32,
                       top=0.93, bottom=0.06, left=0.07, right=0.97)

# ── Panel 1: Monthly revenue trend ───────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(monthly.index, monthly['revenue'] / 1e6,
         color=COLORS['highlight'], linewidth=2.2, zorder=3)
ax1.fill_between(monthly.index, monthly['revenue'] / 1e6,
                 alpha=0.12, color=COLORS['highlight'])

# Annotate Q3 dips
for year in [2021, 2022, 2023]:
    q3_start = pd.Timestamp(f'{year}-07-01')
    q3_end   = pd.Timestamp(f'{year}-09-01')
    ax1.axvspan(q3_start, q3_end, alpha=0.12, color='#EF4444', label='Q3 dip' if year == 2021 else '')

ax1.set_title('Monthly Total Revenue with Q3 Seasonal Dip Highlighted',
              fontweight='bold', fontsize=11, pad=8)
ax1.set_ylabel('Revenue ($M)', fontsize=9)
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:.1f}M'))
ax1.legend(fontsize=8)
ax1.annotate(f'Recurring Q3 dip\n~{q3_dip_pct:.0f}% below avg',
             xy=(pd.Timestamp('2022-08-01'), monthly.loc['2022-08-01', 'revenue'] / 1e6),
             xytext=(pd.Timestamp('2022-03-01'), monthly['revenue'].max() / 1e6 * 0.88),
             arrowprops=dict(arrowstyle='->', color='#EF4444', lw=1.4),
             fontsize=8.5, color='#EF4444', fontweight='bold')

# ── Panel 2: Revenue share by category ───────────────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])
colors_list = [COLORS[c] for c in cat_revenue.index]
bars = ax2.barh(cat_revenue.index[::-1], cat_revenue.values[::-1] / 1e6,
                color=colors_list[::-1], edgecolor='none', height=0.6)
for bar, val in zip(bars, cat_revenue.values[::-1]):
    ax2.text(bar.get_width() + 0.03, bar.get_y() + bar.get_height() / 2,
             f'${val/1e6:.2f}M', va='center', fontsize=8.5, color='#334155')
ax2.set_title('Total Revenue by Category (3 Years)',
              fontweight='bold', fontsize=11, pad=8)
ax2.set_xlabel('Revenue ($M)', fontsize=9)
ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:.1f}M'))
# Annotate top 2 share
ax2.text(0.97, 0.05, f'Top 2 categories\n= {top2_share:.1f}% of revenue',
         transform=ax2.transAxes, ha='right', fontsize=8.5,
         color=COLORS['highlight'], fontweight='bold',
         bbox=dict(boxstyle='round,pad=0.3', facecolor='#EFF6FF', edgecolor='#BFDBFE'))

# ── Panel 3: Seasonality heatmap ─────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
pivot = df.pivot_table(values='revenue', index='year', columns='month', aggfunc='sum') / 1e6
month_labels = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
sns.heatmap(pivot, ax=ax3, cmap='Blues', annot=True, fmt='.1f',
            xticklabels=month_labels, linewidths=0.4,
            cbar_kws={'label': 'Revenue ($M)', 'shrink': 0.8}, annot_kws={'size': 7.5})
ax3.set_title('Monthly Revenue Heatmap by Year ($M)',
              fontweight='bold', fontsize=11, pad=8)
ax3.set_xlabel('Month', fontsize=9)
ax3.set_ylabel('Year', fontsize=9)

# ── Panel 4: STL Decomposition ───────────────────────────────────────────────
ax4 = fig.add_subplot(gs[2, 0])
ax4.plot(monthly.index, trend_component / 1e6,
         color=COLORS['highlight'], linewidth=2, label='Trend')
ax4.plot(monthly.index, monthly['revenue'] / 1e6,
         color=COLORS['muted'], linewidth=1, alpha=0.5, label='Actual')
ax4.set_title('STL Trend Component vs Actual Revenue',
              fontweight='bold', fontsize=11, pad=8)
ax4.set_ylabel('Revenue ($M)', fontsize=9)
ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:.1f}M'))
ax4.legend(fontsize=8)

# ── Panel 5: Return rate vs revenue ──────────────────────────────────────────
ax5 = fig.add_subplot(gs[2, 1])
x = return_analysis['total_revenue'] / 1e6
y = return_analysis['avg_return_rate'] * 100
scatter_colors = [COLORS[c] for c in return_analysis.index]
sc = ax5.scatter(x, y, c=scatter_colors, s=160, zorder=3, edgecolors='white', linewidth=1.5)
for i, cat in enumerate(return_analysis.index):
    ax5.annotate(cat, (x.iloc[i], y.iloc[i]),
                 textcoords='offset points', xytext=(8, 4),
                 fontsize=8, color='#334155')
ax5.set_title('Return Rate vs Total Revenue by Category',
              fontweight='bold', fontsize=11, pad=8)
ax5.set_xlabel('Total Revenue ($M)', fontsize=9)
ax5.set_ylabel('Avg Return Rate (%)', fontsize=9)
ax5.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:.1f}M'))
ax5.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0f}%'))
ax5.annotate('High revenue +\nhigh returns = pricing risk',
             xy=(x.iloc[1], y.iloc[1]),
             xytext=(x.iloc[1] - 1.2, y.iloc[1] + 1.5),
             arrowprops=dict(arrowstyle='->', color='#EF4444', lw=1.2),
             fontsize=7.5, color='#EF4444', fontweight='bold')

plt.savefig('outputs/sales_analysis_dashboard.png', dpi=150, bbox_inches='tight')
print("\nDashboard saved → outputs/sales_analysis_dashboard.png")

# ── FIGURE 2: ARIMA Forecast ──────────────────────────────────────────────────
fig2, ax = plt.subplots(figsize=(14, 5), facecolor=COLORS['bg'])
ax.set_facecolor(COLORS['panel'])
ax.plot(monthly.index, monthly['revenue'] / 1e6,
        color=COLORS['highlight'], linewidth=2, label='Actual Revenue', zorder=3)
ax.plot(test.index, forecast_result.values / 1e6,
        color='#F59E0B', linewidth=2, linestyle='--', label=f'ARIMA Test Forecast (MAPE={mape:.1f}%)')
ax.plot(future_dates, future_forecast.values / 1e6,
        color='#10B981', linewidth=2.2, linestyle='--', label='2024 Forecast (6 months)')
ax.fill_between(future_dates,
                future_forecast.values / 1e6 * 0.93,
                future_forecast.values / 1e6 * 1.07,
                alpha=0.15, color='#10B981', label='±7% Confidence Band')
ax.axvline(pd.Timestamp('2023-07-01'), color='#94A3B8', linestyle=':', linewidth=1.2)
ax.text(pd.Timestamp('2023-07-15'), ax.get_ylim()[1] * 0.97,
        'Train / Test split', fontsize=8, color='#64748B')
ax.set_title(f'ARIMA Revenue Forecast  |  Test MAPE: {mape:.1f}%  |  6-Month 2024 Projection',
             fontweight='bold', fontsize=12, pad=10)
ax.set_ylabel('Revenue ($M)', fontsize=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:.1f}M'))
ax.legend(fontsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('outputs/arima_forecast.png', dpi=150, bbox_inches='tight')
print("Forecast chart saved → outputs/arima_forecast.png")

# ── SUMMARY STATS ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("PROJECT SUMMARY STATS (for resume / README)")
print("="*55)
print(f"Total records analysed  : {total_records:,}")
print(f"Total revenue (3 years) : ${total_revenue:,.0f}")
print(f"Categories              : {df['category'].nunique()}")
print(f"Q3 seasonal dip         : {q3_dip_pct:.1f}% below non-Q3 average")
print(f"Top 2 categories share  : {top2_share:.1f}% of total revenue")
print(f"ARIMA test MAPE         : {mape:.1f}%")
print(f"Highest return rate     : {return_analysis['avg_return_rate'].max()*100:.1f}% ({return_analysis['avg_return_rate'].idxmax()})")
print(f"YoY Growth 2021→2022    : {yoy_growth.iloc[1]:.1f}%")
print(f"YoY Growth 2022→2023    : {yoy_growth.iloc[2]:.1f}%")
