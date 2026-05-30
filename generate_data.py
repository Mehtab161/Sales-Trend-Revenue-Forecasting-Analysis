import pandas as pd
import numpy as np

np.random.seed(42)

categories = ['Electronics', 'Clothing', 'Home & Kitchen', 'Sports', 'Books']
months = pd.date_range(start='2021-01-01', end='2023-12-01', freq='MS')

rows = []
# Base monthly revenue per category with trend + seasonality + noise
params = {
    'Electronics':    {'base': 120000, 'trend': 800,  'season': [0.85,0.80,0.90,0.95,1.00,0.95,0.90,1.00,1.05,1.10,1.30,1.50], 'return_rate': 0.14},
    'Clothing':       {'base': 95000,  'trend': 500,  'season': [0.80,0.82,0.95,1.10,1.05,1.00,0.85,0.90,1.10,1.05,1.15,1.25], 'return_rate': 0.18},
    'Home & Kitchen': {'base': 70000,  'trend': 400,  'season': [0.90,0.88,0.95,1.05,1.10,1.00,0.85,0.90,1.00,1.05,1.10,1.20], 'return_rate': 0.08},
    'Sports':         {'base': 45000,  'trend': 300,  'season': [0.80,0.82,1.00,1.15,1.25,1.30,1.20,1.10,1.00,0.90,0.85,0.85], 'return_rate': 0.10},
    'Books':          {'base': 30000,  'trend': 150,  'season': [0.95,0.90,0.95,0.95,1.00,0.95,0.95,1.00,1.05,1.00,1.10,1.20], 'return_rate': 0.04},
}

for i, month in enumerate(months):
    for cat, p in params.items():
        season_factor = p['season'][month.month - 1]
        # Q3 dip (Jul-Sep) amplified
        if month.month in [7, 8, 9]:
            season_factor *= 0.84
        trend_val = p['base'] + p['trend'] * i
        revenue = trend_val * season_factor * np.random.uniform(0.95, 1.05)
        units = int(revenue / np.random.uniform(35, 120))
        rows.append({
            'date': month,
            'category': cat,
            'revenue': round(revenue, 2),
            'units_sold': units,
            'return_rate': round(p['return_rate'] + np.random.uniform(-0.02, 0.02), 3),
            'avg_order_value': round(revenue / units, 2)
        })

df = pd.DataFrame(rows)
df.to_csv('data/sales_data.csv', index=False)
print(f"Generated {len(df)} records across {df['category'].nunique()} categories")
print(df.groupby('category')['revenue'].sum().sort_values(ascending=False).apply(lambda x: f"${x:,.0f}"))
