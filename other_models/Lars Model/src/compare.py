"""Step 5: compare the results of steps 3 and 4."""
import pandas as pd

from environment import ROOT

table = pd.concat([pd.read_csv(ROOT / 'results' / name) for name in ('ours.csv', 'others.csv')])
table.to_csv(ROOT / 'results' / 'comparison.csv', index=False)

for column, title in [('cost_per_day', 'Total cost per day'),
                      ('holding', 'Holding cost per day'),
                      ('backlog', 'Backlog penalty per day'),
                      ('ordering', 'Ordering cost per day'),
                      ('fill_rate', 'Fill rate'),
                      ('bullwhip_store', 'Bullwhip, store'),
                      ('bullwhip_warehouse', 'Bullwhip, warehouse'),
                      ('bullwhip_factory', 'Bullwhip, factory')]:
    print(f'\n{title}')
    print(table.pivot(index='method', columns='sku', values=column).round(3).to_string())