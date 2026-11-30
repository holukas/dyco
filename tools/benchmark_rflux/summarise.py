"""Summarise the benchmark results.

Usage: python summarise.py <results_dir>

Prints the timings and the speedups worked out for each half hour, and writes
summary_per_halfhour.csv.
"""
import sys
from pathlib import Path

import pandas as pd

R = Path(sys.argv[1])
d1 = pd.read_csv(R / 'dyco_1thread.csv').set_index('chunk')
dd = pd.read_csv(R / 'dyco_defaultthreads.csv').set_index('chunk')
r15 = pd.read_csv(R / 'rflux_15.csv').set_index('chunk')
r1 = pd.read_csv(R / 'rflux_1.csv').set_index('chunk')
t = pd.DataFrame({'dyco_1t': d1.elapsed_s, 'dyco_def': dd.elapsed_s,
                  'rflux_15c': r15.elapsed_s, 'rflux_1c': r1.elapsed_s})
t['site'] = t.index.str[:3]
t['x_core'] = t.rflux_1c / t.dyco_1t
t['x_15c'] = t.rflux_15c / t.dyco_1t


def q(s):
    return (f'{s.median():.2f} [{s.quantile(.25):.2f}-{s.quantile(.75):.2f}] '
            f'({s.min():.2f}-{s.max():.2f})')


pd.set_option('display.width', 200)
print('half hours:', len(t))
print('\nseconds per half hour (and speedups), median [IQR] (min-max)')
for c in ['dyco_1t', 'dyco_def', 'rflux_1c', 'rflux_15c', 'x_core', 'x_15c']:
    print(f'  {c:10s} {q(t[c])}')
print('\nby site, median')
print(t.groupby('site')[['dyco_1t', 'rflux_1c', 'rflux_15c', 'x_core', 'x_15c']].median().round(2))
print('\ntotal for all half hours [s]:',
      t[['dyco_1t', 'dyco_def', 'rflux_1c', 'rflux_15c']].sum().round(1).to_dict())
for n in (4, 8, 15):
    p = R / f'dyco_pool{n}.csv'
    if p.exists():
        w = pd.read_csv(p).pool_wall_s.iloc[0]
        print(f'dyco pool of {n:2d}: {w:.1f} s for {len(t)} half hours = {w / len(t):.3f} s each')

lag = pd.DataFrame({'dyco': d1.tlag_s, 'rflux': r15.pwb_s, 'rflux_1c': r1.pwb_s})
diff = (lag.dyco - lag.rflux).abs()
print(f'\nlag, dyco vs RFlux: identical in {(diff < 1e-9).sum()}/{len(lag)}, '
      f'within 0.1 s in {(diff <= .1001).sum()}, largest difference {diff.max():.2f} s')
print(f'lag, RFlux 15 vs 1 core: identical in '
      f'{((lag.rflux - lag.rflux_1c).abs() < 1e-9).sum()}/{len(lag)}')
print(lag.assign(diff=diff)[diff > .1001])
t.round(3).to_csv(R / 'summary_per_halfhour.csv')
