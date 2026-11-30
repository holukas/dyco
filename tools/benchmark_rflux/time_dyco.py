"""Time dyco's PWB on every half hour in a folder.

Usage:
    python time_dyco.py serial <chunk_dir> <out_csv>
    python time_dyco.py pool <chunk_dir> <out_csv> <workers>

serial: each half hour is run 3 times after one warm-up run, and the median is kept.
pool:   all half hours run once through a process pool of <workers>, and the total wall time is
        kept. Set OPENBLAS_NUM_THREADS=1 so each worker uses one BLAS thread.

The settings match `dyco fdl` with --lws 0 --uws 10 and time_rflux.R.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

COLS = ['chunk', 'elapsed_s', 'tlag_s', 'hdi_lo_s', 'hdi_hi_s', 'is_reliable']


def run_one(path: Path):
    from dyco.pwb import PreWhiteningBootstrap
    df = pd.read_csv(path)
    p = PreWhiteningBootstrap(df=df, var_w='w', var_scalar='scalar', var_tsonic='tsonic', hz=20,
                              lag_max_s=10.0, n_bootstrap=99, wdt=5, lws=0, uws=10,
                              random_state=42)
    t = time.perf_counter()
    p.run()
    dt = time.perf_counter() - t
    r = p.results
    return path.stem, dt, r['tlag_s'], r['hdi_lo_s'], r['hdi_hi_s'], r['is_reliable']


if __name__ == '__main__':
    mode, cdir, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    chunks = sorted(cdir.glob('*.csv'))
    if mode == 'serial':
        run_one(chunks[0])  # warm-up: imports, FFT plans
        rows = []
        for c in chunks:
            runs = [run_one(c) for _ in range(3)]
            rows.append((c.stem, sorted(r[1] for r in runs)[1], *runs[0][2:]))
            print(c.stem, f'{rows[-1][1]:.2f} s', flush=True)
        pd.DataFrame(rows, columns=COLS).to_csv(out, index=False)
    else:
        n = int(sys.argv[4])
        with ProcessPoolExecutor(n) as ex:
            list(ex.map(run_one, chunks[:n]))  # warm every worker up
            t = time.perf_counter()
            rows = list(ex.map(run_one, chunks))
            wall = time.perf_counter() - t
        df = pd.DataFrame(rows, columns=COLS)
        df['workers'] = n
        df['pool_wall_s'] = wall
        df.to_csv(out, index=False)
        print(f'pool of {n}: {len(chunks)} half hours in {wall:.1f} s', flush=True)
