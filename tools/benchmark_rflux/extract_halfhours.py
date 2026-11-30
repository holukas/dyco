"""Cut complete 30-min CH4 half hours from raw files of four sites for the speed benchmark.

Usage: python extract_halfhours.py <raw_root> <out_dir>

<raw_root> is the root of the ETH Grassland Sciences raw-data archive (the Z: drive on the group's
PCs); the data are not public. Four files are picked evenly across each site's period and three
half hours (hours 0, 2 and 4 of the 6-h file) cut from each. A half hour with any missing value is
skipped, because RFlux's tlag_detection() does not handle gaps. w is double-rotated as `dyco fdl`
does it. Each half hour is written as a CSV with the columns scalar, tsonic and w.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dyco.rotation import WindDoubleRotation

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

# site: (sonic id, first day, last day, raw-file folders below <raw_root>)
SITES = {
    'OE2': ('R350-B', '20221003', '20230715', [
        'CH-OE2_Oensingen/20_ec_fluxes/2022/raw_data_ascii/CH-OE2_2022_2_BICO-20231214-182427/raw_data_ascii',
        'CH-OE2_Oensingen/20_ec_fluxes/2023/raw_data_ascii/CH-OE2_2023_1_BICO-20231222-104017/raw_data_ascii']),
    'AES': ('R350-A', '20200510', '20200915', [
        'CH-AES_Aeschi/20_ec_fluxes/2020/raw_data_ascii/CH-AES_2020_2-3-4_BICO-20210223-180025/raw_data_ascii',
        'CH-AES_Aeschi/20_ec_fluxes/2020/raw_data_ascii/CH-AES_2020_5-6_BICO-20210223-180426/raw_data_ascii']),
    'TAN': ('HS50-A', '20231017', '20240725', [
        'CH-TAN_Taenikon/20_ec_fluxes/2023/raw_data_ascii/CH-TAN_2023_BICO-20250122-153156/raw_data_ascii',
        'CH-TAN_Taenikon/20_ec_fluxes/2024/raw_data_ascii/CH-TAN_2024_BICO-20250122-152853/raw_data_ascii']),
    'FOR': ('HS50-A', '20250502', '20260921', [
        'CH-FOR_Forel/20_ec_fluxes/2025/raw_data_ascii/CH-FOR_Maize_BICO-20260407-175316/raw_data_ascii',
        'CH-FOR_Forel/20_ec_fluxes/2026/raw_data_ascii/CH-FOR_Wheat_BICO-20261021-165424/raw_data_ascii']),
}
N_FILES = 4
HH = 36000            # records in a half hour at 20 Hz
OFFSETS = (0, 4, 8)   # half hours 0, 4 and 8 of a 6-h file


def start(f: Path) -> str:
    return re.search(r'\d{12}', f.name).group()


rows = []
for site, (son, first, last, folders) in SITES.items():
    files = sorted(f for d in folders for f in (RAW / d).glob('*.csv.gz')
                   if first <= start(f)[:8] <= last)
    idx = np.linspace(0, len(files) - 1, N_FILES + 2).round().astype(int)[1:-1]
    cols = [f'U_[{son}]', f'V_[{son}]', f'W_[{son}]', f'T_SONIC_[{son}]', 'CH4_DRY_[LGR-A]']
    for f in (files[i] for i in idx):
        df = pd.read_csv(f, skiprows=[1, 2], usecols=cols)
        for k in OFFSETS:
            c = (df.iloc[k * HH:(k + 1) * HH].apply(pd.to_numeric, errors='coerce')
                 .replace(-9999, np.nan))
            ok = len(c) == HH and bool(c.notna().all().all())
            name = f'{site}_{start(f)}_hh{k}'
            rows.append((name, f.name, ok))
            print(name, 'ok' if ok else 'skipped: gaps or short', flush=True)
            if not ok:
                continue
            c = c.reset_index(drop=True)
            wr = WindDoubleRotation(u=c[cols[0]], v=c[cols[1]], w=c[cols[2]])
            (pd.DataFrame({'scalar': c['CH4_DRY_[LGR-A]'], 'tsonic': c[cols[3]], 'w': wr.w2})
             .round(6).to_csv(OUT / f'{name}.csv', index=False))

pd.DataFrame(rows, columns=['chunk', 'file', 'complete']).to_csv(OUT / 'extract_log.txt', index=False)
