# Speed of dyco's PWB against RFlux

These scripts time dyco's `PreWhiteningBootstrap` against RFlux v3.2.0's `tlag_detection()` on the
same half hours, with the same settings. The results and how to read them are in the docs, in
[the PWB method](../../docs/method.md#speed-against-the-reference-implementation).

`results/` holds the run from 30 Nov 2026. It was made on an Intel Core i9-9900 (8 cores, 16
threads, 32 GB) under Windows 11, with Python 3.13, NumPy 2.5 (OpenBLAS), SciPy 1.18, pandas 3.0
and R 4.5.2.

## Settings

Both implementations get the same settings, as in a `dyco fdl` run with `--lws 0 --uws 10`:

- 20 Hz
- 10 s maximum lag
- 99 bootstrap resamples
- smoothing window 5
- search window 0 to 10 s

Only the lag detection is timed. Reading the raw files and rotating the wind are not.

## The data

The half hours are 42 CH<sub>4</sub> half hours from CH-OE2, CH-AES, CH-TAN and CH-FOR. The raw
files are in the ETH Grassland Sciences archive and are not public. To run the benchmark on other
data, write one CSV per half hour with the columns `scalar`, `tsonic` and `w`, where `w` is already
rotated. The half hours must have no gaps, because RFlux does not handle missing values.

## Running it

RFlux needs these R packages: zoo, boot, HDInterval, bayestestR, egcm, pracma, tseries, urca and
xts. egcm is no longer on CRAN; install it from the CRAN archive. Run these commands from the
repository root in PowerShell:

```powershell
uv run python tools/benchmark_rflux/extract_halfhours.py Z:/ bench/chunks
```

```powershell
$env:OPENBLAS_NUM_THREADS = 1
```

```powershell
uv run python tools/benchmark_rflux/time_dyco.py serial bench/chunks bench/results/dyco_1thread.csv
```

```powershell
uv run python tools/benchmark_rflux/time_dyco.py pool bench/chunks bench/results/dyco_pool8.csv 8
```

```powershell
Remove-Item Env:OPENBLAS_NUM_THREADS
```

```powershell
uv run python tools/benchmark_rflux/time_dyco.py serial bench/chunks bench/results/dyco_defaultthreads.csv
```

```powershell
Rscript tools/benchmark_rflux/time_rflux.R 15 bench/chunks bench/results/rflux_15.csv <path to RFlux v3.2.0>
```

```powershell
Rscript tools/benchmark_rflux/time_rflux.R 1 bench/chunks bench/results/rflux_1.csv <path to RFlux v3.2.0>
```

```powershell
uv run python tools/benchmark_rflux/summarise.py bench/results
```

Create `bench/results` before the runs. The stored run also used pools of 4 and 15 workers. Expect
about 25 s for dyco and about 30 min for RFlux on 42 half hours.

## Files

| File | What it does |
|---|---|
| `extract_halfhours.py` | Cuts the gap-free half hours from the raw files and rotates w |
| `time_dyco.py` | Times dyco, one half hour after another (`serial`) or in a process pool (`pool`) |
| `time_rflux.R` | Times RFlux; the first argument sets its number of parallel workers |
| `summarise.py` | Prints the summary and writes `summary_per_halfhour.csv` |
| `results/` | The results, and the printed summary in `summary.txt` |
