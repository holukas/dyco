# The PWB method

How `dyco` finds a time lag, and why it does it this way.

<!-- This flowchart is also in README.md, deliberately -- GitHub renders mermaid
     natively and the README is the landing page. Edit both. -->

```{mermaid}
flowchart TD
    RAW["Raw EC file<br/>unrotated delimited text, plain or compressed<br/>--input-dir, --file-pattern"]
    RAW --> SPLIT["Cut into fixed-length chunks<br/>--chunk-seconds 1800<br/>boundaries snap to :00 / :30<br/>a remainder under --min-chunk-seconds writes nothing"]

    subgraph P1["Phase 1: detect (no output files yet)"]
        direction TB
        ROT["Double rotation<br/>in memory only, never reaches disk"]
        PW["Pre-whitening<br/>AR(p) filter, order chosen by AIC<br/>all three series differenced first if any fails the unit-root test"]
        BS["Block-bootstrap the CCF<br/>--n-bootstrap, --block-length<br/>4 combinations of W / T_SONIC"]
        EST["Lag for this chunk<br/>mode + 95% HDI<br/>a peak pinned to the window edge is a failure, not a lag"]
        ROT --> PW --> BS --> EST
    end

    SPLIT --> ROT

    EST --> PRE["Drop detections wider than --hdi-prefilter<br/>default 1 s, 0 disables<br/>stops S2 accepting a wide lag that merely sits close<br/>the unfiltered series is also computed and kept in the summary"]
    PRE --> OPT{"PWBOPT, per gas<br/>all chunks together, in time order"}
    OPT -->|"S1: HDI narrower than --hdi-thresh"| KEEP["trust the chunk's own lag"]
    OPT -->|"S2: close to the last trusted lag"| KEEP
    OPT -->|"S3: neither"| SUB["carry the last trusted lag forward<br/>--max-carry bounds how far"]

    KEEP --> GAP
    SUB --> GAP

    subgraph P3["Still no lag? fill the gap, best source first"]
        direction TB
        GAP{"any period still without a lag"}
        GAP -->|"its own trusted lag is within reach"| BFILL["fill backward from it<br/>--max-carry bounds this too"]
        GAP -->|"--scalar ...@lagfrom=CO2"| DONOR["take that period's lag from the other gas"]
        GAP -->|"nothing else left"| MED["median of all of this gas's raw detections<br/>(a last resort)"]
    end

    BFILL --> APPLY
    DONOR --> APPLY
    MED --> APPLY

    subgraph P2["Phase 2: remove"]
        direction TB
        APPLY["Shift each scalar in the UNROTATED chunk<br/>by round(tlag * hz) records"]
        WRITE["Write one file per chunk<br/>header rows and column order intact<br/>--output-suffix picks .csv / .csv.gz / .zip"]
        APPLY --> WRITE
    end

    WRITE --> OUT["2_lag_removed/<br/>lag-compensated raw files<br/>-> flux software, lag maximization OFF"]
    EST -.-> CSV["1_lag_detection/<br/>summary CSV incl. {gas}_lag_source,<br/>checkpoints, plots if --save-plots"]
    WRITE -.-> LOG["log.txt<br/>what ran, and what it decided"]
```

Detection and removal are separate phases because PWBOPT cannot decide anything about one chunk until
it has seen the whole sequence.

## Chunks

A multi-hour raw file is the wrong granularity for lag detection: both the rotation angles and the
tube delay drift over hours. Chunk boundaries snap to the wall-clock grid of `--chunk-seconds` (:00
/ :30 for the default 1800 s) when the file start time can be parsed, so downstream software bins
them correctly. A file starting off-grid produces a shorter leading chunk. A chunk shorter than
`--min-chunk-seconds` (default 300 s) is skipped.

## The two phases

**Phase 1, detect.** Each chunk is read, double-rotated in memory, and passed to the PWB detector.
The rotated data never reach disk, and no output file is written yet, only a checkpoint of the
detections.

**PWBOPT.** With every chunk's raw detection in hand, the decision rule runs across the whole
sequence in temporal order. This is why the two phases are separate: the rule cannot decide anything
about one chunk until it has seen all of them.

**Phase 2, remove.** Each scalar in the **unrotated** chunk is shifted by `round(tlag * hz)` rows,
and the chunk is written out as its own file with the original header rows and column order intact.
A 6-hour input file yields up to twelve 30-minute output files. Compressed input is read
transparently, and `--output-suffix` decides how the chunks are written.

## Pre-whitening

Turbulent wind and trace-gas series are strongly autocorrelated, which broadens and distorts the peak
of the cross-correlation function and blurs the lag estimate. Pre-whitening fits an AR(p) filter
(order chosen by AIC) to each series so the residuals are approximately white noise, sharpening the
peak.

The AR order is allowed to go high: the ceiling is `floor(100 * log10(N))`, which for a 30-minute
20 Hz chunk is 455. Real chunks use a good deal of it. On the bundled CH-LAE 13:00 half hour the
three fitted orders are 299, 87 and 312, which is what long-range turbulent autocorrelation costs to
capture.

### The differencing branch

An AR fit assumes the series is stationary, so each of the three series is first put through a
Breitung variance-ratio unit-root test. **If any one of them fails (p ≥ 0.01), all three are
first-differenced** before fitting. The originals are used only when all three pass.

This is not the edge case it looks like. It fires on ordinary data, because sonic temperature drifts
with the diurnal cycle over half an hour: on the bundled CH-LAE chunk the test fails on `T_SONIC`
with p = 0.057, and all three series are differenced as a result. The branch is taken routinely.

Differencing feeds the **AR filters only**. The raw cross-covariance reported as `{gas}_cov_pwb` is
computed from the original, undifferenced series, which is what the reference implementation does.
Reading it off the differenced arrays instead turns it into a covariance of increments: on a drifting
record that is smaller by two orders of magnitude and can carry the opposite sign. dyco had that bug
and fixed it; the detected lag was never affected, only the reported covariance.

## Block-bootstrap

Block-bootstrap quantifies the uncertainty of the lag estimate, which conventional lag detection
does not provide. Rather than one cross-correlation over the whole averaging period, the method
draws `--n-bootstrap` resampled series (default 99) from overlapping blocks of `--block-length`
(default 20 s) that preserve local autocorrelation. It finds the peak lag in each and summarises
the resulting distribution as a mode (the estimate) plus a 95% highest-density interval (HDI). A
narrow HDI means repeated resampling keeps finding the same lag.

## The four combinations

Four cross-correlation combinations are evaluated per period, using either `W` or sonic temperature
`T_SONIC` as the reference and applying the AR filter to either the scalar or the reference. Because
`T_SONIC` and `W` are coupled through buoyant turbulence, the `T_SONIC` combinations often expose a
cleaner peak for gases whose direct scalar × `W` signal is weak. The combination whose smoothed mean
bootstrap cross-correlation is largest in absolute value at its mode lag wins, and `{gas}_best_combination` records
which one it was. **`T_SONIC` is required.**

## PWBOPT: S1, S2, S3

With every chunk's raw detection in hand, the S1/S2/S3 decision rule (Vitale et al. 2024, Section
2.3) runs across the whole sequence in temporal order. A chunk with a wide HDI has an untrustworthy
mode lag, and PWBOPT replaces it with the last lag that was trustworthy rather than accepting a
spurious value.

**Before the rule runs**, an optional pre-filter discards the worst detections outright: any lag
whose HDI range exceeds `--hdi-prefilter` (default `1.0` s) is set to `NaN`. This exists so that S2
cannot later accept a wide-uncertainty lag just because it happened to land near the previous one.
Set it to `0` to disable and get the paper's unfiltered behaviour.

Then, per chunk, in time order:

`S1_optimal`
: HDI range **below** `--hdi-thresh` (default `0.5` s). Repeated resampling keeps finding the same
  lag, so the chunk's own detection is accepted as-is.

`S2_optimal`
: HDI range at or above that threshold, **but** the lag is within `--dev-thresh` (default `0.5` s)
  of the preceding optimal lag. The detection is uncertain on its own, but it agrees with the last
  lag that was accepted, so it is accepted too.

`S3_unreliable`
: Neither. The chunk's own lag is discarded and the last known optimal lag is carried forward.

`S3_expired`
: Neither, **and** the last optimal lag is further back than `--max-carry` periods, so it is no
  longer offered. Only occurs when that limit is set; see below.

### Limiting the carry distance

The carry in S3 is unbounded in the paper: once an optimal lag exists, every later period that has
none inherits it, however distant. On a long run that means a single good half hour can supply days.

`--max-carry N` (**Max carry** in the TUI) caps the distance at N averaging periods, in **both**
directions: the forward carry above and the backward fill below. Beyond it the period is left for
a donor gas or the median instead, and the expired lag no longer serves as the reference for S2.

The limit has to cover both directions, or it does nothing. With detections either side of a long
unusable stretch, an unbounded backward fill would cover the whole of it from the later detection,
which is exactly the span the forward carry was not allowed to cross.

`{gas}_carry_periods` reports the distance for every period: `0` where the lag was detected there,
`n` where it was carried forward `n` periods, and empty where it was filled backward, borrowed or
set to the median. The default is unlimited, which is the published behaviour.

:::{note}
**One deliberate difference from the paper.** In `dyco`, an S2 acceptance *updates* the
carry-forward reference, so a run of S2 chunks can drift away from the S1 lag that anchored them.
Section 2.3 of the paper is ambiguous here; its S3 wording implies this reading. The difference is
catalogued as low-severity in the `dyco/pwb.py` module docstring, alongside the rest of the
comparison against the reference R implementation.
:::

### Periods still without a lag

S3 carries a lag *forward*, so a period before the gas's first S1 or S2 detection has nothing to
inherit. With `--max-carry` set, the same applies to any period beyond the reach of the carry. These
periods are filled afterwards, best source first:

1. **The gas's own lag, filled backward** from its next trusted detection, within `--max-carry`
   periods.
2. **A donor gas**, if you asked for one with `@lagfrom=`. Taken period by period, so a donor lag
   that drifts is followed rather than flattened into a constant.
3. **The median of all of this gas's raw detections**, accepted or not. Without `--max-carry`, a
   gas only gets here when PWBOPT accepted none of them. This is a last resort, and on real data it
   is often a negative lag that no tube can produce. If a gas lands here, give it a donor.

So the full order of preference, per period, is: its own detection → its own lag carried forward →
its own lag filled backward → the donor's lag for that period → the median.

**The gas's own lag comes first in all three of its forms, and that is deliberate.** Two gases in
one tube still have different delays (a systematic 0.35 s between CH₄ and N₂O is ordinary), so
borrowing replaces a stale lag with a biased one. Whether staleness has become the larger error is a
judgement about the site, and `--max-carry` is where it is expressed. The two settings therefore
belong together: with no carry limit a gas reaches every period with its own lag, and a
donor is only consulted for a gas that never has a detection PWBOPT accepts. dyco warns when a donor is named without
a carry limit.

`{gas}_lag_source` in the summary records which of these produced each period's lag, so a borrowed or
median-filled lag is never mistaken for a detected one. A period in which the gas has no valid data
at all gets no lag, and its `{gas}_lag_source` is `no_data`: there is nothing in that column to
shift.

### The lag that is removed

`--lag-column-template` decides, and its default is `{prefix}_tlag_final_pf_s`, the **pre-filtered**
PWBOPT column. The summary CSV carries the unfiltered variant alongside it, so both are available for
comparison after the fact, but only one is applied to the data.

To inspect a finished run, read neither of them. **`{gas}_lag_applied_s`** is the lag that reached
the data, measured back off the record shift, and `{gas}_lag_reason` says in words why that value was
chosen. The same reasoning, one block per output file, is written to
`detect_and_remove_tlag_decisions.txt`. See [What a run writes](output.md#the-summary-csv).

## Effect of the search window

`--lws` and `--uws` bound the search to physically possible lags. On real data this bound can decide
the result.

On a half hour with a clear flux the window changes little: the bundled CH-LAE 13:00 half hour gives
CO₂ 8.45 s with an HDI of 0.00 s with or without `--lws 0 --uws 10`. On a weak or trending signal it
decides the result. In a November half hour of the CZ-Lnz QCL record, a ±30 s search gives lags of
0.7 to 8.5 s with HDI widths of 41 to 54 s, because the cross-covariance follows the trend in the
data instead of the flux (see [the search window](example-qcl-10hz.md#the-search-window)). A
closed-path delay is always positive, so a window that starts near 0 s and ends past the longest
expected delay removes peaks no tube can produce.

This affects how an S1 flag should be read:

:::{important}
**An S1 flag from a windowed search is a weaker claim than an S1 flag from an unwindowed one.** A
narrow HDI says the bootstrap resamples agree with each other *within the window you specified*. It
does not say the window was the right one. If the true peak lies outside your window, a confident-
looking S1 is exactly what you will get.
:::

So the window is a real modelling assumption, not a speed optimisation. Keep the expected lag near
the middle of it; detections pinned to a boundary are unreliable and are discarded. And when a whole
site's lags come back suspiciously flat, widening the window is the first thing to try.

## Validation against the reference implementation

`tests/test_pwb_reference.py` pins the deterministic half of the implementation to RFlux v3.2.0's
`tlag_detection.R` at 12 significant digits: both branches of the unit-root test, and the bundled
real CH-LAE half hour, where the AR orders reach 133 / 87 / 312. That test case keeps the 12 `-9999`
fill values of the CO₂ column as numbers, so R and `dyco` see identical input; a normal run reads
them as missing and gets 299 / 87 / 312. The R script that produced the
frozen values ships alongside the fixtures in `tests/data/`, so the comparison can be rerun.

Everything deterministic matches. What is left over is the bootstrap, which is random by nature, and
a short list of deliberate choices. The authoritative catalogue with severities is the module
docstring in `dyco/pwb.py`; in summary:

**Differences that could move a number, all small.** dyco resamples with moving blocks starting
anywhere from 0 to `n - L`, while R's `tsboot` wraps around by default, joining the end of a
turbulence record to its start. The bootstrap mode comes from a Gaussian KDE rather than R's
`map_estimate`, a different bandwidth and grid but well inside bootstrap noise. The NaNs left by
the AR-filter initialisation are set to zero, where R's `acf` skips those pairs; the numerator is
the same, and about 1% of positions are affected. And an S2 acceptance updates the carry-forward
reference, so a run of S2 periods can drift; the paper's Section 2.3 is ambiguous and its S3
wording implies this reading.

**Differences that are choices, not approximations.** A lag pinned to the search-window boundary is
treated as a failed detection and discarded, where R returns it: a peak on the edge is undetermined
rather than measured, and this matches EddyPro. When `--lws`/`--uws` are set they constrain the
returned lag, where R computes windowed variants and then returns the unwindowed ones. `--max-carry`,
`@lagfrom=` and the valid range (`@min=` / `@max=`) are additions with no counterpart in R, all off
unless you ask for them.

**One place where dyco follows R against the paper.** `--wdt` defaults to 5, R's value, not the
paper's `hz/2 + 1` (11 at 20 Hz, 6 at 10 Hz). The flag exists so you can have the paper's, and the
choice is not cosmetic: on the bundled CH-LAE hour, `--wdt 11` widens the CO₂ HDI of the two half
hours from 0.00/0.05 s to 0.30/0.20 s, against the 0.5 s threshold that decides S1, and narrows the
H₂O one. [Worked example: a 20 Hz IRGA file](example-irga-20hz.md) has the table.

## Speed against the reference implementation

dyco's PWB is about 50 times faster than RFlux v3.2.0's `tlag_detection()` on one core. On one
core it is also about 20 times faster than RFlux on 15 cores.

The test used 42 CH₄ half hours at 20 Hz from four Swiss sites (CH-OE2,
CH-AES, CH-TAN, CH-FOR). The half hours spread across each site's season and over three times of
day. Both implementations ran with the same settings: 10 s maximum lag, 99 bootstrap resamples,
smoothing window 5, and search window 0 to 10 s. Only the lag detection was timed, not reading the
files. The PC was an Intel Core i9-9900 (8 cores, 16 threads) under Windows 11.

| Seconds per half hour | Median | Middle half | Range |
|---|---|---|---|
| dyco, 1 BLAS thread | 0.56 | 0.55–0.57 | 0.53–0.65 |
| dyco, default BLAS threads | 0.61 | 0.60–0.62 | 0.55–0.69 |
| RFlux, 1 core | 29.6 | 28.9–30.3 | 27.7–33.1 |
| RFlux, 15 cores (its default here) | 12.2 | 11.9–12.7 | 11.2–16.5 |

Worked out for each half hour, dyco is 53 times faster than RFlux on one core (middle half 51 to
54) and 22 times faster than RFlux on 15 cores (middle half 21 to 23). The speedup was the same at
all four sites. For all 42 half hours, dyco took 24 s on one core and RFlux took 8.7 min on 15
cores.

Most of the difference comes from how the bootstrap cross-correlations are computed. RFlux calls
R's `ccf()` once for each of the 99 resamples and for each of the four combinations. dyco computes
all resamples of a combination together, in one FFT. RFlux gains only 2.4 times from 15 cores. On
Windows it runs the bootstrap through a `snow` cluster, which is set up again for each of the four
combinations. On Linux and macOS it forks instead, so its parallel gain there may be larger.

dyco gains nothing from extra BLAS threads: one thread was slightly faster than the default. It
parallelises over periods instead, with `--n-workers`. In a pool of 8 workers with one BLAS thread
each, all 42 half hours took 7.5 s, or 0.18 s per half hour. That is about 70 times faster than
RFlux on 15 cores. A pool of 15 workers was no faster on this 8-core PC.

The lags agree exactly in 15 of the 42 half hours and within 0.1 s in 29. In three half hours,
RFlux returned a lag between −5.7 and −2.7 s even though the search window was 0 to 10 s, because
it returns the unwindowed lag (see above). The other differences, 0.15 to 2.45 s, are on weak CH₄
signals, where the two implementations draw different bootstrap resamples and can pick different
peaks.

The scripts, the results for each half hour and instructions to rerun the test are in
[`tools/benchmark_rflux/`](https://github.com/holukas/dyco/tree/main/tools/benchmark_rflux) of the
repository. The raw data are not public, but the scripts run on any gap-free half hours.

## Further reading

Why this problem needs its own tool, and the literature it sits in:
[Motivation and background](background.md), which also carries the full reference list.

The method itself is Vitale, D., Fratini, G., Helfter, C., Hörtnagl, L., et al., 2024. A
pre-whitening with block-bootstrap cross-correlation procedure for temporal alignment of data sampled
by eddy covariance systems. *Environmental and Ecological Statistics* 31, 219-244.
<https://doi.org/10.1007/s10651-024-00615-9>
