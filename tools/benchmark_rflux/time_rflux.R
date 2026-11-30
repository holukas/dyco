# Time RFlux v3.2.0 tlag_detection() on every half hour in a folder.
#
# Usage: Rscript time_rflux.R <ncores> <chunk_dir> <out_csv> <rflux_dir>
#
# <rflux_dir> is the root of an RFlux v3.2.0 checkout (it holds R/tlag_detection.R).
# RFlux uses detectCores() - 1 parallel workers; detectCores is overridden here to choose
# <ncores>. Settings match time_dyco.py. pwb_s is the lag RFlux returns, which is the
# unwindowed one: RFlux computes the windowed lag but does not return it.
args <- commandArgs(trailingOnly = TRUE)
ncores <- as.integer(args[1]); cdir <- args[2]; out <- args[3]; rflux <- args[4]
suppressMessages({ library(zoo); library(boot); library(HDInterval); library(bayestestR)
  library(egcm); library(parallel); library(pracma) })
source(file.path(rflux, "R", "tlag_detection.R"))
detectCores <- function(...) ncores + 1
cat("chunk,ncores,elapsed_s,pwb_s,lci_s,uci_s\n", file = out)
for (f in sort(list.files(cdir, pattern = "[.]csv$", full.names = TRUE))) {
  d <- read.csv(f); set.seed(42)
  t <- system.time(r <- tlag_detection(scalar_var = d$scalar, tsonic_var = d$tsonic, w_var = d$w,
        mfreq = 20, LAG.MAX = 200, lws = 0, uws = 10, Rboot = 99, plot.it = FALSE))
  cat(sprintf("%s,%d,%.2f,%.2f,%.2f,%.2f\n", sub("[.]csv$", "", basename(f)), ncores,
              t[["elapsed"]], r$pwb / 20, r$pwb_lci / 20, r$pwb_uci / 20),
      file = out, append = TRUE)
  cat(basename(f), t[["elapsed"]], "s\n")
}
