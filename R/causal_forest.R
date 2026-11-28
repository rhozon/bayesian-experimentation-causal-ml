# Causal forest (grf) on a randomised experiment: out-of-bag effect for every row.
# Rscript R/causal_forest.R input.csv output.csv propensity seed
# input.csv: columns y, t, then the features.
args <- commandArgs(trailingOnly = TRUE)
suppressPackageStartupMessages(library(grf))
d <- read.csv(args[1])
e <- as.numeric(args[3])
set.seed(as.integer(args[4]))
X <- as.matrix(d[, setdiff(names(d), c("y", "t"))])
cf <- causal_forest(X, d$y, d$t, W.hat = rep(e, nrow(d)), num.trees = 1000, seed = as.integer(args[4]))
ate <- average_treatment_effect(cf)
cal <- test_calibration(cf)
write.csv(data.frame(tau = predict(cf)$predictions), args[2], row.names = FALSE)
cat(sprintf("ate %.6f %.6f\n", ate[1], ate[2]))
cat(sprintf("calibration %.4f %.4f %.4f %.4f\n", cal[1, 1], cal[1, 2], cal[2, 1], cal[2, 2]))
