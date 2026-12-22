# Resolve source files relative to this script, not the experiment workdir.
file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
stopifnot(length(file_arg) == 1L)
script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg)))
for (file in c("tree_models.R", "robustness_models.R", "group_comparison.R", "group_analysis.R")) {
  source(file.path(script_dir, file), local = FALSE)
}

# Entry point: each stage runs in a fresh R session, as in the original workflow.
stage <- commandArgs(trailingOnly=TRUE)[1]
if (stage == "baseline") {
  run_baseline()
} else if (stage == "robustness") {
  run_robustness()
} else if (stage == "group-baseline") {
  library(glmnet)
  selected <- lasso_baseline()
  compare_group("lasso_cv_predictions.csv")
  interpret_models(selected)
} else if (stage == "group-robustness") {
  library(glmnet)
  selected <- read.csv(file.path(out,"lasso_selected_lambda.csv"))
  m <- lasso_robust(selected)
  combine_robustness(m)
  writeLines(capture.output(sessionInfo()),file.path(out,"finish_session_info.txt"))
} else if (stage == "final") {
  library(glmnet)
  final_test_all(read.csv(file.path(out,"lasso_selected_lambda.csv")))
} else stop("Unknown stage")
