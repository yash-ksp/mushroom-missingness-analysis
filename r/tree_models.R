# Decision trees and random forests; shared data preparation, metrics, and CV.
library(rpart)
library(ranger)
library(pROC)
library(rpart.plot)
set.seed(42)

# 1. Import existing splits (do not resplit or re-impute)
zip_file <- 'imputed_datasets.zip'
stopifnot(file.exists(zip_file))
data_dir <- 'imputed_datasets'
out_dir <- 'tree_cv_results'
dir.create(data_dir, showWarnings = FALSE)
dir.create(out_dir, showWarnings = FALSE)
unzip(zip_file, exdir = data_dir)

read_data <- function(prefix, imputation, split) {
  d <- read.csv(file.path(data_dir, paste0(prefix, '_', imputation, '_', split, '.csv')),
                colClasses = 'character', check.names = TRUE)
  stopifnot(!anyNA(d), all(d$poisonous %in% c('e', 'p')))
  d
}

prepare_pair <- function(train, test) {
  stopifnot(identical(names(train), names(test)))
  # Remove constant predictors based ONLY on the training data.
  keep <- names(train)[vapply(train, function(x) length(unique(x)) > 1L, logical(1))]
  stopifnot('poisonous' %in% keep)
  train <- train[, keep, drop = FALSE]
  test <- test[, keep, drop = FALSE]
  # All features are unordered categorical variables; learn levels from training.
  for (v in setdiff(keep, 'poisonous')) {
    train[[v]] <- factor(train[[v]])
    unseen <- !test[[v]] %in% levels(train[[v]])
    if (any(unseen)) {
      warning(sprintf('%s: %d unseen validation levels mapped to training mode', v, sum(unseen)))
      test[[v]][unseen] <- names(which.max(table(train[[v]])))
    }
    test[[v]] <- factor(test[[v]], levels = levels(train[[v]]))
  }
  train$poisonous <- factor(train$poisonous, levels = c('e', 'p'))
  test$poisonous <- factor(test$poisonous, levels = c('e', 'p'))
  stopifnot(!anyNA(train), !anyNA(test))
  list(train = train, test = test)
}

load_pair <- function(prefix, imputation) {
  prepare_pair(read_data(prefix, imputation, 'train'), read_data(prefix, imputation, 'test'))
}

# 2. Evaluation: poisonous is the positive class; threshold fixed at 0.5.
get_roc <- function(y, prob) {
  pROC::roc(y, prob, levels = c('e', 'p'), direction = '<', quiet = TRUE)
}
metrics <- function(y, prob) {
  stopifnot(length(y) == length(prob), all(is.finite(prob)), all(prob >= 0 & prob <= 1))
  pred <- factor(ifelse(prob >= 0.5, 'p', 'e'), levels = c('e', 'p'))
  cm <- table(Actual = y, Predicted = pred)
  TN <- unname(cm['e', 'e']); FP <- unname(cm['e', 'p'])
  FN <- unname(cm['p', 'e']); TP <- unname(cm['p', 'p'])
  c(accuracy = (TP + TN) / sum(cm),
    roc_auc = as.numeric(pROC::auc(get_roc(y, prob))),
    sensitivity = TP / (TP + FN), specificity = TN / (TN + FP),
    TN = TN, FP = FP, FN = FN, TP = TP)
}

# 3. Hyperparameter grids. Ordered from simpler to more complex for exact AUC ties.
# Decision tree: cp is complexity penalty; maxdepth caps depth;
# minsplit is the minimum number of observations needed to attempt a split.
tree_grid <- expand.grid(cp = c(0.01, 0.005, 0.001, 0),
                         maxdepth = c(3L, 5L, 10L, 20L),
                         minsplit = c(20L, 5L))
tree_grid <- tree_grid[order(tree_grid$maxdepth, -tree_grid$cp, -tree_grid$minsplit), ]
rownames(tree_grid) <- NULL

# Random forest: mtry = candidate features per split;
# min.node.size = minimum node size to attempt a split.
# Fix number of trees at 300 so tuning focuses on tree structure.
rf_grid <- expand.grid(mtry = c(3L, 5L, 8L, 12L),
                       min.node.size = c(10L, 5L, 1L))
rf_grid <- rf_grid[order(-rf_grid$min.node.size, rf_grid$mtry), ]
rownames(rf_grid) <- NULL
N_TREES <- 300L

# 4. Model fitting and probability predictions
fit_model <- function(model, train, params, seed = 42L, final = FALSE) {
  if (model == 'Decision Tree') {
    rpart(poisonous ~ ., data = train, method = 'class',
          parms = list(split = 'gini'),
          control = rpart.control(cp = params$cp, maxdepth = params$maxdepth,
                                  minsplit = params$minsplit, xval = 0))
  } else {
    ranger(poisonous ~ ., data = train, probability = TRUE,
           num.trees = N_TREES, mtry = min(params$mtry, ncol(train) - 1L),
           min.node.size = params$min.node.size, splitrule = 'gini',
           respect.unordered.factors = 'order',
           importance = if (final) 'permutation' else 'none',
           seed = seed, num.threads = 2L)
  }
}

predict_prob <- function(model, fit, test) {
  if (model == 'Decision Tree') {
    predict(fit, newdata = test, type = 'prob')[, 'p']
  } else {
    predict(fit, data = test, num.threads = 2L)$predictions[, 'p']
  }
}

# 5. Manual five-fold CV: use the fold-specific imputed files.
# The final held-out test set is never used for tuning.
tune_model <- function(model, folds, grid) {
  rows <- vector('list', nrow(grid) * length(folds))
  k <- 0L
  for (i in seq_len(nrow(grid))) {
    for (f in seq_along(folds)) {
      pair <- folds[[f]]
      fit <- fit_model(model, pair$train, grid[i, , drop = FALSE], seed = 42L + f)
      p <- predict_prob(model, fit, pair$test)
      k <- k + 1L
      rows[[k]] <- data.frame(grid_id = i, fold = f,
                              as.list(metrics(pair$test$poisonous, p)))
    }
  }
  scores <- do.call(rbind, rows)
  measures <- c('accuracy', 'roc_auc', 'sensitivity', 'specificity')
  means <- aggregate(scores[, measures], list(grid_id = scores$grid_id), mean)
  sds <- aggregate(scores[, measures], list(grid_id = scores$grid_id), sd)
  names(means)[-1] <- paste0('mean_', measures)
  names(sds)[-1] <- paste0('sd_', measures)
  summary <- cbind(grid[means$grid_id, , drop = FALSE], means,
                   sds[match(means$grid_id, sds$grid_id), -1, drop = FALSE])
  # Maximum mean CV AUC; first (simpler) grid entry breaks exact ties.
  summary <- summary[order(-summary$mean_roc_auc, summary$grid_id), ]
  best_id <- summary$grid_id[1]
  list(best = grid[best_id, , drop = FALSE], summary = summary,
       scores = scores, best_cv = summary[1, , drop = FALSE])
}

# 6. Evaluate selected settings on each validation fold, export common schema.
# Rows are positional within a fold because the source CSVs omit original IDs.
# Partner must preserve source validation row order for paired comparisons.
model_tag <- function(model, imp) {
  stopifnot(model %in% c('Decision Tree', 'Random Forest'), imp %in% c('mode', 'knn'))
  paste(imp, if (model == 'Decision Tree') 'tree' else 'forest', sep = '_')
}
make_predictions <- function(model, imp, fold, y, p) {
  data.frame(model = model, imputation = imp, fold = fold,
             row_in_fold = seq_along(y), actual = as.character(y),
             probability_poisonous = as.numeric(p),
             predicted = ifelse(p >= 0.5, 'p', 'e'))
}
confusion_counts <- function(d) {
  table(Actual = factor(d$actual, levels = c('e', 'p')),
        Predicted = factor(d$predicted, levels = c('e', 'p')))
}
plot_cm <- function(cm, title) {
  plot.new(); plot.window(xlim = c(0, 2), ylim = c(0, 2))
  for (i in 1:2) for (j in 1:2) {
    rect(j-1, 2-i, j, 3-i, col = if (i == j) '#dbeafe' else '#fef3c7', border = 'white')
    text(j-.5, 2.5-i, cm[i,j], cex = 1.5)
  }
  axis(1, at = c(.5, 1.5), labels = c('Edible','Poisonous'), tick = FALSE)
  axis(2, at = c(1.5,.5), labels = c('Edible','Poisonous'), tick = FALSE, las = 1)
  title(main = title, xlab = 'Predicted', ylab = 'Actual')
}

run_baseline <- function() {
cv_predictions <- list(); cv_metrics <- list(); cv_summaries <- list(); best_settings <- list()
for (imp in c('mode', 'knn')) {
  folds <- lapply(1:5, function(f) load_pair(paste0('fold_', f), imp))
  for (model in c('Decision Tree', 'Random Forest')) {
    tag <- model_tag(model, imp)
    message('Tuning ', tag)
    grid <- if (model == 'Decision Tree') tree_grid else rf_grid
    tuning <- tune_model(model, folds, grid)
    write.csv(tuning$summary, file.path(out_dir, paste0(tag, '_cv_summary.csv')), row.names = FALSE)
    write.csv(tuning$scores, file.path(out_dir, paste0(tag, '_cv_folds.csv')), row.names = FALSE)
    write.csv(tuning$best, file.path(out_dir, paste0(tag, '_best_params.csv')), row.names = FALSE)
    best_settings[[tag]] <- data.frame(model = model, imputation = imp,
      settings = paste(paste(names(tuning$best), unlist(tuning$best), sep = '='), collapse = '; '),
      num_trees = if (model == 'Random Forest') N_TREES else NA_integer_)
    # Refit the selected settings with the SAME seeds to recover OOF probabilities.
    for (f in seq_along(folds)) {
      pair <- folds[[f]]
      fit <- fit_model(model, pair$train, tuning$best, seed = 42L + f)
      prob <- predict_prob(model, fit, pair$test)
      key <- paste(tag, f, sep = '_')
      cv_predictions[[key]] <- make_predictions(model, imp, f, pair$test$poisonous, prob)
      cv_metrics[[key]] <- data.frame(model = model, imputation = imp, fold = f,
                                    as.list(metrics(pair$test$poisonous, prob)))
    }
    cols <- c('mean_accuracy','sd_accuracy','mean_roc_auc','sd_roc_auc',
              'mean_sensitivity','sd_sensitivity','mean_specificity','sd_specificity')
    cv_summaries[[tag]] <- data.frame(model = model, imputation = imp, tuning$best_cv[, cols])
  }
}

predictions <- do.call(rbind, cv_predictions)
fold_metrics <- do.call(rbind, cv_metrics)
comparison <- do.call(rbind, cv_summaries)
comparison <- comparison[order(-comparison$mean_roc_auc), ]
write.csv(predictions, file.path(out_dir, 'cv_predictions.csv'), row.names = FALSE)
write.csv(fold_metrics, file.path(out_dir, 'cv_metrics.csv'), row.names = FALSE)
write.csv(comparison, file.path(out_dir, 'cv_comparison.csv'), row.names = FALSE)
write.csv(do.call(rbind, best_settings), file.path(out_dir, 'best_hyperparameters.csv'), row.names = FALSE)

# Pooled out-of-fold ROC curves and confusion matrices. These are descriptive
# tuning-CV results, not independent estimates of final generalization.
pooled <- split(predictions, interaction(predictions$model, predictions$imputation, drop = TRUE))
roc_curves <- lapply(pooled, function(d) get_roc(d$actual, d$probability_poisonous))
cols <- c('#0072B2', '#D55E00', '#009E73', '#CC79A7')
png(file.path(out_dir, 'cv_roc_curves.png'), width = 1500, height = 1200, res = 150)
plot(roc_curves[[1]], legacy.axes = TRUE, col = cols[1], lwd = 2,
     main = 'Out-of-fold ROC curves (tuning CV)', xlab = 'False positive rate', ylab = 'True positive rate')
for (i in seq_along(roc_curves)[-1]) plot(roc_curves[[i]], add = TRUE, col = cols[i], lwd = 2)
legend('bottomright', legend = paste0(names(roc_curves), ' (AUC = ',
       sprintf('%.4f', vapply(roc_curves, function(r) as.numeric(pROC::auc(r)), numeric(1))), ')'),
       col = cols, lwd = 2, bty = 'n', cex = 0.85)
dev.off()

cm_rows <- lapply(pooled, function(d) {
  data.frame(model = d$model[1], imputation = d$imputation[1], as.data.frame(confusion_counts(d)))
})
write.csv(do.call(rbind, cm_rows), file.path(out_dir, 'cv_confusion_matrices.csv'), row.names = FALSE)
png(file.path(out_dir, 'cv_confusion_matrices.png'), width = 1800, height = 1500, res = 150)
par(mfrow = c(2,2), mar = c(5,5,4,1))
for (d in pooled) plot_cm(confusion_counts(d), paste(d$model[1], d$imputation[1]))
dev.off()
print(comparison, row.names = FALSE, digits = 5)
writeLines(capture.output(sessionInfo()), file.path(out_dir, 'session_info.txt'))

invisible(comparison)
}

# 7. OPTIONAL final test. Do not call until all six configurations have been
# compared and the group has locked its chosen model and imputation.
# If LASSO wins, the non-tree teammate performs final testing instead.
run_final_tree <- function(model, imputation) {
  tag <- model_tag(model, imputation)
  params <- read.csv(file.path(out_dir, paste0(tag, '_best_params.csv')))
  final <- load_pair('final', imputation)
  fit <- fit_model(model, final$train, params, final = TRUE)
  prob <- predict_prob(model, fit, final$test)
  d <- make_predictions(model, imputation, NA_integer_, final$test$poisonous, prob)
  m <- data.frame(model = model, imputation = imputation,
                  as.list(metrics(final$test$poisonous, prob)))
  final_dir <- 'selected_final_results'
  dir.create(final_dir, showWarnings = FALSE)
  write.csv(m, file.path(final_dir, 'test_metrics.csv'), row.names = FALSE)
  write.csv(d, file.path(final_dir, 'test_predictions.csv'), row.names = FALSE)
  write.csv(as.data.frame(confusion_counts(d)), file.path(final_dir, 'test_confusion_matrix.csv'), row.names = FALSE)
  saveRDS(fit, file.path(final_dir, 'selected_model.rds'))
  png(file.path(final_dir, 'test_roc.png'), width = 1200, height = 1000, res = 150)
  plot(get_roc(d$actual, d$probability_poisonous), legacy.axes = TRUE, lwd = 2,
       main = paste(model, imputation, '- held-out test ROC'))
  dev.off()
  png(file.path(final_dir, 'test_confusion_matrix.png'), width = 1000, height = 900, res = 150)
  par(mar = c(5,5,4,1)); plot_cm(confusion_counts(d), paste(model, imputation)); dev.off()
  if (length(fit$variable.importance)) {
    vals <- sort(fit$variable.importance, decreasing = TRUE)
    write.csv(data.frame(feature = names(vals), importance = as.numeric(vals)),
              file.path(final_dir, 'feature_importance.csv'), row.names = FALSE)
  }
  if (model == 'Decision Tree') {
    png(file.path(final_dir, 'selected_tree.png'), width = 1800, height = 1200, res = 150)
    rpart.plot::rpart.plot(fit, type = 2, extra = 104, fallen.leaves = TRUE)
    dev.off()
  }
  print(m, row.names = FALSE)
  invisible(m)
}
# Example ONLY (not executed): run_final_tree('Random Forest', 'knn')
