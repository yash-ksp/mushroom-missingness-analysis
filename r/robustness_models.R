# --- robustness_models.R ---
# Run after baseline and Python robustness generation.
robust_dir <- 'robustness_datasets'
robust_out <- 'tree_robustness_results'
dir.create(robust_out, showWarnings = FALSE)
run_robustness <- function(rates = c(10,20,30), seeds = c(42,43,44), folds = 1:5) {
  records <- list(); preds <- list(); k <- 0L
  models <- c('Decision Tree','Random Forest')
  for (imp in c('mode','knn')) {
    pars <- setNames(lapply(models, function(m) read.csv(file.path(out_dir,paste0(model_tag(m,imp),'_best_params.csv')))), models)
    for (rate in rates) for (s in seeds) for (f in folds) {
      prefix <- sprintf('miss_%d_seed_%d_fold_%d_%s_',rate,s,f,imp)
      read_rob <- function(split) read.csv(file.path(robust_dir,paste0(prefix,split,'.csv')),colClasses='character',check.names=TRUE)
      tr <- read_rob('train'); va <- read_rob('test')
      stopifnot(!anyNA(tr), !anyNA(va), identical(tr$poisonous,read_data(paste0('fold_',f),imp,'train')$poisonous), identical(va$poisonous,read_data(paste0('fold_',f),imp,'test')$poisonous))
      pair <- prepare_pair(tr,va)
      for (model in models) {
        message(prefix,model)
        fit <- fit_model(model,pair$train,pars[[model]],seed=42L+f)
        p <- predict_prob(model,fit,pair$test)
        k <- k+1L
        records[[k]] <- data.frame(model=model,imputation=imp,missingness=rate,seed=s,fold=f,as.list(metrics(pair$test$poisonous,p)))
        preds[[k]] <- cbind(data.frame(missingness=rate,seed=s),make_predictions(model,imp,f,pair$test$poisonous,p))
      }
    }
  }
  m <- do.call(rbind,records); pr <- do.call(rbind,preds)
  write.csv(m,file.path(robust_out,'robustness_fold_metrics.csv'),row.names=FALSE)
  write.csv(pr,file.path(robust_out,'robustness_predictions.csv'),row.names=FALSE)
  # First average across folds within each seed, then summarize across seeds.
  measures <- c('accuracy','roc_auc','sensitivity','specificity')
  keys <- c('model','imputation','missingness','seed')
  per_seed <- aggregate(m[measures],m[keys],mean)
  write.csv(per_seed,file.path(robust_out,'robustness_seed_metrics.csv'),row.names=FALSE)
  g <- keys[1:3]
  mu <- aggregate(per_seed[measures],per_seed[g],mean)
  sig <- aggregate(per_seed[measures],per_seed[g],sd)
  stopifnot(identical(mu[g],sig[g]))
  names(mu)[-(1:3)] <- paste0('mean_',measures)
  names(sig)[-(1:3)] <- paste0('sd_',measures)
  summary <- cbind(mu,sig[-(1:3)])
  # Baseline has no randomly generated masks, so do not invent seed variation.
  base <- read.csv(file.path(out_dir,'cv_comparison.csv'))
  base$missingness <- 0
  base[paste0('sd_',measures)] <- NA_real_
  summary <- rbind(base[names(summary)],summary)
  summary <- summary[order(summary$model,summary$imputation,summary$missingness),]
  write.csv(summary,file.path(robust_out,'robustness_summary.csv'),row.names=FALSE)
  for (metric in measures) {
    groups <- split(summary,interaction(summary$model,summary$imputation,drop=TRUE))
    png(file.path(robust_out,paste0('robustness_',metric,'.png')),width=1500,height=1000,res=150)
    plot(NA,xlim=c(0,max(rates)),ylim=c(0,1),xlab='Additional missingness (%)',ylab=metric,main=paste('Robustness:',metric),xaxt='n')
    axis(1,at=c(0,rates)); colors <- c('#0072B2','#D55E00','#009E73','#CC79A7')
    for (i in seq_along(groups)) {
      d <- groups[[i]]; y <- d[[paste0('mean_',metric)]]; sd <- d[[paste0('sd_',metric)]]
      lines(d$missingness,y,type='b',pch=19,col=colors[i],lwd=2)
      ok <- is.finite(sd) & sd>0
      if(any(ok)) arrows(d$missingness[ok],pmax(0,y[ok]-sd[ok]),d$missingness[ok],pmin(1,y[ok]+sd[ok]),angle=90,code=3,length=.05,col=colors[i])
    }
    legend('bottomleft',legend=names(groups),col=colors,lwd=2,pch=19,bty='n',cex=.8)
    dev.off()
  }
  print(summary,row.names=FALSE); invisible(summary)
}
