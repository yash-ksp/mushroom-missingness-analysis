# Standardized LASSO, combined robustness, interpretation, and final testing.
out <- "group_results"
dir.create(out, showWarnings=FALSE)
measures <- c("accuracy","roc_auc","sensitivity","specificity")
# Same grid for both imputations; tune on shared outer validation folds,
# just like the tree models. Larger lambda wins exact AUC ties.
lambda_grid <- 10^seq(-0.5,-5,length.out=91)
# One-hot encoding learned exclusively from training; existing prepare_pair()
# maps unseen categories to training mode and removes constant predictors.
encode <- function(pair) {
  vars <- setdiff(names(pair$train),"poisonous")
  encode_one <- function(dat) {
    blocks <- lapply(vars,function(v) {
      lev <- levels(pair$train[[v]])
      m <- outer(as.character(dat[[v]]),lev,`==`)*1
      colnames(m) <- paste(v,lev,sep="=")
      m
    })
    do.call(cbind,blocks)
  }
  list(x=encode_one(pair$train), z=encode_one(pair$test),
       y=as.integer(pair$train$poisonous=="p"), actual=pair$test$poisonous)
}
fit_path <- function(pair) {
  q <- encode(pair)
  fit <- glmnet(q$x,q$y,family="binomial",alpha=1,lambda=lambda_grid,
                standardize=TRUE, maxit=1000000, thresh=1e-9)
  if (fit$jerr != 0L || min(fit$lambda)>min(lambda_grid)*(1+1e-7))
    stop("Incomplete glmnet path: inspect convergence before proceeding")
  list(fit=fit,q=q)
}
predict_lasso <- function(obj,lambda) {
  as.numeric(predict(obj$fit,newx=obj$q$z,s=lambda,type="response"))
}
lasso_baseline <- function() {
  allpred <- list(); selected <- list(); tuning <- list(); k <- 0L
  for (imp in c("mode","knn")) {
    message("Tuning LASSO: ",imp)
    fits <- lapply(1:5,function(f) fit_path(load_pair(paste0("fold_",f),imp)))
    aucs <- sapply(fits,function(obj) {
      pp <- predict(obj$fit,newx=obj$q$z,s=lambda_grid,type="response")
      apply(pp,2,function(p) as.numeric(pROC::auc(get_roc(obj$q$actual,p))))
    })
    mean_auc <- rowMeans(aucs)
    best <- which.max(mean_auc); lam <- lambda_grid[best]
    selected[[imp]] <- data.frame(model="LASSO",imputation=imp,lambda=lam,
                                  mean_cv_auc=mean_auc[best])
    tuning[[imp]] <- data.frame(imputation=imp,lambda=lambda_grid,
                          mean_roc_auc=mean_auc,sd_roc_auc=apply(aucs,1,sd))
    for(f in 1:5) {
      obj <- fits[[f]]; p <- predict_lasso(obj,lam)
      k <- k+1L
      allpred[[k]] <- make_predictions("LASSO",imp,f,obj$q$actual,p)
    }
  }
  write.csv(do.call(rbind,allpred),"lasso_cv_predictions.csv",row.names=FALSE)
  write.csv(do.call(rbind,selected),file.path(out,"lasso_selected_lambda.csv"),row.names=FALSE)
  write.csv(do.call(rbind,tuning),file.path(out,"lasso_grid_search.csv"),row.names=FALSE)
  do.call(rbind,selected)
}
lasso_robust <- function(selected) {
  rec <- list(); pred <- list(); k <- 0L
  for(imp in c("mode","knn")) for(rate in c(10,20,30)) for(seed in 42:44) for(f in 1:5) {
    prefix <- sprintf("miss_%d_seed_%d_fold_%d_%s_",rate,seed,f,imp)
    read_rob <- function(split) read.csv(file.path("robustness_datasets",
        paste0(prefix,split,".csv")),colClasses="character",check.names=TRUE)
    tr <- read_rob("train"); va <- read_rob("test")
    stopifnot(!anyNA(tr),!anyNA(va),
      identical(tr$poisonous,read_data(paste0("fold_",f),imp,"train")$poisonous),
      identical(va$poisonous,read_data(paste0("fold_",f),imp,"test")$poisonous))
    obj <- fit_path(prepare_pair(tr,va))
    p <- predict_lasso(obj,selected$lambda[selected$imputation==imp])
    k <- k+1L
    rec[[k]] <- data.frame(model="LASSO",imputation=imp,missingness=rate,
                           seed=seed,fold=f,as.list(metrics(obj$q$actual,p)))
    pred[[k]] <- cbind(data.frame(missingness=rate,seed=seed),
                         make_predictions("LASSO",imp,f,obj$q$actual,p))
    message(prefix,"LASSO AUC: ",round(rec[[k]]$roc_auc,5))
  }
  m <- do.call(rbind,rec)
  write.csv(m,file.path(out,"lasso_robustness_recomputed_fold_metrics.csv"),row.names=FALSE)
  write.csv(do.call(rbind,pred),file.path(out,"lasso_robustness_predictions.csv"),row.names=FALSE)
  m
}
combine_robustness <- function(lasso) {
  tree <- read.csv("tree_robustness_results/robustness_fold_metrics.csv")
  fields <- c("model","imputation","missingness","seed","fold",measures)
  m <- rbind(tree[fields],lasso[fields])
  stopifnot(nrow(m)==270,!anyDuplicated(m[fields[1:5]]))
  seed <- aggregate(m[measures],m[fields[1:4]],mean)
  keys <- fields[1:3]
  mu <- aggregate(seed[measures],seed[keys],mean)
  sig <- aggregate(seed[measures],seed[keys],sd)
  stopifnot(identical(mu[keys],sig[keys]))
  names(mu)[-(1:3)] <- paste0("mean_",measures)
  names(sig)[-(1:3)] <- paste0("sd_",measures)
  summary <- cbind(mu,sig[-(1:3)])
  base <- read.csv(file.path(out,"cv_comparison.csv"))
  base$missingness <- 0
  base[paste0("sd_",measures)] <- NA_real_
  summary <- rbind(base[names(summary)],summary)
  summary <- summary[order(summary$model,summary$imputation,summary$missingness),]
  write.csv(m,file.path(out,"robustness_fold_metrics.csv"),row.names=FALSE)
  write.csv(seed,file.path(out,"robustness_seed_metrics.csv"),row.names=FALSE)
  write.csv(summary,file.path(out,"robustness_summary.csv"),row.names=FALSE)
  cols <- c("Decision Tree"="#D55E00","Random Forest"="#0072B2","LASSO"="#009E73")
  for(metric in measures) {
    groups <- split(summary,interaction(summary$model,summary$imputation,drop=TRUE))
    ymin <- min(summary[[paste0("mean_",metric)]]-
      ifelse(is.na(summary[[paste0("sd_",metric)]]),0,summary[[paste0("sd_",metric)]]))
    ymin <- max(0,min(.95,floor(ymin*100)/100-.005))
    png(file.path(out,paste0("robustness_",metric,".png")),width=1800,height=1200,res=180)
    par(mar=c(5,5,4,2))
    plot(NA,xlim=c(0,30),ylim=c(ymin,1.002),xlab="Additional missingness (%)",
         ylab=gsub("_"," ",metric),main=paste("Robustness:",gsub("_"," ",metric)),xaxt="n")
    axis(1,at=c(0,10,20,30)); grid()
    for(d in groups) {
      y <- d[[paste0("mean_",metric)]]; sd <- d[[paste0("sd_",metric)]]
      col <- cols[d$model[1]]; lty <- if(d$imputation[1]=="knn") 1 else 2
      lines(d$missingness,y,type="b",pch=if(lty==1) 19 else 1,col=col,lty=lty,lwd=2)
      ok <- is.finite(sd)&sd>0
      if(any(ok)) arrows(d$missingness[ok],pmax(0,y[ok]-sd[ok]),
          d$missingness[ok],pmin(1,y[ok]+sd[ok]),angle=90,code=3,length=.04,col=col)
    }
    legend("bottomleft",legend=vapply(groups,function(d) paste(d$model[1],d$imputation[1]),""),
      col=vapply(groups,function(d) unname(cols[d$model[1]]),""),
      lty=vapply(groups,function(d) if(d$imputation[1]=="knn") 1 else 2,1),
      lwd=2,bty="n",cex=.8)
    dev.off()
  }
  print(summary,row.names=FALSE)
}
# Training-only interpretation; no test outcomes used.
interpret_models <- function(selected) {
  dir.create(file.path(out,"interpretation"),showWarnings=FALSE)
  dest <- file.path(out,"interpretation")
  for(imp in c("mode","knn")) {
    tr <- read_data("final",imp,"train")
    pair <- prepare_pair(tr,tr)
    for(model in c("Decision Tree","Random Forest")) {
      tag <- model_tag(model,imp)
      params <- read.csv(file.path(out_dir,paste0(tag,"_best_params.csv")))
      fit <- fit_model(model,pair$train,params,final=TRUE)
      v <- sort(if(model=="Decision Tree") fit$variable.importance else fit$variable.importance,
                decreasing=TRUE)
      write.csv(data.frame(feature=names(v),importance=as.numeric(v)),
                file.path(dest,paste0(tag,"_importance.csv")),row.names=FALSE)
      if(length(v)) {
        png(file.path(dest,paste0(tag,"_importance.png")),width=1600,height=1050,res=150)
        par(mar=c(5,11,4,2)); barplot(rev(head(v,12)),horiz=TRUE,las=1,
            main=paste(model,imp),xlab=if(model=="Decision Tree") "Tree variable importance" else "Permutation importance",
            col="#527E69")
        dev.off()
      }
      if(model=="Decision Tree") {
        png(file.path(dest,paste0(tag,"_tree.png")),width=2000,height=1300,res=150)
        rpart.plot::rpart.plot(fit,type=2,extra=104,fallen.leaves=TRUE)
        dev.off()
      }
    }
    obj <- fit_path(pair)
    co <- as.matrix(coef(obj$fit,s=selected$lambda[selected$imputation==imp]))
    co <- data.frame(feature=rownames(co),coefficient=co[,1])
    co <- co[co$feature!="(Intercept)" & co$coefficient!=0,]
    co <- co[order(-abs(co$coefficient)),]
    write.csv(co,file.path(dest,paste0("lasso_",imp,"_coefficients.csv")),row.names=FALSE)
  }
}
final_test_all <- function(selected) {
  rec <- list(); preds <- list(); k <- 0L
  for(imp in c("mode","knn")) {
    pair <- load_pair("final",imp)
    for(model in c("Decision Tree","Random Forest","LASSO")) {
      if(model=="LASSO") {
        obj <- fit_path(pair)
        p <- predict_lasso(obj,selected$lambda[selected$imputation==imp])
      } else {
        pars <- read.csv(file.path(out_dir,paste0(model_tag(model,imp),"_best_params.csv")))
        p <- predict_prob(model,fit_model(model,pair$train,pars,final=TRUE),pair$test)
      }
      k <- k+1L
      rec[[k]] <- data.frame(model=model,imputation=imp,as.list(metrics(pair$test$poisonous,p)))
      preds[[k]] <- make_predictions(model,imp,NA_integer_,pair$test$poisonous,p)
    }
  }
  write.csv(do.call(rbind,rec),file.path(out,"heldout_all_six_metrics.csv"),row.names=FALSE)
  write.csv(do.call(rbind,preds),file.path(out,"heldout_all_six_predictions.csv"),row.names=FALSE)
  print(do.call(rbind,rec),row.names=FALSE)
}
