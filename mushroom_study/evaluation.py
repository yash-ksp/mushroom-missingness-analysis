"""Exact binomial intervals for held-out accuracy, sensitivity and specificity."""

import pandas as pd
from scipy.stats import binomtest

def write_heldout_intervals():
    d=pd.read_csv("group_results/heldout_all_six_predictions.csv")
    rows=[]
    for (model,imp),g in d.groupby(["model","imputation"]):
        for metric,subset in [("accuracy",g),("sensitivity",g[g.actual=="p"]),("specificity",g[g.actual=="e"])]:
            k=int((subset.actual==subset.predicted).sum()); n=len(subset)
            ci=binomtest(k,n).proportion_ci(confidence_level=.95,method="exact")
            rows.append(dict(model=model,imputation=imp,metric=metric,correct=k,n=n,estimate=k/n,lower=ci.low,upper=ci.high))
    pd.DataFrame(rows).to_csv("group_results/heldout_exact_ci.csv",index=False)
