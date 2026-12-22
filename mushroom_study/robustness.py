"""Generate shared robustness partitions using fixed folds, rates, and seeds."""

import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from .config import SEED, RATES, SEEDS
from .data import load_raw
from .missingness import hide_values
from .imputation import fit_mode, apply_mode, apply_knn

OUT = Path('robustness_datasets')


def robustness_inputs(raw_csv=None, rates=RATES, seeds=SEEDS, folds_to_run=range(1,6)):
    from types import SimpleNamespace
    args=SimpleNamespace(raw_csv=raw_csv,rates=rates,seeds=seeds,folds=folds_to_run)
    X,y = load_raw(args.raw_csv)
    X=X.replace('?', np.nan).reset_index(drop=True)
    y=y.reset_index(drop=True).rename('poisonous')
    assert len(X)==8124 and X.shape[1]==22 and set(y)=={'e','p'}
    Xtr, _, ytr, _=train_test_split(X,y,test_size=.20,random_state=SEED,stratify=y)
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED).split(Xtr,ytr))
    # Confirm original row order and split membership against all supplied mode CSVs.
    with zipfile.ZipFile('imputed_datasets.zip') as z:
        for f,(ti,vi) in enumerate(folds,1):
            a,b=Xtr.iloc[ti],Xtr.iloc[vi]
            mod=fit_mode(a)
            for name,d in [('train',a),('test',b)]:
                expected=pd.read_csv(z.open(f'fold_{f}_mode_{name}.csv'),dtype=str)
                reproduced=pd.concat([y.loc[d.index],apply_mode(mod,d)],axis=1).reset_index(drop=True)
                pd.testing.assert_frame_equal(expected,reproduced,check_dtype=False)
    print('Verified all 10 original mode fold files against reconstructed splits.',flush=True)
    OUT.mkdir(exist_ok=True)
    audit=[]
    for rate in args.rates:
        for seed in args.seeds:
            for f in args.folds:
                ti,vi=folds[f-1]; a,b=Xtr.iloc[ti],Xtr.iloc[vi]
                rng=np.random.default_rng(np.random.SeedSequence([seed,rate,f]))
                tr,ntr=hide_values(a,rng,rate/100)
                va,nva=hide_values(b,rng,rate/100)
                prefix=f'miss_{rate}_seed_{seed}_fold_{f}'
                paths=[OUT/f'{prefix}_{m}_{s}.csv' for m in ('mode','knn') for s in ('train','test')]
                audit.append(dict(missingness=rate,seed=seed,fold=f,train_masked=ntr,validation_masked=nva,train_observed=int(a.notna().sum().sum()),validation_observed=int(b.notna().sum().sum())))
                if all(p.exists() for p in paths):
                    print('Skipping existing',prefix,flush=True); continue
                print('Generating',prefix,flush=True)
                mod=fit_mode(tr)
                for method,pair in [('mode',(apply_mode(mod,tr),apply_mode(mod,va))),('knn',None)]:
                    if pair is None: pair=(apply_knn(tr,tr),apply_knn(tr,va))
                    for split,d in zip(('train','test'),pair):
                        assert not d.isna().any().any()
                        output=OUT/f'{prefix}_{method}_{split}.csv'
                        tmp=output.with_suffix('.tmp')
                        pd.concat([y.loc[d.index],d],axis=1).to_csv(tmp,index=False)
                        tmp.replace(output)
    pd.DataFrame(audit).to_csv(OUT/'mask_audit.csv',index=False)
    print('Done. Share robustness_datasets with your non-tree teammate.')
