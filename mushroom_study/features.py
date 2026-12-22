"""Training-only reduced-feature analysis, MCA and heatmap."""

import numpy as np
import pandas as pd

def feature_analysis(D, O):
    import matplotlib.pyplot as plt
    from sklearn.metrics import accuracy_score, roc_auc_score, recall_score
    from sklearn.preprocessing import OneHotEncoder
    O.mkdir(exist_ok=True, parents=True)
    Y='poisonous'; features=['odor','spore-print-color']
    def read(name): return pd.read_csv(D/(name+'.csv'),dtype=str)
    train=read('final_mode_train'); knn=read('final_knn_train')
    assert train[[Y]+features].equals(knn[[Y]+features])
    # Categorical lookup classifier: empirical training group probability,
    # training prevalence for unobserved combinations. Shared five folds.
    rows=[]
    for f in range(1,6):
        a=read(f'fold_{f}_mode_train'); b=read(f'fold_{f}_mode_test')
        for cols in ([features[0]],[features[1]],features):
            p=(a.assign(y=a[Y].eq('p').astype(int)).groupby(cols).y.mean())
            prob=b[cols].join(p.rename('prob'),on=cols).prob.fillna(a[Y].eq('p').mean())
            y=b[Y].eq('p'); pred=prob>=.5
            rows.append(dict(fold=f,features='+'.join(cols),accuracy=accuracy_score(y,pred),auc=roc_auc_score(y,prob),sensitivity=recall_score(y,pred),specificity=recall_score(~y,~pred),fn=int((y&~pred).sum()),fp=int((~y&pred).sum())))
    r=pd.DataFrame(rows); r.to_csv(O/'reduced_cv.csv',index=False); print(r.groupby('features').agg({'accuracy':'mean','auc':'mean','sensitivity':'mean','specificity':'mean','fn':'sum','fp':'sum'}).to_string())
    # Training-only joint class fractions and counts.
    a=train.assign(y=train[Y].eq('p').astype(int)); g=a.groupby(features).y.agg(['mean','size']); g.to_csv(O/'odor_spore_counts.csv');
    print('odor:',a.groupby('odor').y.agg(['mean','size']).to_string()); print('spore:',a.groupby('spore-print-color').y.agg(['mean','size']).to_string()); print('mixed',g[(g['mean']>0)&(g['mean']<1)]);print('joint groups',len(g))
    # Multiple correspondence analysis of all 21 nonconstant categorical features.
    # Indicator matrix correspondence analysis, centered and weighted by marginal masses.
    X=train.drop(columns=Y); X=X.loc[:,X.nunique()>1]; enc=OneHotEncoder(sparse_output=False,handle_unknown='ignore'); Z=enc.fit_transform(X); n,q=Z.shape; J=X.shape[1]; c=Z.mean(0)/J; S=(Z/J-c)/np.sqrt(n*c); U,s,Vt=np.linalg.svd(S,full_matrices=False); coords=U[:,:2]*s[:2]*np.sqrt(n); inertia=s*s; pct=100*inertia[:2]/inertia.sum(); print('MCA',X.shape,Z.shape,pct)
    fig,ax=plt.subplots(figsize=(7.4,4.8));
    for label,color in [('e','#287c8e'),('p','#b34d37')]:
        sel=train[Y].eq(label); ax.scatter(coords[sel,0],coords[sel,1],s=7,alpha=.25,c=color,label={'e':'Edible','p':'Poisonous'}[label],linewidths=0)
    ax.set(xlabel=f'Dimension 1 ({pct[0]:.1f}% inertia)',ylabel=f'Dimension 2 ({pct[1]:.1f}% inertia)',title='Multiple correspondence analysis: training set'); ax.legend(markerscale=2); fig.tight_layout();fig.savefig(O/'mca.png',dpi=200);plt.close(fig)
    # Heatmap of poison proportion, with training counts annotated.
    labels_o={'a':'Almond','l':'Anise','c':'Creosote','y':'Fishy','f':'Foul','m':'Musty','n':'None','p':'Pungent','s':'Spicy'}; labels_s={'k':'Black','n':'Brown','b':'Buff','h':'Chocolate','r':'Green','o':'Orange','u':'Purple','w':'White','y':'Yellow'}
    piv=g['mean'].unstack(); counts=g['size'].unstack(); fig,ax=plt.subplots(figsize=(8,5)); cm=plt.get_cmap('RdYlBu_r').copy(); cm.set_bad('#eeeeee'); im=ax.imshow(piv, vmin=0,vmax=1,cmap=cm,aspect='auto');
    for i in range(len(piv.index)):
     for j in range(len(piv.columns)):
      if pd.notna(counts.iloc[i,j]):
       v=piv.iloc[i,j]; ax.text(j,i,str(int(counts.iloc[i,j])),ha='center',va='center',fontsize=8,color='white' if v<.12 or v>.88 else 'black')
    ax.set_xticks(range(len(piv.columns)),[labels_s.get(x,x) for x in piv.columns],rotation=35,ha='right');ax.set_yticks(range(len(piv.index)),[labels_o.get(x,x) for x in piv.index]);ax.set(xlabel='Spore print color',ylabel='Odor',title='Poisonous fraction by odor and spore print color');fig.colorbar(im,ax=ax,label='Fraction poisonous');fig.tight_layout();fig.savefig(O/'heatmap.png',dpi=200);plt.close(fig)
