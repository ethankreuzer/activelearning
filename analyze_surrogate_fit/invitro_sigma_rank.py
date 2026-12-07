"""Tau-free in-vitro check: Spearman of MC-dropout SD with absolute error, raw and within 10 groups of predicted mean (section 3.4)."""
import glob, numpy as np, pandas as pd
from scipy.stats import spearmanr
root='/home/mila/k/kreuzere/finetune_minimol/'
lab=pd.read_csv(glob.glob(root+'data/surrogate_v1/pprop/*nvitro*.csv')[0])
for seed in (0,1):
    p=pd.read_csv(root+f'outputs/surrogate_pprop_v1/stage2_v1/e7b59f31/seed{seed}/predictions_invitro.csv')
    m=p.merge(lab,on='smiles')
    sd=np.sqrt(m.variance); err=(m['mean']-m.pprop).abs()
    g=pd.qcut(m['mean'].rank(method='first'),10,labels=False)
    within=np.mean([spearmanr(sd[g==i],err[g==i])[0] for i in range(10)])
    print(seed,len(p),len(m),'raw %.3f within-mean(10 groups) %.3f sd-mean rank corr %.3f'%(spearmanr(sd,err)[0],within,spearmanr(sd,m['mean'])[0]),'pprop quantiles',m.pprop.quantile([0,.5,1]).round(2).tolist())
