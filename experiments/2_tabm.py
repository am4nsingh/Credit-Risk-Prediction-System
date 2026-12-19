import sys, os, json, time, subprocess, numpy as np, pandas as pd
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch, tabm, rtdl_num_embeddings as rne
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import roc_auc_score
C=json.load(open('cols.json')); CAT=C['CATS']+['addr_state']; RICH=C['BASE']+['fico','addr_state']+C['BUREAU']; NUM=[c for c in RICH if c not in CAT]
T=pd.Timestamp; dev='cpu'; torch.set_num_threads(12); import contextlib
def fit(tr,es,ev,seed=0,epochs=15,patience=2,bs=2048,k=8):
    torch.manual_seed(seed); np.random.seed(seed)
    med=tr[NUM].median(); miss=[c for c in NUM if tr[c].isna().mean()>.01]
    qt=QuantileTransformer(n_quantiles=1000,output_distribution='normal',subsample=200000,random_state=seed).fit(tr[NUM].fillna(med))
    keep=[i for i,c in enumerate(NUM) if tr[c].nunique()>1]
    card=[tr[c].cat.categories.size+1 for c in CAT]
    def X(d):
        n=qt.transform(d[NUM].fillna(med))[:,keep].astype('float32'); c=[d[v].cat.codes.values.astype("int64")+1 for v in CAT]+[d[m].isna().values.astype('int64') for m in miss]
        return torch.tensor(n,device=dev),torch.tensor(np.stack(c,1).astype('int64'),device=dev)
    (a,b),(ea,eb),(va,vb)=X(tr),X(es),X(ev); y=torch.tensor(tr.is_default.values,device=dev,dtype=torch.float32)
    bins=rne.compute_bins(a,n_bins=16)
    m=tabm.TabM.make(n_num_features=a.shape[1],cat_cardinalities=card+[2]*len(miss),d_out=1,k=k,n_blocks=2,d_block=192,dropout=.2,num_embeddings=rne.PiecewiseLinearEmbeddings(bins,d_embedding=8,activation=False,version='B')).to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=1.5e-3,weight_decay=3e-4); amp=contextlib.nullcontext
    def pred(n,c):
        m.eval(); o=[]
        with torch.inference_mode(),amp():
            for i in range(0,len(n),8192): o.append(torch.sigmoid(m(n[i:i+8192],c[i:i+8192]).squeeze(-1).float()).mean(1))
        return torch.cat(o).cpu().numpy()
    best=(0,None,None,0)
    for e in range(epochs):
        m.train()
        for ix in torch.randperm(len(y),device=dev).split(bs):
            opt.zero_grad(set_to_none=True)
            with amp(): o=m(a[ix],b[ix]).squeeze(-1)
            l=torch.nn.functional.binary_cross_entropy_with_logits(o.float(),y[ix,None].expand(-1,k)); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
        pe=pred(ea,eb); print('  epoch',e,'es auc %.4f'%roc_auc_score(es.is_default,pe),time.strftime('%X'),flush=True); s=roc_auc_score(es.is_default,pe)
        if s>best[0]: best=(s,pe,pred(va,vb),e)
        elif e-best[3]>=patience: break
    return best
if __name__=='__main__':
    d=pd.read_parquet('compact.parquet'); d=d[d.issue_d<'2015-10-01']
    F=[('2013-08-01','2014-11-01','2015-01-01','2015-03-01'),('2013-08-01','2015-02-01','2015-04-01','2015-06-01'),('2013-08-01','2015-06-01','2015-08-01','2015-10-01')]; r=[]
    for k,f in enumerate(F):
        t=time.time(); p=[T(x) for x in f]; i=d.issue_d; tr,es,ev=[d[(i>=p[j])&(i<p[j+1])] for j in range(3)]
        b=fit(tr,es,ev); np.savez(f'preds/tabm_{k}.npz',es=b[1],ev=b[2]); r.append(roc_auc_score(ev.is_default,b[2])); print('tabm fold %d AUC %.4f best epoch %d (%.0fs)'%(k,r[-1],b[3],time.time()-t),flush=True)
    print('tabm mean %.4f DONE'%np.mean(r))
