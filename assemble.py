import numpy as np, pandas as pd, json, gc
meta = json.load(open("parts/meta.json")); feat=meta["feat"]; names=meta["names"]
keep = np.load("parts/keepmask.npy")
log = json.load(open("clean_log_stage1.json"))
Xs=[];ys=[];ds=[]
off=0
for n in names:
    X=np.load(f"parts/{n}_X.npy"); y=pd.read_pickle(f"parts/{n}_y.pkl").values
    k=keep[off:off+len(X)]; off+=len(X)
    Xs.append(X[k]); ys.append(y[k]); ds.append(np.array([n.split("-")[0]]*int(k.sum())))
    del X; gc.collect()
X=np.concatenate(Xs); y=np.concatenate(ys); day=np.concatenate(ds); del Xs; gc.collect()
print(X.shape)
nun=np.array([len(np.unique(X[:,j])) for j in range(X.shape[1])])
const=[feat[j] for j in range(len(feat)) if nun[j]<=1]
red=[]
if "Fwd Header Length.1" in feat:
    a=feat.index("Fwd Header Length.1"); b=feat.index("Fwd Header Length")
    if np.array_equal(X[:,a],X[:,b]): red=["Fwd Header Length.1"]
drop=set(const+red)
idx=[j for j,c in enumerate(feat) if c not in drop]
X=X[:,idx]; feat2=[feat[j] for j in idx]
log.update({"constant_cols":const,"redundant_cols":red,"n_features_final":len(feat2),"clean_rows":int(len(y))})
vc=pd.Series(y).value_counts()
log["clean_labels"]={k:int(v) for k,v in vc.items()}
log["clean_by_day"]={k:int(v) for k,v in pd.Series(day).value_counts().items()}
np.save("X_full.npy",X); np.save("y_full.npy",y.astype(str)); np.save("day_full.npy",day.astype(str))
json.dump(feat2,open("features.json","w")); json.dump(log,open("clean_log.json","w"),indent=1)
print(json.dumps(log,indent=1))
