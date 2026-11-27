import numpy as np, pandas as pd, json, time, warnings
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score
warnings.filterwarnings("ignore")
feat=json.load(open("features.json"))
Xc=np.load("Xs.npy"); yc=(np.load("ys.npy")!="BENIGN").astype(int)
ix=lambda n: feat.index(n)
def shared(dur_s,sp,dp,sb,db):
    dur=np.maximum(dur_s,1e-6); tp=sp+dp; tb=sb+db
    return np.column_stack([dur_s,sp,dp,sb,db,tp/dur,tb/dur,sb/np.maximum(sp,1),db/np.maximum(dp,1),sp/np.maximum(tp,1),sb/np.maximum(tb,1)]).astype(np.float64)
names=["dur_s","spkts","dpkts","sbytes","dbytes","pkt_rate","byte_rate","s_mean_pkt","d_mean_pkt","src_pkt_share","src_byte_share"]
CIC=shared(Xc[:,ix("Flow Duration")]/1e6,Xc[:,ix("Total Fwd Packets")],Xc[:,ix("Total Backward Packets")],Xc[:,ix("Total Length of Fwd Packets")],Xc[:,ix("Total Length of Bwd Packets")])
up="/mnt/user-data/uploads/"
tr0=pd.read_csv(up+"UNSW_NB15_training-set.csv").drop(columns=["id"]); te0=pd.read_csv(up+"UNSW_NB15_testing-set.csv").drop(columns=["id"])
tr1=tr0.drop_duplicates().reset_index(drop=True); te1=te0.drop_duplicates().reset_index(drop=True)
fc=[c for c in tr0.columns if c not in("attack_cat","label")]; key=lambda d: pd.util.hash_pandas_object(d[fc+["attack_cat"]],index=False)
te1=te1[~te1.assign(h=key(te1)).h.isin(set(key(tr1))).values].reset_index(drop=True)
U=lambda d: shared(d.dur.values,d.spkts.values,d.dpkts.values,d.sbytes.values,d.dbytes.values)
Utr,Ute=U(tr1),U(te1); ytr_u,yte_u=tr1.label.values,te1.label.values
# distribution shift table
sh=pd.DataFrame({"CIC_median":np.median(CIC,0),"UNSW_median":np.median(np.vstack([Utr,Ute]),0),"CIC_mean":CIC.mean(0),"UNSW_mean":np.vstack([Utr,Ute]).mean(0)},index=names)
sh.to_csv("exp4_shift_table.csv"); print(sh.round(3).to_string(),flush=True)
print("attack prevalence: CIC %.3f  UNSW train %.3f test %.3f"%(yc.mean(),ytr_u.mean(),yte_u.mean()),flush=True)
slog=FunctionTransformer(lambda a: np.sign(a)*np.log1p(np.abs(a)))
def models(seed):
    return {"GaussianNB": make_pipeline(slog,StandardScaler(),GaussianNB()),
     "LogReg": make_pipeline(slog,StandardScaler(),LogisticRegression(max_iter=300,random_state=seed)),
     "DecisionTree": DecisionTreeClassifier(random_state=seed),
     "RandomForest": RandomForestClassifier(n_estimators=100,n_jobs=1,random_state=seed),
     "HistGB": HistGradientBoostingClassifier(max_iter=100,early_stopping=False,l2_regularization=1.0,random_state=seed),
     "MLP": make_pipeline(slog,StandardScaler(),MLPClassifier(hidden_layer_sizes=(64,32),max_iter=80,early_stopping=True,random_state=seed))}
def ev(m,X,y):
    p=m.predict_proba(X)[:,1]; pr=(p>=0.5).astype(int)
    tp=((y==1)&(pr==1)).sum(); fn=((y==1)&(pr==0)).sum(); fp=((y==0)&(pr==1)).sum(); tn=((y==0)&(pr==0)).sum()
    return dict(det_rate=tp/(tp+fn),fpr=fp/(fp+tn),bal_acc=balanced_accuracy_score(y,pr),f1=2*tp/(2*tp+fp+fn),auc=roc_auc_score(y,p))
rows=[]; t0=time.time()
cs_tr,cs_te=train_test_split(np.arange(len(CIC)),test_size=0.2,stratify=yc,random_state=0)
setups={"CIC->CIC (in-domain)":(CIC[cs_tr],yc[cs_tr],CIC[cs_te],yc[cs_te]),
        "UNSW->UNSW (in-domain)":(Utr,ytr_u,Ute,yte_u),
        "CIC->UNSW (cross)":(CIC,yc,np.vstack([Utr,Ute]),np.concatenate([ytr_u,yte_u])),
        "UNSW->CIC (cross)":(np.vstack([Utr,Ute]),np.concatenate([ytr_u,yte_u]),CIC,yc)}
for sname,(A,ya,B,yb) in setups.items():
    for seed in [0,1,2]:
        for name,m in models(seed).items():
            if seed>0 and name in("GaussianNB","LogReg"): continue
            m.fit(A,ya); rows.append(dict(setup=sname,seed=seed,model=name,**ev(m,B,yb)))
            pd.DataFrame(rows).to_csv("exp4_cross_results.csv",index=False)
        print(f"[{time.time()-t0:5.0f}s] {sname} seed{seed} done",flush=True)
print("DONE",flush=True)
