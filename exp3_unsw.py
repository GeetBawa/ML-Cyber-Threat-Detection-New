import numpy as np, pandas as pd, time, warnings, json
from sklearn.preprocessing import StandardScaler, FunctionTransformer, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, balanced_accuracy_score, matthews_corrcoef, roc_auc_score, confusion_matrix
warnings.filterwarnings("ignore")
up="/mnt/user-data/uploads/"
tr0=pd.read_csv(up+"UNSW_NB15_training-set.csv").drop(columns=["id"]); te0=pd.read_csv(up+"UNSW_NB15_testing-set.csv").drop(columns=["id"])
info={"train_raw":len(tr0),"test_raw":len(te0)}
# deduplicated variant
tr1=tr0.drop_duplicates().reset_index(drop=True); te1=te0.drop_duplicates().reset_index(drop=True)
info["train_dedup"]=len(tr1); info["test_dedup_within"]=len(te1)
fc=[c for c in tr0.columns if c not in("attack_cat","label")]
key=lambda d: pd.util.hash_pandas_object(d[fc+["attack_cat"]],index=False)
leak=te1.assign(h=key(te1)).h.isin(set(key(tr1))); info["test_rows_also_in_train_removed"]=int(leak.sum())
te1=te1[~leak.values].reset_index(drop=True); info["test_dedup_final"]=len(te1)
info["train_dedup_classes"]=tr1.attack_cat.value_counts().to_dict(); info["test_dedup_classes"]=te1.attack_cat.value_counts().to_dict()
json.dump(info,open("unsw_info.json","w"),indent=1); print(json.dumps(info,indent=1),flush=True)
cat=["proto","service","state"]
def prep(tr,te):
    keep_proto=set(tr.proto.value_counts().index[:15])
    def f(d):
        d=d.copy(); d["proto"]=d.proto.where(d.proto.isin(keep_proto),"other"); return d
    a,b=f(tr),f(te)
    A=pd.get_dummies(a[fc],columns=cat,dtype=np.float32); B=pd.get_dummies(b[fc],columns=cat,dtype=np.float32).reindex(columns=A.columns,fill_value=0)
    return A.values.astype(np.float32),B.values.astype(np.float32),list(A.columns)
slog=FunctionTransformer(lambda a: np.sign(a)*np.log1p(np.abs(a)))
def models(seed):
    return {
     "GaussianNB": make_pipeline(slog, StandardScaler(), GaussianNB()),
     "LogReg": make_pipeline(slog, StandardScaler(), LogisticRegression(max_iter=300, random_state=seed)),
     "DecisionTree": DecisionTreeClassifier(random_state=seed),
     "RandomForest": RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed),
     "HistGB": HistGradientBoostingClassifier(max_iter=100, early_stopping=False, l2_regularization=1.0, random_state=seed),
     "MLP": make_pipeline(slog, StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,32), max_iter=80, early_stopping=True, random_state=seed)),
    }
rows=[]; preds={}; t0=time.time(); cms={}
for variant,(tr,te) in {"official":(tr0,te0),"dedup":(tr1,te1)}.items():
    Xtr,Xte,cols=prep(tr,te)
    le=LabelEncoder().fit(tr.attack_cat); ytr=le.transform(tr.attack_cat); yte=le.transform(te.attack_cat); classes=list(le.classes_); N=classes.index("Normal")
    for seed in [0,1,2]:
        for name,m in models(seed).items():
            if seed>0 and name in("GaussianNB","LogReg"): continue
            ts=time.time(); m.fit(Xtr,ytr); ft=time.time()-ts
            ts=time.time(); P=m.predict_proba(Xte); pt=time.time()-ts
            cl=m.classes_ if hasattr(m,"classes_") else m[-1].classes_
            Pf=np.zeros((len(Xte),len(classes))); Pf[:,cl]=P; pr=Pf.argmax(1)
            p,rc,f1,_=precision_recall_fscore_support(yte,pr,average="macro",zero_division=0)
            yb=(yte!=N).astype(int); pb=(pr!=N).astype(int); tp=((yb==1)&(pb==1)).sum(); fn=((yb==1)&(pb==0)).sum(); fp=((yb==0)&(pb==1)).sum(); tn=((yb==0)&(pb==0)).sum()
            rows.append(dict(variant=variant,seed=seed,model=name,accuracy=accuracy_score(yte,pr),macro_precision=p,macro_recall=rc,macro_f1=f1,weighted_f1=f1_score(yte,pr,average="weighted",zero_division=0),
              mcc=matthews_corrcoef(yte,pr),bin_recall=tp/(tp+fn),bin_precision=tp/max(tp+fp,1),bin_f1=2*tp/(2*tp+fp+fn),bin_fpr=fp/(fp+tn),bin_fnr=fn/(fn+tp),bin_auc=roc_auc_score(yb,1-Pf[:,N]),fit_s=ft,predict_ms_per_1k=pt/len(Xte)*1e6))
            if seed==0:
                preds[(variant,name)]=(yte,pr); cms[f"{variant}__{name}"]=confusion_matrix(yte,pr,labels=range(len(classes)))
            pd.DataFrame(rows).to_csv("exp3_unsw_results.csv",index=False)
            print(f"[{time.time()-t0:5.0f}s] {variant} seed{seed} {name:13s} acc={rows[-1]['accuracy']:.4f} macroF1={f1:.4f} binF1={rows[-1]['bin_f1']:.4f}",flush=True)
    np.save(f"unsw_classes_{variant}.npy",np.array(classes))
# bootstrap CI on macro-F1 (seed 0)
rng=np.random.default_rng(0); ci=[]
for (variant,name),(yt,pr) in preds.items():
    bs=[]
    for _ in range(300):
        i=rng.integers(0,len(yt),len(yt)); bs.append(f1_score(yt[i],pr[i],average="macro",zero_division=0))
    ci.append(dict(variant=variant,model=name,macro_f1_ci_lo=np.percentile(bs,2.5),macro_f1_ci_hi=np.percentile(bs,97.5)))
pd.DataFrame(ci).to_csv("exp3_unsw_bootstrap_ci.csv",index=False)
np.savez("exp3_unsw_confusion.npz",**cms)
print("DONE",flush=True)
