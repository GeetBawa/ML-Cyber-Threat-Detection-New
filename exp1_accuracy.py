import numpy as np, pandas as pd, time, json, warnings, sys
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, FunctionTransformer, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
    balanced_accuracy_score, matthews_corrcoef, roc_auc_score, confusion_matrix)
warnings.filterwarnings("ignore")
X = np.load("Xs.npy"); y = np.load("ys.npy")
le = LabelEncoder().fit(y); yi = le.transform(y); classes = list(le.classes_)
benign = classes.index("BENIGN")
slog = FunctionTransformer(lambda a: np.sign(a)*np.log1p(np.abs(a)))
def models(seed):
    return {
     "GaussianNB": make_pipeline(slog, StandardScaler(), GaussianNB()),
     "LogReg": make_pipeline(slog, StandardScaler(), LogisticRegression(max_iter=200, random_state=seed)),
     "DecisionTree": DecisionTreeClassifier(random_state=seed),
     "RandomForest": RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed),
     "HistGB": HistGradientBoostingClassifier(max_iter=100, early_stopping=False, l2_regularization=1.0, random_state=seed),
     "MLP": make_pipeline(slog, StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,32), max_iter=80, early_stopping=True, random_state=seed)),
    }
REPEATS = int(sys.argv[1]) if len(sys.argv)>1 else 2
rows=[]; cms={}
t0=time.time()
for r in range(REPEATS):
    skf = StratifiedKFold(5, shuffle=True, random_state=100+r)
    for f,(tr,te) in enumerate(skf.split(X,yi)):
        for name,m in models(r).items():
            ts=time.time(); m.fit(X[tr],yi[tr]); fit_t=time.time()-ts
            ts=time.time(); P=m.predict_proba(X[te]); pred_t=time.time()-ts
            # align proba columns to all classes (a class may be absent from a train fold)
            cl = m.classes_ if hasattr(m,"classes_") else m[-1].classes_
            Pf=np.zeros((len(te),len(classes))); Pf[:,cl]=P
            pr=Pf.argmax(1); yt=yi[te]
            p,rc,f1,_=precision_recall_fscore_support(yt,pr,average="macro",zero_division=0)
            yb=(yt!=benign).astype(int); pb=(pr!=benign).astype(int); score=1-Pf[:,benign]
            tn=((yb==0)&(pb==0)).sum(); fp=((yb==0)&(pb==1)).sum(); fn=((yb==1)&(pb==0)).sum(); tp=((yb==1)&(pb==1)).sum()
            rows.append(dict(repeat=r,fold=f,model=name,
              accuracy=accuracy_score(yt,pr), macro_precision=p, macro_recall=rc, macro_f1=f1,
              weighted_f1=f1_score(yt,pr,average="weighted",zero_division=0),
              balanced_acc=balanced_accuracy_score(yt,pr), mcc=matthews_corrcoef(yt,pr),
              bin_recall=tp/(tp+fn), bin_precision=tp/max(tp+fp,1), bin_f1=2*tp/(2*tp+fp+fn),
              bin_fpr=fp/(fp+tn), bin_fnr=fn/(fn+tp), bin_auc=roc_auc_score(yb,score),
              fit_s=fit_t, predict_ms_per_1k=pred_t/len(te)*1000*1000))
            cm=confusion_matrix(yt,pr,labels=range(len(classes)))
            cms[name]=cms.get(name,0)+cm
            pd.DataFrame(rows).to_csv("exp1_results.csv",index=False)
            print(f"[{time.time()-t0:6.0f}s] rep{r} fold{f} {name:13s} acc={rows[-1]['accuracy']:.4f} macroF1={f1:.4f} fit={fit_t:.1f}s",flush=True)
np.savez("exp1_confusion.npz", classes=np.array(classes), **cms)
print("DONE",flush=True)
