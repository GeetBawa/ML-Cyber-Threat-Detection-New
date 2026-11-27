import numpy as np, pandas as pd, time, warnings, sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, FunctionTransformer, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
warnings.filterwarnings("ignore")
X=np.load("Xs.npy"); y=np.load("ys.npy"); day=np.load("ds.npy")
le=LabelEncoder().fit(y); yi=le.transform(y); classes=list(le.classes_); B=classes.index("BENIGN")
slog_f=lambda a: np.sign(a)*np.log1p(np.abs(a))
slog=FunctionTransformer(slog_f)
def models(seed):
    return {
     "GaussianNB": make_pipeline(slog, StandardScaler(), GaussianNB()),
     "LogReg": make_pipeline(slog, StandardScaler(), LogisticRegression(max_iter=200, random_state=seed)),
     "DecisionTree": DecisionTreeClassifier(random_state=seed),
     "RandomForest": RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed),
     "HistGB": HistGradientBoostingClassifier(max_iter=100, early_stopping=False, l2_regularization=1.0, random_state=seed),
     "MLP": make_pipeline(slog, StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,32), max_iter=80, early_stopping=True, random_state=seed)),
    }
def predict_all(m, Xt):
    P=m.predict_proba(Xt); cl=m.classes_ if hasattr(m,"classes_") else m[-1].classes_
    Pf=np.zeros((len(Xt),len(classes))); Pf[:,cl]=P; return Pf.argmax(1)
def metrics(yt, pr):
    yb=(yt!=B); pb=(pr!=B)
    dr=(pb&yb).sum()/max(yb.sum(),1); fpr=(pb&~yb).sum()/max((~yb).sum(),1)
    return dict(accuracy=accuracy_score(yt,pr), macro_f1=f1_score(yt,pr,average="macro",zero_division=0), det_rate=dr, fpr=fpr)
rows=[]; t0=time.time()
def log(tag, **kw):
    rows.append(dict(kw)); pd.DataFrame(rows).to_csv("exp2_results.csv", index=False)
SEEDS=[0,1,2]
for s in SEEDS:
    rng=np.random.default_rng(1000+s)
    tr,te=train_test_split(np.arange(len(X)), test_size=0.2, stratify=yi, random_state=s)
    Xtr,Xte,ytr,yte=X[tr],X[te],yi[tr],yi[te]
    sd=Xtr.std(0)+1e-9
    # surrogate for transfer attack
    sc=StandardScaler().fit(slog_f(Xtr)); sur=LogisticRegression(max_iter=300).fit(sc.transform(slog_f(Xtr)),(ytr!=B).astype(int))
    w=sur.coef_[0]
    fm=models(s)
    for name,m in fm.items():
        m.fit(Xtr,ytr)
        # A. multiplicative noise
        for eps in [0,0.05,0.1,0.2,0.4]:
            Xn=Xte*(1+eps*rng.standard_normal(Xte.shape)).astype(np.float32)
            log("noise",seed=s,model=name,test="noise",level=eps,**metrics(yte,predict_all(m,Xn)))
        # B. feature dropout (zero-fill)
        for pdrop in [0,0.05,0.1,0.2,0.3]:
            mask=rng.random(Xte.shape)>=pdrop
            log("dropout",seed=s,model=name,test="dropout",level=pdrop,**metrics(yte,predict_all(m,Xte*mask)))
        # E. transfer evasion on attack flows
        att=(yte!=B)
        for eps in [0,0.1,0.25,0.5]:
            Xa=Xte.copy()
            if eps>0:
                z=sc.transform(slog_f(Xte[att])); z2=z-eps*np.sign(w)   # push toward benign side of surrogate
                rawz=z2*sc.scale_+sc.mean_
                Xa[att]=np.maximum(np.sign(rawz)*np.expm1(np.abs(rawz)), np.minimum(Xtr.min(0),0)).astype(np.float32)
            log("evasion",seed=s,model=name,test="evasion",level=eps,**metrics(yte,predict_all(m,Xa)))
        print(f"[{time.time()-t0:5.0f}s] seed{s} {name} A/B/E done",flush=True)
    # C. reduced attack prevalence in training
    for frac in [1.0,0.25,0.05,0.01]:
        keep=np.ones(len(ytr),bool); att_tr=np.where(ytr!=B)[0]
        drop=rng.choice(att_tr, int(len(att_tr)*(1-frac)), replace=False); keep[drop]=False
        for name,m in models(s).items():
            m.fit(Xtr[keep],ytr[keep])
            log("imbalance",seed=s,model=name,test="attack_fraction",level=frac,**metrics(yte,predict_all(m,Xte)))
        print(f"[{time.time()-t0:5.0f}s] seed{s} imbalance frac={frac} done",flush=True)
    # D. unseen attack families: train Mon-Wed, test Thu-Fri (binary detection)
    tr_d=np.isin(day[tr],["Monday","Tuesday","Wednesday"]); 
    te_d=np.isin(day[te],["Thursday","Friday"])
    yb_tr=(ytr[tr_d]!=B).astype(int)
    for name,m in models(s).items():
        m.fit(Xtr[tr_d],yb_tr)
        pr=m.predict(Xte[te_d]); yt=yte[te_d]
        for cls in sorted(set(yt)):
            sel=yt==cls
            if cls==B: log("zeroday",seed=s,model=name,test="benign_fpr",level=classes[cls],value=float((pr[sel]==1).mean()),n=int(sel.sum()))
            else: log("zeroday",seed=s,model=name,test="unseen_detect",level=classes[cls],value=float((pr[sel]==1).mean()),n=int(sel.sum()))
    print(f"[{time.time()-t0:5.0f}s] seed{s} zero-day done",flush=True)
print("DONE",flush=True)
