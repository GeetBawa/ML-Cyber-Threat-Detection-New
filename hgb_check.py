import numpy as np, time, warnings
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
warnings.filterwarnings("ignore")
X=np.load("Xs.npy"); y=np.load("ys.npy")
tr,va=train_test_split(np.arange(len(X)),test_size=0.2,stratify=y,random_state=7)
for kw in [dict(learning_rate=0.1,l2_regularization=0.0),
           dict(learning_rate=0.1,l2_regularization=1.0),
           dict(learning_rate=0.05,l2_regularization=1.0,min_samples_leaf=20),
           dict(learning_rate=0.1,l2_regularization=1.0,max_leaf_nodes=15)]:
    t=time.time(); m=HistGradientBoostingClassifier(max_iter=100,early_stopping=False,random_state=0,**kw).fit(X[tr],y[tr])
    p=m.predict(X[va]); print(kw, "acc=%.4f macroF1=%.4f %.0fs"%(accuracy_score(y[va],p),f1_score(y[va],p,average="macro"),time.time()-t),flush=True)
