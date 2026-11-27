import numpy as np, pandas as pd, json
rng = np.random.default_rng(42)
X = np.load("X_full.npy", mmap_mode="r"); y = np.load("y_full.npy"); day = np.load("day_full.npy")
N = 100000
vc = pd.Series(y).value_counts()
# proportional sampling, but keep at least min(count, 60) rows of every class so rare classes stay evaluable
idx_all = []
for cls, cnt in vc.items():
    ci = np.where(y == cls)[0]
    n = max(int(round(N * cnt / len(y))), min(cnt, 60))
    n = min(n, cnt)
    idx_all.append(rng.choice(ci, n, replace=False))
idx = np.sort(np.concatenate(idx_all))
np.save("sample_idx.npy", idx)
Xs = np.asarray(X[idx]); ys = y[idx]; ds = day[idx]
np.save("Xs.npy", Xs); np.save("ys.npy", ys); np.save("ds.npy", ds)
print(Xs.shape); print(pd.Series(ys).value_counts())
