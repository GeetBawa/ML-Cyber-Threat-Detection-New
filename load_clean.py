import pandas as pd, numpy as np, glob, os, json, gc
folder = "/mnt/user-data/uploads"
files = sorted(glob.glob(folder + "/*.csv"))
log = {"per_file_raw": {}, "inf_values":0, "nan_values":0, "rows_with_nan_or_inf":0, "rows_negative_time":0}
feat = None
names=[]
for f in files:
    name = os.path.basename(f).replace("_pcap_ISCX.csv","")
    names.append(name)
    d = pd.read_csv(f, encoding="latin1", low_memory=False)
    d.columns = d.columns.str.strip()
    log["per_file_raw"][name] = int(len(d))
    lab = d["Label"].astype(str).str.strip()
    lab = lab.str.replace(r"^Web Attack.*?(Brute Force|XSS|Sql Injection)$", lambda m: "Web Attack - "+m.group(1), regex=True)
    X = d.drop(columns=["Label"]).apply(pd.to_numeric, errors="coerce").astype(np.float64)
    del d; gc.collect()
    if feat is None: feat = list(X.columns)
    X = X[feat]
    v = X.values
    log["inf_values"] += int(np.isinf(v).sum()); log["nan_values"] += int(np.isnan(v).sum())
    X = X.replace([np.inf,-np.inf], np.nan)
    bad = X.isna().any(axis=1).values
    log["rows_with_nan_or_inf"] += int(bad.sum())
    neg = ((X["Flow Duration"]<0)|(X["Flow IAT Min"]<0)|(X["Flow IAT Mean"]<0)|(X["Flow IAT Max"]<0)).values
    log["rows_negative_time"] += int((neg & ~bad).sum())
    keep = ~(bad|neg)
    X = X[keep].astype(np.float32).reset_index(drop=True); lab = lab[keep].reset_index(drop=True)
    h = pd.util.hash_pandas_object(X, index=False).values.astype(np.uint64)
    lh = pd.util.hash_pandas_object(lab, index=False).values.astype(np.uint64)
    h = h ^ (lh*np.uint64(1000003))
    np.save(f"parts/{name}_X.npy", X.values); np.save(f"parts/{name}_h.npy", h)
    pd.Series(lab).to_pickle(f"parts/{name}_y.pkl")
    print(name, log["per_file_raw"][name], "->", len(X), flush=True)
    del X, lab, h; gc.collect()
json.dump({"feat":feat,"names":names}, open("parts/meta.json","w"))
log["raw_rows"] = sum(log["per_file_raw"].values())
# global duplicate removal via hash (first occurrence kept)
H = np.concatenate([np.load(f"parts/{n}_h.npy") for n in names])
log["rows_after_nan_neg"] = int(len(H))
_, first_idx = np.unique(H, return_index=True)
keepmask = np.zeros(len(H), bool); keepmask[first_idx] = True
log["duplicates_removed"] = int((~keepmask).sum())
np.save("parts/keepmask.npy", keepmask)
print(json.dumps(log, indent=1))
json.dump(log, open("clean_log_stage1.json","w"), indent=1)
