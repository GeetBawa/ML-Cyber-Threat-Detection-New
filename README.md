# ICMMDU 2027 experiment package (CIC-IDS2017, ML threat detection)
Run order: load_clean.py -> assemble.py -> make_sample.py -> exp1_accuracy.py 3 -> exp2_robust.py
Sample: 100,096 stratified flows (seed 42) from 2,495,100 cleaned flows. Models: GaussianNB, LogReg, DecisionTree, RandomForest, HistGB (l2=1.0), MLP(64,32).
Exp1: 3x repeated stratified 5-fold CV. Exp2: 3 random 80/20 splits (seeds 0-2).
Note: HistGB l2_regularization=1.0 was set after the default (l2=0) diverged on rare classes (diagnosed in hgb_check.py); disclose in the paper.
Environment: Python 3, scikit-learn 1.9.1, 1 CPU, 3 GB RAM. UNSW-NB15 was not used.

UNSW-NB15 (added): exp3_unsw.py = official train/test partition and a deduplicated variant (duplicates removed; test rows also present in train removed). exp4_cross.py = binary attack detection on 11 features computable in both datasets, in-domain vs cross-dataset. Cross-dataset features are NOT semantically identical (CIC bytes are payload only; UNSW bytes include headers), see exp4_shift_table.csv.
