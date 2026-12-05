import argparse, os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from features import CAT_COLS, FEATURE_NUM, load_raw, load_target, make_features

SEED = 471

def log1p_mse(y, yhat):
    return float(np.mean((np.log1p(y) - np.log1p(np.clip(yhat, 0, None))) ** 2))

def remove_outliers(F, y, k=4.0):
    gfa = np.expm1(F["log_gfa"]).clip(lower=1)
    r = np.log1p(y) - np.log(gfa)
    med = np.median(r); mad = np.median(np.abs(r - med)) * 1.4826
    keep = np.abs(r - med) < k * mad
    return F[keep], y[keep], int((~keep).sum())

def linear_model(alpha):
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), FEATURE_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT_COLS),
    ])
    return make_pipeline(pre, Ridge(alpha=alpha))

def tree_pre():
    return ColumnTransformer([
        ("num", "passthrough", FEATURE_NUM),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), CAT_COLS),
    ])

def rf_model(min_leaf):
    return make_pipeline(tree_pre(), SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=300,
                                                                                             min_samples_leaf=min_leaf,
                                                                                             max_features=0.5,
                                                                                             n_jobs=-1,
                                                                                             random_state=SEED))

def hgb_model(lr, leaves):
    n_num = len(FEATURE_NUM)
    cat_mask = [False] * n_num + [True] * len(CAT_COLS)
    return make_pipeline(tree_pre(), HistGradientBoostingRegressor(
        learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=20,
        l2_regularization=1.0,
        max_iter=2000, categorical_features=cat_mask,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=50, random_state=SEED))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True); os.makedirs("models", exist_ok=True)
    
    Ftr = make_features(load_raw(os.path.join(args.data, "train")))
    ytr = load_target(os.path.join(args.data, "train"))
    Fdv = make_features(load_raw(os.path.join(args.data, "dev")))
    ydv = load_target(os.path.join(args.data, "dev"))

    results = []
    gfa_tr, gfa_dv = np.expm1(Ftr["log_gfa"]), np.expm1(Fdv["log_gfa"])
    base = np.median(ytr / gfa_tr.clip(lower=1)) * gfa_dv
    results.append(dict(model="baseline", param="-", outliers_removed=False, dev=log1p_mse(ydv, base)))
    Fcl, ycl, n_drop = remove_outliers(Ftr, ytr)
    print(f"removed {n_drop} outlier rows from train")

    configs = [("ridge", f"alpha={a}", lambda a=a: linear_model(a)) for a in [0.1, 1, 10, 100]]
    configs += [("random_forest", f"min_leaf={m}", lambda m=m: rf_model(m)) for m in [1, 3, 10]]
    configs += [("hist_gb", f"lr={lr},leaves={l}", lambda lr=lr, l=l: hgb_model(lr, l))
                for lr in  [0.03, 0.1] for l in [7, 15, 31]]
    
    best = None
    best_of = {}
    for name, param, make in configs:
        for clean in [False, True]:
            if name != "hist_gb" and not clean:
                continue
            X, y = (Fcl, ycl) if clean else (Ftr, ytr)
            m = make().fit(X, np.log1p(y))
            score = log1p_mse(ydv, np.expm1(m.predict(Fdv)))
            print(f"{name:14s} {param:20s} clean={clean}  dev log1p MSE = {score:.4f}")
            results.append(dict(model=name, param=param, outliers_removed=clean, dev=score))
            if best is None or score < best[0]:
                best = (score, name, param, clean, m)
            if clean and (name not in best_of or score < best_of[name][0]):
                best_of[name] = (score, param, make)

    ens = VotingRegressor([("hgb", best_of["hist_gb"][2]()), ("rf", best_of["random_forest"][2]())])
    ens.fit(Fcl, np.log1p(ycl))  
    score = log1p_mse(ydv, np.expm1(ens.predict(Fdv)))
    param = f"hgb[{best_of['hist_gb'][1]}] + rf[{best_of['random_forest'][1]}]"
    print(f"{'ensemble':14s} {param}  dev log1p MSE = {score:.4f}")
    results.append(dict(model="ensemble", param=param, outliers_removed=True, dev=score))
    if score < best[0]:
        best = (score, "ensemble", param, True, ens)
    

    df = pd.DataFrame(results)
    df.to_csv("results/tuning.csv", index=False)
    score, name, param, clean, model = best
    print(f"\nBEST: {name} {param} clean={clean}  dev log1p MSE = {score:.4f}") 
    joblib.dump(model, "models/task11.joblib", compress=3)

# fig (1) best dev score / model family vs baseline
    fam = df[df.outliers_removed | (df.model == "baseline")].groupby("model")["dev"].min().sort_values()
    plt.figure(figsize=(5, 3))
    plt.barh(fam.index, fam.values, color="tab:blue")
    plt.axvline(0.9141, ls="--", c="k", label="reference (0.914)")
    plt.xlabel("dev log1p MSE (lower is better)"); plt.legend(); plt.tight_layout()
    plt.savefig("results/model_comparison.png", dpi=150); plt.close()

# fig (2) predicted vs actual on dev - submission modell=
    pred = np.expm1(model.predict(Fdv))
    plt.figure(figsize=(4, 4))
    plt.scatter(np.log1p(ydv), np.log1p(np.clip(pred, 0, None)), s=3, alpha=0.3)
    lim = [0, np.log1p(ydv).max()]
    plt.plot(lim, lim, "k--", lw=1)
    plt.xlabel("actual log(1+GHG)"); plt.ylabel("predicted log(1+GHG)")
    plt.title(f"{name} on dev"); plt.tight_layout()
    plt.savefig("results/pred_vs_actual.png", dpi=150); plt.close()
if __name__ == "__main__":
    main()
