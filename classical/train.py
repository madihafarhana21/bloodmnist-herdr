"""Classical (non-deep-learning) baseline for BloodMNIST.

Pipeline: flatten 28x28x3 pixels -> scale to [0, 1] -> PCA (fit on train only)
-> either multinomial logistic regression or LightGBM.

A small grid over each model family is scored on the VAL split; the best
config overall is the one evaluated on TEST and reported through
common/evaluate.report("classical", ...). The test split is touched exactly once.

Run from the repo root:  python -m classical.train
"""
import sys
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb
from medmnist import BloodMNIST
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.evaluate import report  # noqa: E402

SEED = 0
N_CLASSES = 8


def load(split):
    ds = BloodMNIST(split=split, download=True, size=28)
    X = ds.imgs.reshape(len(ds.imgs), -1).astype(np.float32) / 255.0
    y = ds.labels.ravel().astype(int)
    return X, y


def pca_params(pca):
    return pca.components_.size + pca.mean_.size + (pca.n_components_ if pca.whiten else 0)


def fit_logreg(Ztr, ytr, C):
    clf = LogisticRegression(C=C, max_iter=3000, random_state=SEED)
    clf.fit(Ztr, ytr)
    return clf, clf.coef_.size + clf.intercept_.size


def fit_lgbm(Ztr, ytr, Zva, yva, num_leaves):
    clf = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.05, num_leaves=num_leaves,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=SEED, n_jobs=-1, verbose=-1,
    )
    clf.fit(Ztr, ytr, eval_set=[(Zva, yva)],
            callbacks=[lgb.early_stopping(50, verbose=False)])
    # "parameters" for a GBDT: one threshold per split node + one value per leaf.
    trees = clf.booster_.dump_model()["tree_info"]
    n_nodes = sum(2 * t["num_leaves"] - 1 for t in trees)
    return clf, n_nodes


def main():
    Xtr, ytr = load("train")
    Xva, yva = load("val")
    Xte, yte = load("test")
    print(f"train {Xtr.shape}  val {Xva.shape}  test {Xte.shape}")

    candidates = []  # (val_acc, val_logloss, desc, clf, pca, n_params, seconds)
    for k in (50, 100, 200):
        t0 = time.perf_counter()
        pca = PCA(n_components=k, whiten=True, random_state=SEED).fit(Xtr)
        pca_s = time.perf_counter() - t0
        Ztr, Zva = pca.transform(Xtr), pca.transform(Xva)

        for C in (0.01, 0.1, 1.0):
            t0 = time.perf_counter()
            clf, n = fit_logreg(Ztr, ytr, C)
            secs = pca_s + time.perf_counter() - t0
            p = clf.predict_proba(Zva)
            acc, ll = accuracy_score(yva, p.argmax(1)), log_loss(yva, p)
            desc = f"logreg  k={k:<3} C={C}"
            print(f"{desc:<32} val_acc={acc:.4f} val_logloss={ll:.4f} ({secs:.1f}s)")
            candidates.append((acc, ll, desc, clf, pca, pca_params(pca) + n, secs))

        for leaves in (15, 31, 63):
            t0 = time.perf_counter()
            clf, n = fit_lgbm(Ztr, ytr, Zva, yva, leaves)
            secs = pca_s + time.perf_counter() - t0
            p = clf.predict_proba(Zva)
            acc, ll = accuracy_score(yva, p.argmax(1)), log_loss(yva, p)
            desc = f"lgbm    k={k:<3} leaves={leaves} iters={clf.best_iteration_}"
            print(f"{desc:<32} val_acc={acc:.4f} val_logloss={ll:.4f} ({secs:.1f}s)")
            candidates.append((acc, ll, desc, clf, pca, pca_params(pca) + n, secs))

    # Best val accuracy; ties broken by lower val log-loss.
    best = max(candidates, key=lambda c: (c[0], -c[1]))
    acc, ll, desc, clf, pca, n_params, secs = best
    print(f"\nselected: {desc}  (val_acc={acc:.4f})")

    y_prob = clf.predict_proba(pca.transform(Xte))
    assert y_prob.shape[1] == N_CLASSES
    report("classical", yte, y_prob, train_seconds=secs, n_params=n_params)


if __name__ == "__main__":
    main()
