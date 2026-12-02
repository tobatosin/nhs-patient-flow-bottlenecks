"""Model pipelines and threshold helpers shared by the prediction scripts (RQ2 and RQ3).

All preprocessing (imputation, scaling, one-hot encoding) sits inside a scikit-learn Pipeline,
so it is fitted on the training data of each fold only. This prevents information leaking from
the test data into the model.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CTX = ["benchmark_group", "region"]  # contextual variables included in every model, including baselines


def make_model(alg, num, C=0.5, depth=2, lr=0.05, leaf=10, iters=100, seed=42):
    """Logistic regression or gradient boosting, with the numeric inputs `num` plus the context variables."""
    if alg == "logistic":
        pre = ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
            ("ctx", OneHotEncoder(handle_unknown="ignore"), CTX)])
        return Pipeline([("prep", pre), ("model", LogisticRegression(C=C, max_iter=5000))])
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("ctx", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CTX)])
    return Pipeline([("prep", pre), ("model", HistGradientBoostingClassifier(
        max_depth=depth, max_iter=iters, learning_rate=lr, min_samples_leaf=leaf,
        l2_regularization=1.0, random_state=seed))])


def thr_for_recall(y, p, target=.8):
    """Highest probability threshold that still finds at least `target` of the positive cases."""
    y, p = np.asarray(y), np.asarray(p)
    pos = np.sort(p[y == 1])[::-1]
    if len(pos) == 0:
        return .5
    return pos[int(np.ceil(target * len(pos))) - 1]


def at_thr(y, p, thr):
    """Recall, precision and counts when every case with probability >= thr is flagged."""
    y = np.asarray(y)
    f = np.asarray(p) >= thr
    tp, fp, fn = (f & (y == 1)).sum(), (f & (y == 0)).sum(), (~f & (y == 1)).sum()
    return dict(recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1), tp=tp, fp=fp, fn=fn, flagged=tp + fp)
