import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from config import XGB_PARAMS


def train_xgb(X_train: np.ndarray, y_train: np.ndarray) -> xgb.XGBClassifier:
    params = dict(XGB_PARAMS)
    positives = int(np.sum(y_train == 1))
    negatives = int(np.sum(y_train == 0))
    params["scale_pos_weight"] = negatives / max(positives, 1)
    clf = xgb.XGBClassifier(**params)
    clf.fit(X_train, y_train)
    return clf


def evaluate(clf: xgb.XGBClassifier, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    proba = clf.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_test)),
        "positives": int(np.sum(y_test == 1)),
        "auroc": float(roc_auc_score(y_test, proba)),
        "auprc": float(average_precision_score(y_test, proba)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "proba": proba,
    }
