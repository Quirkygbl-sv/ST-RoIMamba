# Implements filter bank CSP with an SVM classifier.

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BANDS = [(f, f+4) for f in range(4, 40, 4)]


def bank(x, hz):
    for band in BANDS:
        sos = butter(4, band, btype="bandpass", fs=hz, output="sos")
        yield sosfiltfilt(sos, x, axis=-1).astype("float32")


class FBCSP:
    def fit(self, x, y, seed):
        labels = np.unique(y)
        self.filters = []
        for band in range(len(BANDS)):
            for k in (labels[:1] if len(labels) == 2 else labels):
                a, b = [x[mask, band].mean(0, dtype=float) for mask in (y == k, y != k)]
                _, w = eigh(a, a+b+1e-6*np.eye(len(a)))
                self.filters.append((band, w[:, [0, 1, -2, -1]]))
        raw = self.project(x)
        mi = mutual_info_classif(raw, y, random_state=seed)
        self.keep = np.argsort(-mi, kind="stable")[:12]
        self.scaler = StandardScaler().fit(raw[:, self.keep])
        return self.scaler.transform(raw[:, self.keep])

    def project(self, x):
        columns = []
        for b, w in self.filters:
            power = np.maximum(((x[:, b] @ w)*w).sum(axis=1), 1e-12)
            columns.append(np.log(power / power.sum(axis=1, keepdims=True)))
        return np.column_stack(columns)

    def transform(self, x):
        return self.scaler.transform(self.project(x)[:, self.keep])

    def classify(self, x, y, penalty):
        self.svm = SVC(C=penalty, kernel="rbf", gamma="scale", break_ties=True).fit(x, y)

    def scores(self, x):
        scores = self.svm.decision_function(x)
        return np.column_stack([-scores, scores]) if scores.ndim == 1 else scores
