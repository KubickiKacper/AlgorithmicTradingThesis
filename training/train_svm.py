import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_svm_dataset(df, lookback: int):
    returns = df["log_return"].values
    X, y = [], []
    for i in range(lookback, len(returns)):
        window = returns[i - lookback:i]
        target = 1 if returns[i] > 0 else 0
        X.append(window)
        y.append(target)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def train_svm_model(train_df, lookback: int = 20, C: float = 1.0, kernel: str = "rbf", threshold: float = 0.55):
    X, y = build_svm_dataset(train_df, lookback)

    model = make_pipeline(
        StandardScaler(),
        SVC(C=C, kernel=kernel, probability=True, gamma="scale", class_weight="balanced")
    )

    model.fit(X, y)
    return model, threshold
