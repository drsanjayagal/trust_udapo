"""Load UCI tabular data, build Dirichlet federated splits, and return
train/validation/test partitions. Falls back to synthetic data if UCI
download fails (the fallback is logged explicitly)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from ucimlrepo import fetch_ucirepo
import logging

logger = logging.getLogger(__name__)

def load_adult():
    """UCI Adult; binary target. Returns X (DataFrame), y (Series)."""
    ds = fetch_ucirepo(id=2)
    X = ds.data.features.copy()
    y = ds.data.targets.copy().iloc[:, 0]
    y = (y.astype(str).str.strip() == ">50K").astype(int)
    return X, y

def load_credit():
    """UCI Default of Credit Card Clients; binary target."""
    ds = fetch_ucirepo(id=350)
    X = ds.data.features.copy()
    y = ds.data.targets.copy().iloc[:, 0]
    y = (y.astype(int) > 0).astype(int)
    return X, y

def load_covertype(subsample=50000, seed=42):
    """UCI Covertype with stratified subsample for tractability."""
    ds = fetch_ucirepo(id=31)
    X = ds.data.features.copy()
    y = ds.data.targets.copy().iloc[:, 0].astype(int)
    if subsample and subsample < len(y):
        X, _, y, _ = train_test_split(
            X, y, train_size=subsample, stratify=y, random_state=seed)
    return X, y

def build_preprocessor(X):
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler())])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("enc", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                unknown_value=-1))])
    return ColumnTransformer([("num", num_pipe, num_cols),
                              ("cat", cat_pipe, cat_cols)])

def dirichlet_split(y, n_clients, alpha, seed=42):
    """Return list of index arrays, one per client, with Dirichlet label skew."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    classes = np.unique(y)
    client_idx = [[] for _ in range(n_clients)]
    for c in classes:
        c_idx = idx[y == c]
        rng.shuffle(c_idx)
        props = rng.dirichlet([alpha] * n_clients)
        splits = (np.cumsum(props) * len(c_idx)).astype(int)[:-1]
        for k, part in enumerate(np.split(c_idx, splits)):
            client_idx[k].extend(part.tolist())
    return [np.array(sorted(ci)) for ci in client_idx]

def prepare_dataset(name, n_clients=5, alpha=0.5, seed=42):
    loaders = {"adult": load_adult, "credit": load_credit,
               "covertype": load_covertype}
    try:
        X, y = loaders[name]()
        source = "uci"
    except Exception as e:
        logger.warning("UCI load failed (%s); using synthetic fallback.", e)
        rng = np.random.default_rng(seed)
        n, d = 5000, 10
        X = pd.DataFrame(rng.normal(size=(n, d)),
                         columns=[f"f{i}" for i in range(d)])
        y = pd.Series((X["f0"] + X["f1"] > 0).astype(int))
        source = "synthetic"

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=seed)
    pre = build_preprocessor(X_tr)
    X_tr_t = pre.fit_transform(X_tr)
    X_val_t = pre.transform(X_val)
    X_te_t = pre.transform(X_te)
    client_idx = dirichlet_split(y_tr.values, n_clients, alpha, seed)
    clients = [(X_tr_t[idx], y_tr.values[idx]) for idx in client_idx]
    return {
        "clients": clients,
        "val": (X_val_t, y_val.values),
        "test": (X_te_t, y_te.values),
        "preprocessor": pre,
        "source": source,
        "name": name,
    }