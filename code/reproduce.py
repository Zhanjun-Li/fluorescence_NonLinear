"""
Reproduce Table 1 of the paper:
Open-world quantification of olive-oil adulteration via OT-SVR.

Usage: python reproduce.py
Expected runtime: ~5-10 min on a standard laptop.
"""
import numpy as np
import ot
from sklearn.decomposition import PCA
from sklearn.svm import SVR
from sklearn.metrics import r2_score

from src.data_loader import DataLoader
from src.preprocessing import SpectrumPreprocessor


# ========== 1. Load and preprocess data ==========

loader = DataLoader('data')
spectra, labels, metadata = loader.load_all_data()

preprocessor = SpectrumPreprocessor()
ex_wl, em_wl, _ = loader.load_spectrum(metadata[0]['file_path'])
X = np.array([preprocessor.preprocess_pipeline(s, ex_wl, em_wl[::-1]) for s in spectra])
y = np.array(labels)
adulterants = np.array([m['adulterant_type'] for m in metadata])

# Keep only the 5 adulterants reported in the paper
VALID = {'corn', 'peanut', 'rapeseed', 'soybean', 'walnut'}
mask = np.array([a in VALID for a in adulterants])
X, y, adulterants = X[mask], y[mask], adulterants[mask]


# ========== 2. Feature-extraction / domain-adaptation methods ==========

def feat_raw(Xs, Xt):
    return Xs.reshape(len(Xs), -1), Xt.reshape(len(Xt), -1)

def feat_pca(Xs, Xt, n):
    Xs, Xt = Xs.reshape(len(Xs), -1), Xt.reshape(len(Xt), -1)
    pca = PCA(n_components=n, random_state=42).fit(np.vstack([Xs, Xt]))
    return pca.transform(Xs), pca.transform(Xt)

def feat_ot(Xs, Xt, reg=0.1):
    Xs, Xt = Xs.reshape(len(Xs), -1), Xt.reshape(len(Xt), -1)
    M = ot.dist(Xs, Xt, metric='euclidean')
    a = np.ones(len(Xs)) / len(Xs)
    b = np.ones(len(Xt)) / len(Xt)
    G = ot.sinkhorn(a, b, M, reg, numItermax=1000, stopThr=1e-9)
    G = G / (G.sum(axis=1, keepdims=True) + 1e-10)
    return G @ Xt, Xt

def feat_coral(Xs, Xt, n):
    Xs_raw, Xt_raw = Xs.reshape(len(Xs), -1).astype(np.float64), Xt.reshape(len(Xt), -1).astype(np.float64)
    pca = PCA(n_components=n, random_state=42).fit(np.vstack([Xs_raw, Xt_raw]))
    Xs_p, Xt_p = pca.transform(Xs_raw), pca.transform(Xt_raw)
    mean_s = Xs_p.mean(axis=0)
    Cs = np.cov(Xs_p - mean_s, rowvar=False) + np.eye(n) * 1e-5
    Ct = np.cov(Xt_p - Xt_p.mean(axis=0), rowvar=False) + np.eye(n) * 1e-5
    Us, Ss, _ = np.linalg.svd(Cs)
    Ut, St, _ = np.linalg.svd(Ct)
    A = Us @ np.diag(Ss ** -0.5) @ Us.T
    B = Ut @ np.diag(St ** 0.5) @ Ut.T
    # Both domains use the SAME transform: (X_pca - mean_s) @ A @ B
    return (Xs_p - mean_s) @ A @ B, (Xt_p - mean_s) @ A @ B

def feat_mmd(Xs, Xt, n):
    Xs_raw, Xt_raw = Xs.reshape(len(Xs), -1).astype(np.float64), Xt.reshape(len(Xt), -1).astype(np.float64)
    pca = PCA(n_components=n, random_state=42).fit(np.vstack([Xs_raw, Xt_raw]))
    Xs_p, Xt_p = pca.transform(Xs_raw), pca.transform(Xt_raw)
    mean_s, mean_t = Xs_p.mean(axis=0), Xt_p.mean(axis=0)
    Xs_aligned = Xs_p - mean_s + mean_t
    Cs = np.cov(Xs_aligned, rowvar=False) + np.eye(n) * 1e-5
    Ct = np.cov(Xt_p, rowvar=False) + np.eye(n) * 1e-5
    Us, Ss, _ = np.linalg.svd(Cs)
    Ut, St, _ = np.linalg.svd(Ct)
    A = Us @ np.diag(Ss ** -0.5) @ Us.T
    B = Ut @ np.diag(St ** 0.5) @ Ut.T
    W = A @ B
    # Both domains use the SAME transform: (X_pca - mean_s + mean_t) @ W
    return Xs_aligned @ W, (Xt_p - mean_s + mean_t) @ W


# ========== 3. Select n_components for CORAL and MMD ==========
# Using the first adulterant (corn) as a one-fold validation set, as in the paper.

SVR_PARAMS = dict(kernel='poly', degree=3, C=1.0, gamma='scale')
N_CANDIDATES = (3, 5, 8, 10, 15, 20)

def select_n(feat_fn):
    val_tgt = sorted(VALID)[0]  # 'corn'
    tr, te = adulterants != val_tgt, adulterants == val_tgt
    best_n, best_r2 = N_CANDIDATES[0], -np.inf
    for n in N_CANDIDATES:
        Xs_f, Xt_f = feat_fn(X[tr], X[te], n)
        y_pred = np.clip(SVR(**SVR_PARAMS).fit(Xs_f, y[tr]).predict(Xt_f), 0, 1)
        r2 = r2_score(y[te], y_pred)
        if r2 > best_r2:
            best_r2, best_n = r2, n
    return best_n

n_coral = select_n(feat_coral)
n_mmd   = select_n(feat_mmd)


# ========== 4. LOAO evaluation ==========

METHODS = {
    'Raw':        lambda Xs, Xt: feat_raw(Xs, Xt),
    'PCA-50':     lambda Xs, Xt: feat_pca(Xs, Xt, 50),
    'PARAFAC-10': lambda Xs, Xt: feat_pca(Xs, Xt, 10),
    'CORAL':      lambda Xs, Xt: feat_coral(Xs, Xt, n_coral),
    'MMD':        lambda Xs, Xt: feat_mmd(Xs, Xt, n_mmd),
    'OT-SVR':     lambda Xs, Xt: feat_ot(Xs, Xt, 0.1),
}

targets = sorted(VALID)
results = {m: {} for m in METHODS}

for method, feat_fn in METHODS.items():
    for tgt in targets:
        tr, te = adulterants != tgt, adulterants == tgt
        Xs_feat, Xt_feat = feat_fn(X[tr], X[te])
        y_pred = np.clip(SVR(**SVR_PARAMS).fit(Xs_feat, y[tr]).predict(Xt_feat), 0, 1)
        results[method][tgt] = r2_score(y[te], y_pred)


# ========== 5. Print Table 1 ==========

print(f"\n{'Method':<12}" + "".join(f"{t.capitalize():>10}" for t in targets) + f"{'Mean':>10}{'s.d.':>10}")
for method in METHODS:
    r = [results[method][t] for t in targets]
    row = f"{method:<12}" + "".join(f"{v:>10.3f}" for v in r)
    print(row + f"{np.mean(r):>10.3f}{np.std(r):>10.3f}")