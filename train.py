import pickle
import numpy as np
import scipy.io as sio
from scipy.optimize import least_squares
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold


MODEL_PATH = "model.pkl"


def _as_float_array(x):
    return np.asarray(x, dtype=float)


def _prepare_shapes(d_hat, BS_positions, p=None):
    d_hat = _as_float_array(d_hat)
    BS_positions = _as_float_array(BS_positions)
    if BS_positions.shape[0] != 2 and BS_positions.shape[1] == 2:
        BS_positions = BS_positions.T
    if d_hat.shape[0] != BS_positions.shape[1] and d_hat.shape[1] == BS_positions.shape[1]:
        d_hat = d_hat.T
    if p is not None:
        p = _as_float_array(p)
        if p.shape[0] != 2 and p.shape[1] == 2:
            p = p.T
        return d_hat, BS_positions, p
    return d_hat, BS_positions


def _robust_rho_cauchy(z, c=3.0):
    return (c * c / 2.0) * np.log1p((z / c) ** 2)


def _objective_value(x, d_corr, bs, sigma, anchor_weight):
    dist = np.linalg.norm(bs - x[None, :], axis=1)
    z = (dist - d_corr) / sigma
    return float(np.sum(anchor_weight * _robust_rho_cauchy(z, c=3.0)))


def _linear_initial_guess(d_corr, bs, weights):
    m = len(d_corr)
    ref = int(np.argmin(d_corr))
    A = []
    y = []
    br = bs[ref]
    dr = d_corr[ref]
    for i in range(m):
        if i == ref:
            continue
        bi = bs[i]
        di = d_corr[i]
        A.append(2.0 * (br - bi))
        y.append(di * di - dr * dr - np.dot(bi, bi) + np.dot(br, br))
    A = np.asarray(A, dtype=float)
    y = np.asarray(y, dtype=float)
    try:
        w = np.delete(weights, ref)
        Aw = A * np.sqrt(w)[:, None]
        yw = y * np.sqrt(w)
        x, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
        if np.all(np.isfinite(x)):
            return x
    except Exception:
        pass
    k = min(5, m)
    idx = np.argsort(d_corr)[:k]
    ww = 1.0 / np.maximum(d_corr[idx], 1e-6)
    return np.average(bs[idx], axis=0, weights=ww)


def _robust_multilateration_one(d_raw, bs, bias, sigma, anchor_weight):
    d_corr = np.asarray(d_raw, dtype=float) - bias
    d_corr = np.clip(d_corr, 1e-3, None)

    starts = []
    starts.append(_linear_initial_guess(d_corr, bs, anchor_weight))
    starts.append(np.mean(bs, axis=0))
    k = min(5, len(d_corr))
    nearest = np.argsort(d_corr)[:k]
    ww = 1.0 / np.maximum(d_corr[nearest], 1e-6)
    starts.append(np.average(bs[nearest], axis=0, weights=ww))

    def residual(x):
        dist = np.linalg.norm(bs - x[None, :], axis=1)
        return np.sqrt(anchor_weight) * (dist - d_corr) / sigma

    best_x = None
    best_cost = np.inf
    margin = 80.0
    lo = np.min(bs, axis=0) - margin
    hi = np.max(bs, axis=0) + margin

    for x0 in starts:
        x0 = np.clip(np.asarray(x0, dtype=float), lo, hi)
        try:
            sol = least_squares(
                residual,
                x0,
                loss="soft_l1",
                f_scale=2.0,
                bounds=(lo, hi),
                max_nfev=120,
                xtol=1e-7,
                ftol=1e-7,
                gtol=1e-7,
            )
            cand = sol.x
            cost = _objective_value(cand, d_corr, bs, sigma, anchor_weight)
            if cost < best_cost and np.all(np.isfinite(cand)):
                best_x = cand
                best_cost = cost
        except Exception:
            continue

    if best_x is None:
        best_x = starts[0]

    return best_x, d_corr, best_cost


def _make_features(d_raw, d_corr, p_base, bs, sigma, anchor_weight):
    dist_base = np.linalg.norm(bs - p_base[None, :], axis=1)
    residual = dist_base - d_corr
    norm_residual = residual / sigma

    sorted_d = np.sort(d_corr)
    nearest_idx = np.argsort(d_corr)[:5]
    nearest_mask = np.zeros_like(d_corr)
    nearest_mask[nearest_idx] = 1.0

    obj = _objective_value(p_base, d_corr, bs, sigma, anchor_weight)

    feature = np.concatenate(
        [
            d_raw,
            d_corr,
            sorted_d,
            residual,
            np.abs(residual),
            norm_residual,
            np.abs(norm_residual),
            nearest_mask,
            p_base,
            np.array([obj, np.mean(d_corr), np.std(d_corr), np.min(d_corr), np.max(d_corr)]),
        ]
    )
    return feature


def _calibrate_from_training(d_hat_train, p_train, bs):
    true_dist = np.linalg.norm(p_train.T[:, None, :] - bs[None, :, :], axis=2)
    raw_residual = d_hat_train.T - true_dist

    bias = np.median(raw_residual, axis=0)
    mad = np.median(np.abs(raw_residual - bias[None, :]), axis=0)
    sigma = 1.4826 * mad
    sigma = np.clip(sigma, 1.0, 30.0)

    anchor_weight = 1.0 / (sigma * sigma)
    anchor_weight = anchor_weight / np.median(anchor_weight)

    return bias, sigma, anchor_weight


def _base_positions_and_features(d_hat, p, bs, bias, sigma, anchor_weight):
    n = d_hat.shape[1]
    p_base = np.zeros((n, 2), dtype=float)
    features = []
    for u in range(n):
        d_raw = d_hat[:, u]
        x, d_corr, _ = _robust_multilateration_one(d_raw, bs, bias, sigma, anchor_weight)
        p_base[u] = x
        features.append(_make_features(d_raw, d_corr, x, bs, sigma, anchor_weight))
    features = np.asarray(features, dtype=float)
    target_delta = p.T - p_base
    return p_base, features, target_delta


def train_model(mat_path="DH_FR1.mat", model_path=MODEL_PATH):
    data = sio.loadmat(mat_path, squeeze_me=False)
    d_hat, BS_positions, p = _prepare_shapes(data["d_hat"], data["BS_positions"], data["p"])
    bs = BS_positions.T

    bias, sigma, anchor_weight = _calibrate_from_training(d_hat, p, bs)
    p_base, X, y_delta = _base_positions_and_features(d_hat, p, bs, bias, sigma, anchor_weight)

    residual_model = ExtraTreesRegressor(
        n_estimators=350,
        min_samples_leaf=3,
        max_features=0.85,
        random_state=12223633,
        n_jobs=-1,
    )
    residual_model.fit(X, y_delta)

    model = {
        "bias": bias,
        "sigma": sigma,
        "anchor_weight": anchor_weight,
        "residual_model": residual_model,
        "eta": 0.16,
        "delta_max": 5.0,
    }

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    return model


def _evaluate_error(p_hat, p_true):
    err = np.linalg.norm(p_hat.T - p_true.T, axis=1)
    return {
        "mean": float(np.mean(err)),
        "median": float(np.median(err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "p90": float(np.percentile(err, 90)),
        "max": float(np.max(err)),
    }


def cross_validate(mat_path="DH_FR1.mat", n_splits=5):
    data = sio.loadmat(mat_path, squeeze_me=False)
    d_hat, BS_positions, p = _prepare_shapes(data["d_hat"], data["BS_positions"], data["p"])
    bs = BS_positions.T

    p_pred = np.zeros_like(p.T)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=12223633)

    for train_idx, val_idx in kf.split(np.arange(d_hat.shape[1])):
        d_train = d_hat[:, train_idx]
        p_train = p[:, train_idx]
        d_val = d_hat[:, val_idx]

        bias, sigma, anchor_weight = _calibrate_from_training(d_train, p_train, bs)
        _, X_train, y_train = _base_positions_and_features(d_train, p_train, bs, bias, sigma, anchor_weight)

        residual_model = ExtraTreesRegressor(
            n_estimators=250,
            min_samples_leaf=3,
            max_features=0.85,
            random_state=12223633,
            n_jobs=-1,
        )
        residual_model.fit(X_train, y_train)

        for pos, u in enumerate(val_idx):
            d_raw = d_val[:, pos]
            p_base, d_corr, j_base = _robust_multilateration_one(d_raw, bs, bias, sigma, anchor_weight)
            feat = _make_features(d_raw, d_corr, p_base, bs, sigma, anchor_weight)
            delta = residual_model.predict(feat.reshape(1, -1))[0]
            p_corr = p_base + delta
            j_corr = _objective_value(p_corr, d_corr, bs, sigma, anchor_weight)

            if (j_corr <= j_base * 1.16) and (np.linalg.norm(delta) <= 5.0):
                p_pred[u] = p_corr
            else:
                p_pred[u] = p_base

    return _evaluate_error(p_pred.T, p), p_pred.T


if __name__ == "__main__":
    # Keep train.py lightweight for repository submission.
    # Full 5-fold CV was used during experiment analysis, but the submission training script
    # only needs to reproduce the model file from DH_FR1.mat.
    train_model()
    print("Saved:", MODEL_PATH)