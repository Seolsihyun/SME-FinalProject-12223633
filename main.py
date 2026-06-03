import os
import pickle
import numpy as np
import scipy.io as sio
from scipy.optimize import least_squares


MODEL_PATH = "model.pkl"


def _as_float_array(x):
    return np.asarray(x, dtype=float)


def _prepare_shapes(d_hat, BS_positions):
    d_hat = _as_float_array(d_hat)
    BS_positions = _as_float_array(BS_positions)

    if d_hat.ndim != 2:
        raise ValueError("d_hat must be a 2D array with shape (num_bs, num_user).")
    if BS_positions.ndim != 2:
        raise ValueError("BS_positions must be a 2D array with shape (2, num_bs).")

    # Expected shapes: d_hat = (18, N), BS_positions = (2, 18)
    if BS_positions.shape[0] != 2 and BS_positions.shape[1] == 2:
        BS_positions = BS_positions.T
    if d_hat.shape[0] != BS_positions.shape[1] and d_hat.shape[1] == BS_positions.shape[1]:
        d_hat = d_hat.T

    return d_hat, BS_positions


def _robust_rho_cauchy(z, c=3.0):
    return (c * c / 2.0) * np.log1p((z / c) ** 2)


def _objective_value(x, d_corr, bs, sigma, anchor_weight):
    dist = np.linalg.norm(bs - x[None, :], axis=1)
    z = (dist - d_corr) / sigma
    return float(np.sum(anchor_weight * _robust_rho_cauchy(z, c=3.0)))


def _linear_initial_guess(d_corr, bs, weights):
    # Linearized multilateration using the closest corrected-distance anchor as reference.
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
        # Derived from ||x-bi||^2 - ||x-br||^2 = di^2 - dr^2
        A.append(2.0 * (br - bi))
        y.append(di * di - dr * dr - np.dot(bi, bi) + np.dot(br, br))

    A = np.asarray(A, dtype=float)
    y = np.asarray(y, dtype=float)

    try:
        # Weighted solve. Use the non-reference anchor weights.
        w = np.delete(weights, ref)
        Aw = A * np.sqrt(w)[:, None]
        yw = y * np.sqrt(w)
        x, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
        if np.all(np.isfinite(x)):
            return x
    except Exception:
        pass

    # Fallback: weighted centroid of the nearest anchors.
    k = min(5, m)
    idx = np.argsort(d_corr)[:k]
    ww = 1.0 / np.maximum(d_corr[idx], 1e-6)
    return np.average(bs[idx], axis=0, weights=ww)


def _robust_multilateration_one(d_raw, bs, bias, sigma, anchor_weight):
    # Distance calibration
    d_corr = np.asarray(d_raw, dtype=float) - bias
    d_corr = np.clip(d_corr, 1e-3, None)

    # Build multiple stable initial guesses.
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

    # Loose bounds around BS layout, allowing outside points if necessary.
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


def _load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def your_algorithm(d_hat_u, BS_positions):
    model = _load_model()
    bs = _as_float_array(BS_positions).T if BS_positions.shape[0] == 2 else _as_float_array(BS_positions)

    if model is None:
        # Fallback when model file is absent: use uncalibrated robust multilateration.
        bias = np.zeros(bs.shape[0])
        sigma = np.ones(bs.shape[0])
        anchor_weight = np.ones(bs.shape[0])
        p_base, _, _ = _robust_multilateration_one(d_hat_u, bs, bias, sigma, anchor_weight)
        return p_base

    bias = model["bias"]
    sigma = model["sigma"]
    anchor_weight = model["anchor_weight"]
    residual_model = model.get("residual_model", None)
    eta = float(model.get("eta", 0.16))
    delta_max = float(model.get("delta_max", 5.0))

    p_base, d_corr, j_base = _robust_multilateration_one(d_hat_u, bs, bias, sigma, anchor_weight)

    if residual_model is None:
        return p_base

    feat = _make_features(np.asarray(d_hat_u, dtype=float), d_corr, p_base, bs, sigma, anchor_weight)
    delta = np.asarray(residual_model.predict(feat.reshape(1, -1))[0], dtype=float)
    p_corr = p_base + delta

    # Safety gate: apply residual correction only if it remains physically consistent.
    j_corr = _objective_value(p_corr, d_corr, bs, sigma, anchor_weight)
    correction_size = float(np.linalg.norm(delta))

    if (j_corr <= j_base * (1.0 + eta)) and (correction_size <= delta_max):
        return p_corr

    return p_base


def main():
    mat_path = "DH_FR1.mat"
    data = sio.loadmat(mat_path, squeeze_me=False)

    BS_positions = np.asarray(data["BS_positions"], dtype=float)
    d_hat = np.asarray(data["d_hat"], dtype=float)
    d_hat, BS_positions = _prepare_shapes(d_hat, BS_positions)

    num_user = d_hat.shape[1]
    p_hat = np.zeros((2, num_user), dtype=float)

    for u in range(num_user):
        p_hat[:, u] = your_algorithm(d_hat[:, u], BS_positions)

    return p_hat


if __name__ == "__main__":
    main()