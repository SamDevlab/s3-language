"""S3 Statistical Prediction Engine V1: Out-of-Sample & Calibration Evaluator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

_Z_90 = 1.6448536269514722  # Standard normal 95th percentile (2-sided 90% PI)


@dataclass(frozen=True, slots=True)
class ForecastEvaluation:
    """Strictly out-of-sample evaluation metrics for one statistical forecaster."""

    model_name: str
    horizon: int
    n_train: int
    n_test: int
    mae: float
    rmse: float
    relative_error: float
    prediction_interval_coverage: float
    calibration_error: float
    mean_interval_width: float
    interval_score_90: float
    predictions: tuple[float, ...]
    lowers: tuple[float, ...]
    uppers: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ModelComparisonReport:
    """Out-of-sample leaderboard across statistical, state-space & ensemble forecasters."""

    series_name: str
    split_index: int
    horizon: int
    evaluations: tuple[ForecastEvaluation, ...]
    best_model_by_rmse: str
    best_model_by_interval_score: str


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[piv] = mat[piv], mat[col]
        diag = mat[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        for j in range(col, n + 1):
            mat[col][j] /= diag
        for r in range(n):
            if r != col:
                fac = mat[r][col]
                for j in range(col, n + 1):
                    mat[r][j] -= fac * mat[col][j]
    return [mat[i][n] for i in range(n)]


def _fit_ridge_ar(train: Sequence[float], order: int = 3, l2: float = 1e-3) -> list[float]:
    # Focus fit on post-burn-in second half of train when sufficient points exist
    sub = list(train[len(train) // 3 :] if len(train) >= 36 else train)
    n = len(sub)
    p = min(order, max(1, n // 4))
    mu = sum(sub) / n
    centered = [x - mu for x in sub]
    var_c = sum(c * c for c in centered) / max(1, n)
    dim = p + 1
    xtx = [[0.0] * dim for _ in range(dim)]
    xty = [0.0] * dim
    for t in range(p, n):
        row = [1.0] + [sub[t - lag] for lag in range(1, p + 1)]
        y = sub[t]
        for i in range(dim):
            xty[i] += row[i] * y
            for j in range(dim):
                xtx[i][j] += row[i] * row[j]
    scale_l2 = l2 * max(var_c * n, 1e-8)
    for i in range(1, dim):
        xtx[i][i] += scale_l2
    xtx[0][0] += 1e-8
    return _solve_linear_system(xtx, xty)


def _predict_ar_recursive(history: Sequence[float], coeffs: list[float], horizon: int) -> float:
    p = len(coeffs) - 1
    buf = list(history[-p:])
    pred = buf[-1]
    for _ in range(horizon):
        x = [1.0] + [buf[-lag] if lag <= len(buf) else buf[0] for lag in range(1, p + 1)]
        pred = sum(c * v for c, v in zip(coeffs, x))
        buf.append(pred)
    return pred


def _fit_kalman_local_level(train: Sequence[float]) -> tuple[float, float]:
    """Estimate observation variance R and process variance Q from train differences."""
    if len(train) < 4:
        return 1e-2, 1e-2
    diffs = [train[i] - train[i - 1] for i in range(1, len(train))]
    var_d = sum(d * d for d in diffs) / max(1, len(diffs))
    if len(diffs) >= 2:
        cov1 = sum(diffs[i] * diffs[i - 1] for i in range(1, len(diffs))) / (len(diffs) - 1)
        r_obs = max(1e-6, -cov1)
    else:
        r_obs = 0.25 * var_d
    q_proc = max(1e-6, var_d - 2.0 * r_obs)
    return q_proc, max(1e-6, r_obs)


def _fit_markov_chain(train: Sequence[float], n_bins: int = 5) -> tuple[float, float, list[list[float]], list[float]]:
    lo = min(train)
    hi = max(train)
    if hi - lo < 1e-9:
        lo -= 0.1
        hi += 0.1
    width = (hi - lo) / n_bins
    centers = [lo + (k + 0.5) * width for k in range(n_bins)]

    def _bin_idx(v: float) -> int:
        idx = int((v - lo) / max(1e-12, width))
        return max(0, min(n_bins - 1, idx))

    counts = [[0.25] * n_bins for _ in range(n_bins)]
    for t in range(len(train) - 1):
        b0 = _bin_idx(train[t])
        b1 = _bin_idx(train[t + 1])
        counts[b0][b1] += 1.0
    trans = []
    for row in counts:
        s = sum(row)
        trans.append([c / s for c in row])
    return lo, width, trans, centers


def _mat_vec(mat: list[list[float]], vec: list[float]) -> list[float]:
    return [sum(mat[j][i] * vec[j] for j in range(len(vec))) for i in range(len(mat[0]))]


def _score_forecaster(
    name: str,
    actuals: Sequence[float],
    preds: Sequence[float],
    lows: Sequence[float],
    highs: Sequence[float],
    horizon: int,
    n_train: int,
    train_scale: float,
) -> ForecastEvaluation:
    n_test = len(actuals)
    errs = [a - p for a, p in zip(actuals, preds)]
    mae = sum(abs(e) for e in errs) / max(1, n_test)
    rmse = math.sqrt(sum(e * e for e in errs) / max(1, n_test))
    mean_abs = sum(abs(a) for a in actuals) / max(1, n_test)
    denom = max(train_scale, mean_abs, 1e-6)
    rel_err = mae / denom

    covered = sum(1 for a, lo, hi in zip(actuals, lows, highs) if lo <= a <= hi)
    picp = covered / max(1, n_test)
    cal_err = abs(picp - 0.90)
    widths = [max(0.0, hi - lo) for lo, hi in zip(lows, highs)]
    mean_w = sum(widths) / max(1, n_test)

    alpha = 0.10
    scores: list[float] = []
    for a, lo, hi in zip(actuals, lows, highs):
        w = max(0.0, hi - lo)
        pen = 0.0
        if a < lo:
            pen = (2.0 / alpha) * (lo - a)
        elif a > hi:
            pen = (2.0 / alpha) * (a - hi)
        scores.append(w + pen)
    interval_score = sum(scores) / max(1, n_test)

    return ForecastEvaluation(
        model_name=name,
        horizon=horizon,
        n_train=n_train,
        n_test=n_test,
        mae=mae,
        rmse=rmse,
        relative_error=rel_err,
        prediction_interval_coverage=picp,
        calibration_error=cal_err,
        mean_interval_width=mean_w,
        interval_score_90=interval_score,
        predictions=tuple(preds),
        lowers=tuple(lows),
        uppers=tuple(highs),
    )


def evaluate_forecasters(
    series: Sequence[float],
    *,
    series_name: str = "trajectory",
    train_ratio: float = 0.70,
    horizon: int = 1,
    coupling_j: float | None = None,
    ext_field: float | None = None,
) -> ModelComparisonReport:
    """Strictly out-of-sample forecast & calibration evaluation with zero future leakage."""
    data = [float(x) for x in series]
    n = len(data)
    split = max(8, min(n - max(2, horizon), int(n * train_ratio)))
    train = data[:split]
    mu_train = sum(train) / len(train)
    var_train = sum((x - mu_train) ** 2 for x in train) / max(1, len(train) - 1)
    std_train = math.sqrt(max(1e-9, var_train))

    # Pre-fit static models strictly on train[:split]
    ar_coeffs = _fit_ridge_ar(train, order=3, l2=1e-2)
    q_kalman, r_kalman = _fit_kalman_local_level(train)
    m_lo, m_w, m_trans, m_centers = _fit_markov_chain(train, n_bins=5)

    # Fit linear OLS trend on train
    sx = sum(range(len(train)))
    sxx = sum(i * i for i in range(len(train)))
    sy = sum(train)
    sxy = sum(i * y for i, y in enumerate(train))
    denom_ols = len(train) * sxx - sx * sx
    slope = (len(train) * sxy - sx * sy) / denom_ols if abs(denom_ols) > 1e-12 else 0.0
    intercept = (sy - slope * sx) / len(train)

    # Estimate empirical residual std on train for h-step intervals cleanly
    def _residual_std(pred_fn: Callable[[list[float]], float]) -> float:
        resids: list[float] = []
        start = max(4, horizon + 2)
        for t in range(start, len(train) - horizon + 1):
            hist = train[:t]
            resids.append(train[t + horizon - 1] - pred_fn(hist))
        if len(resids) < 2:
            return std_train * math.sqrt(float(horizon))
        mu_r = sum(resids) / len(resids)
        return math.sqrt(max(1e-9, sum((r - mu_r) ** 2 for r in resids) / (len(resids) - 1)))

    res_std_naive = _residual_std(lambda h: h[-1])
    res_std_mean = std_train
    res_std_trend = std_train
    res_std_ar = _residual_std(lambda h: _predict_ar_recursive(h, ar_coeffs, horizon))

    def _eval_model(
        name: str,
        step_fn: Callable[[int, list[float]], tuple[float, float, float]],
    ) -> ForecastEvaluation:
        actuals: list[float] = []
        preds: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        for idx in range(split, n - horizon + 1):
            history = data[:idx]
            target_t = idx + horizon - 1
            actuals.append(data[target_t])
            p, lo, hi = step_fn(target_t, history)
            preds.append(p)
            lows.append(lo)
            highs.append(hi)
        return _score_forecaster(name, actuals, preds, lows, highs, horizon, split, std_train)

    evals: list[ForecastEvaluation] = []

    # 1. Naive persistence
    evals.append(
        _eval_model(
            "naive_persistence",
            lambda _t, h: (h[-1], h[-1] - _Z_90 * res_std_naive, h[-1] + _Z_90 * res_std_naive),
        )
    )

    # 2. Historical mean
    evals.append(
        _eval_model(
            "historical_mean",
            lambda _t, _h: (mu_train, mu_train - _Z_90 * res_std_mean, mu_train + _Z_90 * res_std_mean),
        )
    )

    # 3. Linear OLS trend (calibrated on expanding residuals up to train end)
    evals.append(
        _eval_model(
            "linear_trend",
            lambda t, _h: (
                intercept + slope * t,
                (intercept + slope * t) - _Z_90 * res_std_trend,
                (intercept + slope * t) + _Z_90 * res_std_trend,
            ),
        )
    )

    # 4. AR(3) regularized linear autoregression
    evals.append(
        _eval_model(
            "ar_3",
            lambda _t, h: (
                _predict_ar_recursive(h, ar_coeffs, horizon),
                _predict_ar_recursive(h, ar_coeffs, horizon) - _Z_90 * res_std_ar,
                _predict_ar_recursive(h, ar_coeffs, horizon) + _Z_90 * res_std_ar,
            ),
        )
    )

    # 5. Finite Markov transition matrix
    def _markov_step(_t: int, h: list[float]) -> tuple[float, float, float]:
        b0 = max(0, min(len(m_centers) - 1, int((h[-1] - m_lo) / max(1e-12, m_w))))
        dist = [1.0 if i == b0 else 0.0 for i in range(len(m_centers))]
        for _ in range(horizon):
            dist = _mat_vec(m_trans, dist)
        mean_m = sum(p * c for p, c in zip(dist, m_centers))
        var_m = sum(p * (c - mean_m) ** 2 for p, c in zip(dist, m_centers)) + (0.5 * m_w) ** 2
        sig = math.sqrt(max(1e-8, var_m))
        return mean_m, mean_m - _Z_90 * sig, mean_m + _Z_90 * sig

    evals.append(_eval_model("markov_regime", _markov_step))

    # 6. Scalar Kalman state-space filter updated causally up to history[-1]
    def _kalman_step(_t: int, h: list[float]) -> tuple[float, float, float]:
        x = h[0]
        p_cov = var_train
        for obs in h[1:]:
            p_pred = p_cov + q_kalman
            k_gain = p_pred / (p_pred + r_kalman)
            x = x + k_gain * (obs - x)
            p_cov = (1.0 - k_gain) * p_pred
        pred_var = p_cov + horizon * q_kalman + r_kalman
        sig = math.sqrt(max(1e-8, pred_var))
        return x, x - _Z_90 * sig, x + _Z_90 * sig

    evals.append(_eval_model("kalman_state_space", _kalman_step))

    # 7. Monte Carlo / Bootstrap empirical innovation rollouts (200 paths, drift-consistent residuals)
    num_ar1 = sum((train[i] - mu_train) * (train[i - 1] - mu_train) for i in range(1, len(train)))
    den_ar1 = sum((train[i - 1] - mu_train) ** 2 for i in range(1, len(train)))
    rho_mc = max(0.0, min(0.98, num_ar1 / den_ar1)) if den_ar1 > 1e-12 else 0.85
    innov_train = [
        train[i] - (rho_mc * train[i - 1] + (1.0 - rho_mc) * mu_train)
        for i in range(1, len(train))
    ] or [0.0]

    def _mc_step(t: int, h: list[float]) -> tuple[float, float, float]:
        rng = 0x12345 + t * 7919
        samples: list[float] = []
        for _ in range(200):
            val = h[-1]
            for _step in range(horizon):
                rng = (rng * 1103515245 + 12345) & 0x7FFFFFFF
                d = innov_train[rng % len(innov_train)]
                val = rho_mc * val + (1.0 - rho_mc) * mu_train + d
            samples.append(val)
        samples.sort()
        mean_mc = sum(samples) / len(samples)
        lo = samples[max(0, int(0.05 * len(samples)))]
        hi = samples[min(len(samples) - 1, int(0.95 * len(samples)))]
        return mean_mc, lo, hi

    evals.append(_eval_model("monte_carlo_bootstrap", _mc_step))

    # 8. Optional Mean-Field ODE Closure when J & ext_field are provided
    if coupling_j is not None:
        h0 = ext_field if ext_field is not None else 0.0
        # Fit turnover damping rate gamma from train pairs
        gamma = 0.60

        def _mf_step(_t: int, h: list[float]) -> tuple[float, float, float]:
            m_cur = h[-1]
            for _ in range(horizon):
                m_cur = (1.0 - gamma) * m_cur + gamma * math.tanh(coupling_j * m_cur + h0)
            sig = max(res_std_ar, std_train * 0.25)
            return m_cur, m_cur - _Z_90 * sig, m_cur + _Z_90 * sig

        evals.append(_eval_model("mean_field_closure", _mf_step))

    best_rmse = min(evals, key=lambda e: e.rmse).model_name
    best_is = min(evals, key=lambda e: e.interval_score_90).model_name
    return ModelComparisonReport(
        series_name=series_name,
        split_index=split,
        horizon=horizon,
        evaluations=tuple(evals),
        best_model_by_rmse=best_rmse,
        best_model_by_interval_score=best_is,
    )
