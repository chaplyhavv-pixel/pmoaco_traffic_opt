"""Моделі прогнозування екзогенного стану мережі, EWMV-оцінка похибки та індекс надійності γ_e(t)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from src.config import PredictionConfig


@dataclass
class LinkForecast:
    """Результат прогнозування на горизонт H для всіх m ребер і 5 екзогенних каналів."""

    capacity: np.ndarray            # (H, m)
    background_traffic: np.ndarray  # (H, m)
    base_delay_ms: np.ndarray       # (H, m)
    phys_loss: np.ndarray           # (H, m)
    avail_prob: np.ndarray          # (H, m)
    sigma_capacity: np.ndarray      # (m,) оцінка невизначеності σ̂_e для capacity
    sigma_background: np.ndarray    # (m,) оцінка невизначеності σ̂_e для background_traffic
    sigma_delay: np.ndarray         # (m,) оцінка невизначеності σ̂_e для base_delay_ms
    sigma_loss: np.ndarray          # (m,) оцінка невизначеності σ̂_e для phys_loss
    reliability: np.ndarray         # (m,) індекс надійності прогнозу γ_e(t) ∈ [0, 1]
    nrmse: np.ndarray               # (m,) поточна нормована похибка NRMSE_e(t)

    @property
    def mean_horizon(self) -> np.ndarray:
        return np.stack(
            [
                self.capacity,
                self.background_traffic,
                self.base_delay_ms,
                self.phys_loss,
                self.avail_prob,
            ],
            axis=-1,
        )


def _gilbert_elliott_avail_forecast(avail_hist: np.ndarray, horizon: int) -> np.ndarray:
    """
    Двостанова марковська модель (Gilbert–Elliott) для прогнозу ймовірності доступності
    π_e^up(t+h) = P(a_e(t+h)=1 | H_e(t)) по всіх m ребрах векторизовано.
    """
    T_h, m = avail_hist.shape
    curr = avail_hist[-1]  # (m,)
    if T_h < 2:
        return np.repeat(np.clip(curr[None, :], 0.05, 0.995), horizon, axis=0)

    prev_s = avail_hist[:-1] > 0.5
    next_s = avail_hist[1:] > 0.5

    # Лапласівське згладжування переходів (пріор на високу доступність магістрального лінка)
    n11 = np.sum(prev_s & next_s, axis=0) + 9.0
    n1_tot = np.sum(prev_s, axis=0) + 10.0
    p11 = n11 / n1_tot

    n01 = np.sum((~prev_s) & next_s, axis=0) + 1.5
    n0_tot = np.sum(~prev_s, axis=0) + 4.0
    p01 = n01 / n0_tot

    out = np.zeros((horizon, m), dtype=np.float64)
    prob = np.where(curr > 0.5, 1.0, 0.0)
    for h in range(horizon):
        prob = prob * p11 + (1.0 - prob) * p01
        out[h] = np.clip(prob, 0.02, 0.998)
    return out


class BaseLinkPredictor(ABC):
    """
    Базовий клас предиктора екзогенних характеристик:
      - автоматично відстежує нев'язку r_e(t) між попереднім 1-кроковим прогнозом та фактичним станом;
      - підтримує експоненціально зважену дисперсію похибки (EWMV);
      - обчислює нормовану похибку NRMSE_e(t) та індекс надійності γ_e(t) = exp(-κ * NRMSE_e).
    """

    name: str = "BaseLinkPredictor"

    def __init__(self, pred_cfg: PredictionConfig) -> None:
        self.cfg = pred_cfg
        self._n_edges: Optional[int] = None
        self._ewmv_var: Optional[np.ndarray] = None      # (m, 5)
        self._ewmv_scale: Optional[np.ndarray] = None    # (m, 5)
        self._last_pred_h1: Optional[np.ndarray] = None  # (m, 5)
        self._n_updates: int = 0

    def reset(self, n_edges: Optional[int] = None) -> None:
        self._n_edges = n_edges
        self._ewmv_var = None
        self._ewmv_scale = None
        self._last_pred_h1 = None
        self._n_updates = 0

    def fit(self, train_series: np.ndarray) -> None:
        """Опційне попереднє навчання на історичному відрізку [0, T_train] (без витоку даних)."""
        return None

    def _init_error_buffers(self, history: np.ndarray) -> None:
        """Ініціалізує буфери EWMV на основі локальної варіативності історії."""
        scale = np.mean(np.abs(history), axis=0) + 1e-4  # (m, 5)
        if history.shape[0] >= 3:
            diffs = np.diff(history, axis=0)
            init_var = np.var(diffs, axis=0) + (0.04 * scale) ** 2
        else:
            init_var = (0.06 * scale) ** 2
        init_var[:, 4] = np.clip(init_var[:, 4], 0.002, 0.25)
        self._ewmv_var = init_var.astype(np.float64)
        self._ewmv_scale = scale.astype(np.float64)

    def update_error(self, y_true: np.ndarray, y_pred_h1: np.ndarray) -> None:
        """
        Оновлює експоненціально зважену дисперсію похибки (EWMV):
            σ_e^2(t) = (1 - μ) * σ_e^2(t-1) + μ * (y_true - y_pred_h1)^2
        """
        y_t = np.asarray(y_true, dtype=np.float64)
        y_p = np.asarray(y_pred_h1, dtype=np.float64)
        resid_sq = (y_t - y_p) ** 2
        mu = self.cfg.ewmv_alpha

        if self._ewmv_var is None or self._ewmv_var.shape != y_t.shape:
            self._ewmv_scale = np.maximum(np.abs(y_t), 1e-3)
            self._ewmv_var = np.maximum(resid_sq, (0.03 * self._ewmv_scale) ** 2)
        else:
            self._ewmv_var = (1.0 - mu) * self._ewmv_var + mu * resid_sq
            self._ewmv_scale = (1.0 - mu) * self._ewmv_scale + mu * np.maximum(np.abs(y_t), 1e-3)
        self._n_updates += 1

    def _compute_uncertainty_and_reliability(
        self, history: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Повертає (sigma_1step (m, 5), reliability (m,), nrmse (m,))."""
        if self._ewmv_var is None or self._ewmv_var.shape[0] != history.shape[1]:
            self._init_error_buffers(history)

        assert self._ewmv_var is not None and self._ewmv_scale is not None
        sigma_base = np.sqrt(np.maximum(self._ewmv_var, 1e-10))  # (m, 5)
        # Калібрувальний множник для коректного інтервального покриття (PICP)
        sigma_cal = 1.15 * sigma_base

        nrmse_c = sigma_base[:, 0] / np.maximum(self._ewmv_scale[:, 0], 1.0)
        nrmse_b = sigma_base[:, 1] / np.maximum(self._ewmv_scale[:, 1], 1.0)
        rmse_a = sigma_base[:, 4]
        nrmse = 0.45 * nrmse_c + 0.45 * nrmse_b + 0.50 * rmse_a

        reliability = np.exp(-self.cfg.reliability_kappa * nrmse)
        reliability = np.clip(reliability, 0.05, 1.0)
        return sigma_cal, reliability, nrmse

    @staticmethod
    def _sanitize_forecast(mean_horizon: np.ndarray) -> np.ndarray:
        """Гарантує фізичну коректність прогнозів (невід'ємність та діапазони ймовірностей)."""
        out = mean_horizon.copy()
        out[:, :, 0] = np.maximum(out[:, :, 0], 5.0)       # capacity >= 5 Mbps
        out[:, :, 1] = np.maximum(out[:, :, 1], 0.0)       # bg_traffic >= 0
        out[:, :, 2] = np.maximum(out[:, :, 2], 0.2)       # base_delay >= 0.2 ms
        out[:, :, 3] = np.clip(out[:, :, 3], 1e-5, 0.5)    # phys_loss ∈ [1e-5, 0.5]
        out[:, :, 4] = np.clip(out[:, :, 4], 0.0, 1.0)     # prob_up ∈ [0, 1]
        return out

    def _finalize_forecast(self, hist: np.ndarray, mean_h: np.ndarray) -> LinkForecast:
        """Оновлює онлайн-EWMV за новим спостереженням hist[-1] та формує LinkForecast."""
        mean_h = self._sanitize_forecast(mean_h)
        y_curr = hist[-1]
        if self._last_pred_h1 is not None and self._last_pred_h1.shape == y_curr.shape:
            self.update_error(y_curr, self._last_pred_h1)
        sigma_cal, rel, nrmse = self._compute_uncertainty_and_reliability(hist)
        self._last_pred_h1 = mean_h[0].copy()

        return LinkForecast(
            capacity=mean_h[:, :, 0],
            background_traffic=mean_h[:, :, 1],
            base_delay_ms=mean_h[:, :, 2],
            phys_loss=mean_h[:, :, 3],
            avail_prob=mean_h[:, :, 4],
            sigma_capacity=sigma_cal[:, 0],
            sigma_background=sigma_cal[:, 1],
            sigma_delay=sigma_cal[:, 2],
            sigma_loss=sigma_cal[:, 3],
            reliability=rel,
            nrmse=nrmse,
        )

    @abstractmethod
    def predict(self, history: np.ndarray) -> LinkForecast:
        """Генерує прогноз на H кроків уперед за вікном екзогенної історії (T_hist, m, 5)."""
        raise NotImplementedError


class PersistencePredictor(BaseLinkPredictor):
    """Наївний предиктор (Persistence): z_hat(t+h) = z(t), час інференсу O(1)."""

    name: str = "Persistence"

    def predict(self, history: np.ndarray) -> LinkForecast:
        hist = np.asarray(history, dtype=np.float64)
        H = self.cfg.horizon
        mean_h = np.repeat(hist[-1][None, :, :], H, axis=0)
        mean_h[:, :, 4] = _gilbert_elliott_avail_forecast(hist[:, :, 4], H)
        return self._finalize_forecast(hist, mean_h)


class HoltWintersPredictor(BaseLinkPredictor):
    """
    Векторизоване адаптивне експоненційне згладжування з демпфованим трендом (Holt-Winters)
    для неперервних метрик + двостанова модель Gilbert–Elliott для доступності.
    """

    name: str = "Holt-Winters"

    def __init__(
        self,
        pred_cfg: PredictionConfig,
        alpha_level: float = 0.42,
        beta_trend: float = 0.22,
        phi_damp: float = 0.85,
        gamma_season: float = 0.20,
    ) -> None:
        super().__init__(pred_cfg)
        self.alpha_level = alpha_level
        self.beta_trend = beta_trend
        self.phi_damp = phi_damp
        self.gamma_season = gamma_season

    def _raw_forecast(self, hist: np.ndarray) -> np.ndarray:
        T_h, m, _ = hist.shape
        H = self.cfg.horizon
        P = max(4, int(getattr(self.cfg, "seasonal_period", 20)))

        if T_h < 3:
            mean_h = np.repeat(hist[-1][None, :, :], H, axis=0)
        else:
            y = hist[:, :, :4]  # (T_h, m, 4)
            a, b, phi = self.alpha_level, self.beta_trend, self.phi_damp
            mean_h = np.zeros((H, m, 5), dtype=np.float64)

            if T_h >= P + 4:
                # Адитивна сезонна модель Холта–Вінтерса з демпфованим трендом
                g = self.gamma_season
                init_level = np.mean(y[:P], axis=0)
                seasonal = y[:P] - init_level[None, :, :]
                level = init_level.copy()
                trend = (np.mean(y[P : min(T_h, 2 * P)], axis=0) - init_level) / max(P, 1)

                for t in range(P, T_h):
                    s_idx = t % P
                    prev_level = level
                    prev_s = seasonal[s_idx]
                    level = a * (y[t] - prev_s) + (1.0 - a) * (prev_level + phi * trend)
                    trend = b * (level - prev_level) + (1.0 - b) * phi * trend
                    seasonal[s_idx] = g * (y[t] - level) + (1.0 - g) * prev_s

                phi_acc = 0.0
                for h in range(1, H + 1):
                    phi_acc += phi ** h
                    s_idx = (T_h - 1 + h) % P
                    mean_h[h - 1, :, :4] = level + phi_acc * trend + seasonal[s_idx]
            else:
                level = y[0].copy()
                trend = y[1] - y[0]
                for t in range(1, T_h):
                    prev_level = level
                    level = a * y[t] + (1.0 - a) * (prev_level + phi * trend)
                    trend = b * (level - prev_level) + (1.0 - b) * phi * trend

                phi_acc = 0.0
                for h in range(1, H + 1):
                    phi_acc += phi ** h
                    mean_h[h - 1, :, :4] = level + phi_acc * trend

        mean_h[:, :, 4] = _gilbert_elliott_avail_forecast(hist[:, :, 4], H)
        return mean_h

    def predict(self, history: np.ndarray) -> LinkForecast:
        hist = np.asarray(history, dtype=np.float64)
        mean_h = self._raw_forecast(hist)
        return self._finalize_forecast(hist, mean_h)


class GradientBoostingLagPredictor(BaseLinkPredictor):
    """
    Глобальна ML-модель градієнтного бустингу на лагових та ковзних ознаках
    (HistGradientBoostingRegressor без потреби в GPU) для capacity та background_traffic
    у поєднанні з Holt-Winters для слабкозмінних метрик і Gilbert–Elliott для доступності.
    """

    name: str = "HistGradientBoosting"

    def __init__(
        self,
        pred_cfg: PredictionConfig,
        n_lags: int = 6,
        refit_interval: int = 45,
        max_iter: int = 35,
    ) -> None:
        super().__init__(pred_cfg)
        self.n_lags = n_lags
        self.refit_interval = refit_interval
        self.max_iter = max_iter
        self._models: dict[tuple[int, int], HistGradientBoostingRegressor] = {}
        self._is_fitted: bool = False
        self._predict_calls: int = 0
        self._fallback = HoltWintersPredictor(pred_cfg)

    def reset(self, n_edges: Optional[int] = None) -> None:
        super().reset(n_edges)
        self._models.clear()
        self._is_fitted = False
        self._predict_calls = 0
        self._fallback.reset(n_edges)

    def _build_features_single_step(self, window: np.ndarray, channel: int) -> np.ndarray:
        """
        Формує матрицю ознак форми (m, n_features) для всіх m ребер на останній момент вікна:
        лаги z(t), z(t-1), ..., z(t-L+1), перша/третя різниці, ковзне середнє та ковзне СКВ.
        """
        T_w, _, _ = window.shape
        L = self.n_lags
        vals = window[:, :, channel]  # (T_w, m)

        scale = np.maximum(np.mean(vals, axis=0, keepdims=True), 1e-3)
        norm_v = vals / scale

        lags = [norm_v[max(0, T_w - 1 - lag)] for lag in range(L)]
        diff1 = norm_v[-1] - norm_v[max(0, T_w - 2)]
        diff2 = norm_v[-1] - norm_v[max(0, T_w - 4)]
        roll_mean = np.mean(norm_v[-min(T_w, L):], axis=0)
        roll_std = np.std(norm_v[-min(T_w, L):], axis=0)

        return np.stack(lags + [diff1, diff2, roll_mean, roll_std], axis=1)

    def fit(self, train_series: np.ndarray) -> None:
        """Навчає глобальні моделі HistGradientBoostingRegressor для каналів 0 і 1 та горизонтів 1..H."""
        data = np.asarray(train_series, dtype=np.float64)
        T, _, _ = data.shape
        H = self.cfg.horizon
        L = self.n_lags
        if T < L + H + 3:
            self._is_fitted = False
            return

        t_indices = list(range(L, T - H))
        if len(t_indices) > 40:
            step = max(1, len(t_indices) // 40)
            t_indices = t_indices[::step]

        for ch in (0, 1):
            X_blocks = []
            Y_blocks = {h: [] for h in range(1, H + 1)}
            for t in t_indices:
                win = data[max(0, t - self.cfg.window_size) : t + 1]
                scale = np.maximum(np.mean(win[:, :, ch], axis=0), 1e-3)
                X_blocks.append(self._build_features_single_step(win, ch))
                for h in range(1, H + 1):
                    Y_blocks[h].append(data[t + h, :, ch] / scale)

            X_all = np.vstack(X_blocks)
            for h in range(1, H + 1):
                y_all = np.concatenate(Y_blocks[h])
                model = HistGradientBoostingRegressor(
                    max_iter=self.max_iter,
                    max_depth=4,
                    learning_rate=0.08,
                    min_samples_leaf=10,
                    l2_regularization=1.0,
                    random_state=42 + ch * 10 + h,
                )
                model.fit(X_all, y_all)
                self._models[(ch, h)] = model

        self._is_fitted = True

    def predict(self, history: np.ndarray) -> LinkForecast:
        hist = np.asarray(history, dtype=np.float64)
        T_h, _, _ = hist.shape
        H = self.cfg.horizon
        self._predict_calls += 1

        if (not self._is_fitted and T_h >= max(self.n_lags + H + 4, 14)) or (
            self._is_fitted
            and self.refit_interval > 0
            and self._predict_calls % self.refit_interval == 0
            and T_h >= self.n_lags + H + 4
        ):
            self.fit(hist)

        mean_h = self._fallback._raw_forecast(hist)

        if self._is_fitted:
            win = hist[-min(T_h, self.cfg.window_size) :]
            for ch in (0, 1):
                scale = np.maximum(np.mean(win[:, :, ch], axis=0), 1e-3)
                X_now = self._build_features_single_step(win, ch)
                for h in range(1, H + 1):
                    reg = self._models.get((ch, h))
                    if reg is not None:
                        pred_norm = reg.predict(X_now)
                        mean_h[h - 1, :, ch] = pred_norm * scale

        return self._finalize_forecast(hist, mean_h)


class CorruptedPredictorWrapper(BaseLinkPredictor):
    """
    Обгортка для сценарію S5 (робастність до хибних прогнозів):
    вносить гауссівський шум, систематичне зміщення (bias) та хибні тривоги недоступності
    у вихід базового предиктора, дозволяючи перевірити самозахист через індекс надійності γ_e(t).
    """

    def __init__(
        self,
        base_predictor: BaseLinkPredictor,
        noise_std_frac: float = 0.35,
        bias_frac: float = 0.15,
        false_alarm_prob: float = 0.10,
        seed: int = 12345,
    ) -> None:
        super().__init__(base_predictor.cfg)
        self.base_predictor = base_predictor
        self.noise_std_frac = float(noise_std_frac)
        self.bias_frac = float(bias_frac)
        self.false_alarm_prob = float(false_alarm_prob)
        self.seed = int(seed)
        self.name = f"{base_predictor.name}_Corrupted"
        self._rng = np.random.default_rng(self.seed)

    def reset(self, n_edges: Optional[int] = None) -> None:
        super().reset(n_edges)
        self.base_predictor.reset(n_edges)
        self._rng = np.random.default_rng(self.seed)

    def fit(self, train_series: np.ndarray) -> None:
        self.base_predictor.fit(train_series)

    def predict(self, history: np.ndarray) -> LinkForecast:
        hist = np.asarray(history, dtype=np.float64)
        base_fc = self.base_predictor.predict(hist)
        mean_h = base_fc.mean_horizon.copy()
        H, m, _ = mean_h.shape

        # Систематичне зміщення + відносний шум на capacity (0) та background_traffic (1)
        noise_c = self._rng.normal(loc=self.bias_frac, scale=self.noise_std_frac, size=(H, m))
        noise_b = self._rng.normal(loc=-self.bias_frac, scale=self.noise_std_frac * 1.25, size=(H, m))
        noise_d = self._rng.normal(loc=0.10 * self.bias_frac, scale=self.noise_std_frac * 0.5, size=(H, m))

        mean_h[:, :, 0] = mean_h[:, :, 0] * (1.0 + noise_c)
        mean_h[:, :, 1] = mean_h[:, :, 1] * (1.0 + noise_b)
        mean_h[:, :, 2] = mean_h[:, :, 2] * (1.0 + noise_d)

        # Хибні тривоги падіння ребер
        if self.false_alarm_prob > 0.0:
            fa_mask = self._rng.random(size=(H, m)) < self.false_alarm_prob
            mean_h[:, :, 4] = np.where(fa_mask, 0.05, mean_h[:, :, 4])

        return self._finalize_forecast(hist, mean_h)


# Псевдоніми для зворотної сумісності
PredictionOutput = LinkForecast
BasePredictor = BaseLinkPredictor
GradientBoostingPredictor = GradientBoostingLagPredictor
