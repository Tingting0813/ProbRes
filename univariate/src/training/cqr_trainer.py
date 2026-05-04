"""
CQR (Conformalized Quantile Regression) Trainer
Romano et al., NeurIPS 2019: "Conformalized Quantile Regression"

Nonconformity score:
    s_i = max( q_lo(x_i) - y_i,  y_i - q_hi(x_i) )

Conformal threshold:
    tau = Quantile( {s_i}, ceil((1-alpha)(n+1)) / n )

Adjusted interval:
    [ q_lo(x) - tau,  q_hi(x) + tau ]
"""
import logging
import numpy as np
from typing import Dict, Any, List, Tuple, Optional

from gluonts.model.forecast import QuantileForecast, SampleForecast
from gluonts.dataset.common import ListDataset

from .quantile_trainer import QuantileTrainer

logger = logging.getLogger(__name__)


class CQRTrainer(QuantileTrainer):
    """
    在 QuantileTrainer 基础上增加 conformal calibration。

    新增 public API：
        calibrate()               → 计算并存储 tau
        predict_with_conformal()  → 预测 + 区间调整
    """

    def __init__(
        self,
        config: Dict[str, Any],
        data_loader,
        mean_model,
        evaluator,
    ):
        super().__init__(config, data_loader, mean_model, evaluator)

        cqr_cfg = config.get("cqr", {})
        self.alpha: float = float(cqr_cfg.get("alpha", 0.1))
        self.cal_ratio: float = float(cqr_cfg.get("cal_ratio", 0.2))

        # 由 calibrate() 填充
        self.tau: Optional[float] = None
        self._lo_q: Optional[float] = None
        self._hi_q: Optional[float] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def calibrate(self) -> float:
        """
        在 calibration set 上计算 conformal threshold tau。
        cal set 从每条训练序列末尾按 cal_ratio 切取，保持时序顺序。
        """
        logger.info("[CQRTrainer] Starting calibration...")

        cal_data = self._build_cal_dataset()
        n_cal = sum(1 for _ in cal_data)
        logger.info(f"[CQRTrainer] Calibration set size: {n_cal} series")

        if self.mean_model.predictor is None:
            self.mean_model.load_predictor()

        forecasts, tss = self.mean_model.predict(
            cal_data, num_samples=self.num_samples
        )

        # 解析分位数水平（从第一个 forecast 推断）
        self._lo_q, self._hi_q = self._parse_quantile_levels(forecasts)
        logger.info(
            f"[CQRTrainer] Quantile levels: lo={self._lo_q}, hi={self._hi_q}"
        )

        scores = self._compute_scores(forecasts, tss)
        logger.info(
            f"[CQRTrainer] Score stats — "
            f"min={scores.min():.4f}  median={np.median(scores):.4f}  "
            f"max={scores.max():.4f}  n={len(scores)}"
        )

        self.tau = self._conformal_quantile(scores, self.alpha)
        logger.info(
            f"[CQRTrainer] tau={self.tau:.4f}  "
            f"(alpha={self.alpha}, target coverage={1-self.alpha:.0%})"
        )
        return self.tau

    def predict_with_conformal(self) -> Tuple[List, List]:
        """
        在测试集上预测，并用 tau 对称调整区间。
        必须在 calibrate() 之后调用。
        """
        if self.tau is None:
            raise RuntimeError(
                "tau is not set. Call calibrate() before predict_with_conformal()."
            )

        logger.info("[CQRTrainer] Generating test predictions...")
        forecasts, tss = self.predict()  # 父类方法

        logger.info(
            f"[CQRTrainer] Adjusting intervals: "
            f"[q_{self._lo_q} - {self.tau:.4f},  q_{self._hi_q} + {self.tau:.4f}]"
        )
        adjusted = [self._adjust_single_forecast(fc) for fc in forecasts]
        return adjusted, tss

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_cal_dataset(self) -> ListDataset:
        """
        沿时间轴滑窗切出 calibration windows。
        每条序列贡献多个 (context, target) 窗口，保证 n_cal 足够大。
        """
        freq_str = self._infer_freq()
        pred_len = self.mean_model.prediction_length
        ctx_len  = self.mean_model.context_length
        window   = ctx_len + pred_len
        cal_list = []

        for entry in self.data_loader.train_data:
            target = np.array(entry["target"])
            n = len(target)

            # 从序列末尾切出 cal_ratio 比例的时间段
            cal_start_idx = int(n * (1.0 - self.cal_ratio))
            cal_segment   = target[cal_start_idx:]

            # 在这段时间上滑窗，步长 = pred_len（不重叠）
            seg_len = len(cal_segment)
            n_windows = max(1, (seg_len - window) // pred_len + 1)

            for i in range(n_windows):
                start = i * pred_len
                end   = start + window
                if end > seg_len:
                    break
                chunk = cal_segment[start:end]

                # start timestamp
                import pandas as pd
                orig_start  = entry["start"]
                chunk_start = orig_start + (cal_start_idx + start) * orig_start.freq

                cal_list.append({
                    **{k: v for k, v in entry.items()
                    if k not in ("target", "start")},
                    "target": chunk.tolist(),
                    "start":  chunk_start,
                })

        logger.info(
            f"[CQRTrainer] Built cal dataset: "
            f"{len(cal_list)} windows from "
            f"{sum(1 for _ in self.data_loader.train_data)} series"
        )
        return ListDataset(cal_list, freq=freq_str)

    def _infer_freq(self) -> str:
        """从 config 或 data_loader 推断时间频率"""
        freq = self.config.get("dataset", {}).get("freq", None)
        if freq:
            return freq
        if hasattr(self.data_loader, "freq"):
            return self.data_loader.freq
        logger.warning("[CQRTrainer] Cannot infer freq, defaulting to 'H'")
        return "H"

    def _parse_quantile_levels(
        self, forecasts: List
    ) -> Tuple[float, float]:
        """
        从 forecast 对象解析低/高分位数水平。
        QuantileForecast: 取 forecast_keys 的最小/最大值。
        SampleForecast:   用 alpha/2 和 1-alpha/2。
        """
        fc = forecasts[0]
        if isinstance(fc, QuantileForecast):
            levels = sorted(float(k) for k in fc.forecast_keys)
            return levels[0], levels[-1]
        # SampleForecast fallback
        return round(self.alpha / 2.0, 6), round(1.0 - self.alpha / 2.0, 6)

    def _get_quantile_arrays(
        self, fc
    ) -> Tuple[np.ndarray, np.ndarray]:
        """提取单个 forecast 的低/高分位数数组，shape=(prediction_length,)"""
        if isinstance(fc, QuantileForecast):
            # GluonTS QuantileForecast.quantile() 接受字符串
            lo_key = self._fmt_quantile(self._lo_q)
            hi_key = self._fmt_quantile(self._hi_q)
            return fc.quantile(lo_key), fc.quantile(hi_key)
        # SampleForecast
        q_lo = np.quantile(fc.samples, self._lo_q, axis=0)
        q_hi = np.quantile(fc.samples, self._hi_q, axis=0)
        return q_lo, q_hi

    @staticmethod
    def _fmt_quantile(q: float) -> str:
        """将 float 分位数格式化为 GluonTS 期望的字符串 key"""
        # GluonTS 通常存储为 '0.1', '0.9' 等
        return f"{q:.4g}"

    def _compute_scores(
        self, forecasts: List, tss: List
    ) -> np.ndarray:
        """
        计算每条序列的 CQR nonconformity score。

        对每个时间步 t：
            step_score_t = max(q_lo_t - y_t,  y_t - q_hi_t)
        序列级 score = max over t（保守，保证整个 horizon 覆盖）
        """
        pred_len = self.mean_model.prediction_length
        scores = []

        for fc, ts in zip(forecasts, tss):
            y_true = np.array(ts.values[-pred_len:], dtype=float)
            q_lo, q_hi = self._get_quantile_arrays(fc)

            step_scores = np.maximum(q_lo - y_true, y_true - q_hi)
            scores.extend(step_scores.tolist())

        return np.array(scores, dtype=float)

    def _conformal_quantile(self, scores: np.ndarray, alpha: float) -> float:
        """
        标准 split conformal quantile（有限样本修正）：
            level = ceil((1-alpha)(n+1)) / n
        """
        n = len(scores)
        level = np.ceil((1.0 - alpha) * (n + 1)) / n
        level = float(np.clip(level, 0.0, 1.0))
        return float(np.quantile(scores, level))

    def _adjust_single_forecast(self, fc) -> object:
        """
        对单个 forecast 做区间调整：
            q_lo_new = q_lo - tau
            q_hi_new = q_hi + tau
        中位数等其他分位数保持不变。
        """
        q_lo, q_hi = self._get_quantile_arrays(fc)
        q_lo_adj = q_lo - self.tau
        q_hi_adj = q_hi + self.tau

        if isinstance(fc, QuantileForecast):
            new_arrays = []
            new_keys = []
            for key in fc.forecast_keys:
                q_val = float(key)
                if abs(q_val - self._lo_q) < 1e-6:
                    new_arrays.append(q_lo_adj)
                elif abs(q_val - self._hi_q) < 1e-6:
                    new_arrays.append(q_hi_adj)
                else:
                    new_arrays.append(fc.quantile(key))
                new_keys.append(key)

            return QuantileForecast(
                forecast_arrays=np.stack(new_arrays),
                start_date=fc.start_date,
                forecast_keys=new_keys,
                item_id=fc.item_id,
            )

        # SampleForecast：对 samples 的上下尾做平移
        samples = fc.samples.copy()  # (num_samples, pred_len)
        n_s = samples.shape[0]
        lo_idx = max(0, int(np.floor(self._lo_q * n_s)) - 1)
        hi_idx = min(n_s - 1, int(np.ceil(self._hi_q * n_s)))
        sorted_s = np.sort(samples, axis=0)
        sorted_s[:lo_idx] -= self.tau
        sorted_s[hi_idx:] += self.tau

        return SampleForecast(
            samples=sorted_s,
            start_date=fc.start_date,
            item_id=fc.item_id,
        )