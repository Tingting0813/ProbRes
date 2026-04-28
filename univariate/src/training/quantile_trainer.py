"""
Quantile 训练管理器（独立于 ProbRes Trainer）
"""
import logging
from typing import Dict, Any, List, Tuple

from gluonts.evaluation import make_evaluation_predictions, Evaluator

logger = logging.getLogger(__name__)


class QuantileTrainer:
    """
    Quantile 模式专用训练器
    逻辑极简：训练 MeanModel（QuantileOutput）→ 预测 → 评估
    完全不依赖 LogModel / rolling_forecast 等 ProbRes 逻辑
    """

    def __init__(self, config: Dict[str, Any], data_loader, mean_model, evaluator):
        self.config = config
        self.data_loader = data_loader
        self.mean_model = mean_model
        self.num_samples = config['sampling']['num_samples']
        self.evaluator = evaluator

    # ------------------------------------------------------------------
    # 训练
    # ------------------------------------------------------------------
    def train_mean_model(self, force_retrain: bool = False) -> None:
        """训练 Mean Model（内部使用 QuantileOutput）"""
        logger.info("[QuantileTrainer] Training Mean Model with QuantileOutput...")

        if self.data_loader.train_data is None:
            self.data_loader.load_dataset()

        self.mean_model.train(self.data_loader.train_data, force_retrain)
        logger.info("[QuantileTrainer] Mean Model training completed.")

    # ------------------------------------------------------------------
    # 预测
    # ------------------------------------------------------------------
    def predict(self) -> Tuple[List, List]:
        """使用测试集生成预测"""
        logger.info("[QuantileTrainer] Generating predictions on test set...")

        if self.mean_model.predictor is None:
            logger.info("[QuantileTrainer] Predictor not found, loading from disk...")
            self.mean_model.load_predictor()

        forecasts, tss = self.mean_model.predict(
            self.data_loader.test_data,
            num_samples=self.num_samples
        )
        return forecasts, tss

    # ------------------------------------------------------------------
    # 评估
    # ------------------------------------------------------------------
    def evaluate(
        self,
        forecasts: List,
        tss: List
    ) -> Tuple[Dict[str, float], Any]:
        """
        使用 GluonTS Evaluator 计算 CRPS / MAE_Coverage

        Returns:
            agg_metrics: 聚合指标字典
            ts_metrics:  每条时间序列的指标
        """
        # logger.info(f"[QuantileTrainer] Evaluating with quantiles={self.quantiles}...")

        mean_agg_metrics, mean_ts_metrics = self.evaluator.evaluate_predictions(
                forecasts, tss
            )
        # mean_agg_metrics, mean_ts_metrics = evaluator(tss, forecasts)
        print(f'wwwwwwwwww mean_agg_metrics : mean_agg_metrics {mean_agg_metrics}')
        # print(f'wwwwwwwwww forecasts[0].quantile_levels {forecasts[0].quantile_levels}')

        return mean_agg_metrics, mean_ts_metrics