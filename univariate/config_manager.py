"""配置管理和流程控制模块"""
import logging
import pandas as pd
import os
from pathlib import Path
from typing import Dict, Tuple, Any
from omegaconf import OmegaConf, DictConfig

from src.utils.path_manager import PathManager

logger = logging.getLogger(__name__)


class ConfigManager:
    """统一管理配置逻辑"""
    
    def __init__(self, config: DictConfig, args):
        self.args = args
        self.config = handle_config_overrides(config, self.args, logger)
        
        
    def load_and_prepare_config(self, path_manager) -> Tuple[DictConfig, str, Any]:
        """
        加载和准备所有配置
        
        Returns:
            config: 配置对象
            exp_dir: 实验目录
            path_manager: 路径管理器
        """
        logger.info(f"Loading config: {self.args}")
        
        # # 处理参数覆盖
        # self.config = 
        
        # 处理实验路径
        self.config, exp_dir, path_manager = handle_experiment_paths(
            self.config, logger, path_manager=path_manager
        )
        
        # 打印最终配置
        log_final_config(self.config, logger)
        
        return self.config, exp_dir, path_manager


def handle_config_overrides(config, args, logger=None):
    """根据命令行参数覆盖配置项"""
    # 如果指定了 --pro-type，则更改训练方式
    if args.pro_type is not None:
        config.pro_type = args.pro_type
        if logger:
            logger.info(f"Override models prob training type to {args.pro_type}")

    # 如果指定了 --max-epochs，同时覆盖两个模型
    if args.max_epochs is not None:
        config.mean_model.max_epochs = args.max_epochs
        config.log_model.max_epochs = args.max_epochs
        if logger:
            logger.info(f"Override both models max_epochs to {args.max_epochs}")

    # 如果指定了单独的 mean_model max_epochs
    if args.mean_epochs is not None:
        config.mean_model.max_epochs = args.mean_epochs
        if logger:
            logger.info(f"Override mean_model max_epochs to {args.mean_epochs}")

    # 如果指定了单独的 log_model max_epochs
    if args.log_epochs is not None:
        config.log_model.max_epochs = args.log_epochs
        if logger:
            logger.info(f"Override log_model max_epochs to {args.log_epochs}")
    
    if args.seed is not None:
        # override_dataset_submodule_field(config, "seed", args.seed, logger)
        config.dataset.seed = args.seed
        if logger:
            logger.info(f"Override dataset.seed to {args.seed}")

    if args.quantile is not None and args.pro_type == 'quantile':
        config.quantile = args.quantile
        if logger:
            logger.info(f"Override quantile to {args.quantile}")
            


    return config



def log_final_config(config, logger):
    """打印最终配置"""
    logger.info("Final Configuration:")
    logger.info(OmegaConf.to_yaml(config))

def handle_experiment_paths(config, logger, path_manager):
    """创建实验目录并更新配置中的路径信息"""
    # 创建路径管理器
    project_root = Path(__file__).resolve().parent
    # path_manager = PathManager(base_dir=project_root, prob_type=config.pro_type)
    # path_manager = PathManager()

    # 为这次实验创建目录
    exp_dir = path_manager.create_experiment_dir(config)
    print(f"wwwww. {exp_dir}")

    # 更新配置中的路径
    config.paths = OmegaConf.create({
        'results_dir': str(exp_dir),
        'models_dir': str(exp_dir / "models"),
        'predictions_dir': str(exp_dir / "predictions"),
        'plots_dir': str(exp_dir / "plots")
    })

    # 如果是synthetic data，给出保存dataset的数据集
    if "synthetic" in config.dataset.name:
        config.paths.dataset_path = str(project_root / "dataset" / "synthetic")
    elif "sp500" in config.dataset.name:
        config.paths.dataset_path = str(project_root / "dataset")


    if logger:
        logger.info(f"Experiment directory: {exp_dir}")

    return config, exp_dir, path_manager




class ProcessTypeFactory:
    """流程类型工厂类"""
    
    @staticmethod
    def get_processor(pro_type: str, config: DictConfig, components: Dict[str, Any]):
        """
        根据pro_type返回相应的处理器
        
        Args:
            pro_type: 处理类型 ('probres' 或 'quantile')
            config: 配置对象
            components: 包含 data_loader, mean_model, log_model, trainer, evaluator
            
        Returns:
            BaseProcessor 的子类实例
        """
        if pro_type == "probres":
            return ProbResProcessor(config, components)
        elif pro_type == "quantile":
            return QuantileProcessor(config, components)
        elif pro_type == "bootstrap":          # ++ 新增
            return BootstrapProcessor(config, components)
        else:
            raise ValueError(f"Unknown pro_type: {pro_type}")


class BaseProcessor:
    """处理流程基类"""
    
    def __init__(self, config: DictConfig, components: Dict[str, Any]):
        self.config = config
        self.data_loader = components['data_loader']
        self.mean_model = components['mean_model']
        self.log_model = components['log_model']
        self.trainer = components['trainer']
        self.evaluator = components['evaluator']
        self.path_manager = components.get('path_manager')
        self.exp_dir = components.get('exp_dir')
        
    def train(self, args) -> Dict[str, Any]:
        """训练流程 - 子类实现"""
        raise NotImplementedError
        
    def predict(self, args) -> Dict[str, Any]:
        """预测流程 - 子类实现"""
        raise NotImplementedError


class ProbResProcessor(BaseProcessor):
    """概率残差处理器 - 原有逻辑"""

    def __init__(self, config: DictConfig, components: Dict[str, Any]):
        super().__init__(config, components)
        self.pro_type = "probres"
    
    def train(self, args) -> Dict[str, Any]:
        """ProbRes 训练流程"""
        logger.info("=" * 50)
        logger.info("[ProbRes] Starting training...")
        
        # 训练Mean Model
        logger.info("Training Mean Model...")
        self.trainer.train_mean_model(force_retrain=args.force_retrain)
        
        # 评估Mean Model
        train_result = {}
        if args.evaluate:
            logger.info("Evaluating Mean Model...")
            forecasts, tss = self.mean_model.predict(
                self.data_loader.test_data, 
                num_samples=self.config['sampling']['num_samples']
            )
            mean_agg_metrics, mean_ts_metrics = self.evaluator.evaluate_predictions(
                forecasts, tss
            )
            logger.info(f"Mean Model metrics: {mean_agg_metrics}")
            train_result['mean_metrics'] = (mean_agg_metrics, mean_ts_metrics)
            
            # 可视化
            if args.visualize:
                self._visualize_mean_model(forecasts, tss)
        
        # 生成Mean Model预测（用于Log Model训练）
        logger.info("Generating mean model predictions for log model training...")
        mean_predictions = self.trainer.generate_mean_predictions()
        
        # 准备Log Model数据
        logger.info("Preparing log model data...")
        loss_dataset = self.trainer.prepare_log_model_data(mean_predictions)
        
        # 训练Log Model
        logger.info("=" * 50)
        logger.info("Training Log Model...")
        self.trainer.train_log_model(loss_dataset, force_retrain=args.force_retrain)
        
        # 生成Log Model预测
        logger.info("Generating log model predictions...")
        log_predictions_df = self.log_model.predict_log_values(loss_dataset)
        
        # 计算yita值
        logger.info("Calculating yita values...")
        mean_data_df = self._load_mean_data()
        yita_df = self.log_model.calculate_yita(mean_data_df, log_predictions_df)
        
        # 可视化ACF
        if args.visualize:
            self._visualize_acf(mean_data_df)
        
        train_result['yita_df'] = yita_df
        train_result['mean_data_df'] = mean_data_df
        
        return train_result
    
    def predict(self, args, train_result: Dict[str, Any]) -> Dict[str, Any]:
        """ProbRes 预测流程"""
        logger.info("=" * 50)
        logger.info("[ProbRes] Starting prediction...")
        
        # 确保模型已加载
        logger.info("Loading models for prediction...")
        if self.mean_model.predictor is None:
            self.mean_model.load_predictor()
        if self.log_model.predictor is None:
            self.log_model.load_predictor()
        
        # 重采样
        logger.info("Resampling yita values...")
        yita_save_path = self._get_yita_save_path()
        all_samples = self.trainer.resample_yita(yita_save_path)
        
        # 执行滚动预测
        logger.info("Performing rolling forecast...")
        final_res = self.trainer.rolling_forecast(
            all_samples, 
            force_reforcast=args.reforcast
        )
        
        # 评估最终结果
        # predict_result = {'final_res': final_res}
        if args.evaluate:
            logger.info("=" * 50)
            logger.info("Evaluating final predictions...")
            mean_forecasts, tss = self.mean_model.predict(
                self.data_loader.test_data, 
                num_samples=self.config['sampling']['num_samples']
            )
            our_agg_metrics, our_ts_metrics = self.evaluator.evaluate_sample_forecast(
                final_res,
                tss,
                self.mean_model.prediction_length
            )
            logger.info(f"Final model metrics: {our_agg_metrics}")
            # predict_result['our_metrics'] = (our_agg_metrics, our_ts_metrics)
            
            # 保存结果
            # if args.mode == 'predict':
            logger.info("Mean Model metrics: ReCalculate...")
            mean_agg_metrics, mean_ts_metrics = self.evaluator.evaluate_predictions(
                mean_forecasts, tss
            )
                # predict_result['mean_metrics'] = (mean_agg_metrics, mean_ts_metrics)
            
            if self.path_manager:
                self.path_manager.save_experiment_results(
                    exp_dir=Path(self.exp_dir),
                    mean_metrics=mean_agg_metrics,
                    mean_ts_metrics=mean_ts_metrics,
                    final_metrics=our_agg_metrics,
                    final_ts_metrics=our_ts_metrics,
                    config=self.config
                )
        
        # 可视化最终结果
        if args.visualize:
            logger.info("Visualizing final predictions...")
            self._visualize_final_forecast(final_res)
        
        # return predict_result
    
    def _visualize_mean_model(self, forecasts, tss):
        """可视化Mean Model预测"""
        import os
        self.evaluator.plot_prediction(
            forecasts, tss,
            series_idx=0,
            save_path=os.path.join(
                self.config['paths']['plots_dir'],
                'mean_model_prediction.png'
            )
        )
    
    def _load_mean_data(self):
        """加载Mean Model数据"""
        import os
        import pandas as pd
        return pd.read_csv(
            os.path.join(
                self.config['paths']['results_dir'],
                f"{self.config['dataset']['name']}_log_mse_losses.csv"
            )
        )
    
    def _visualize_acf(self, mean_data_df):
        """可视化ACF"""
        import os
        if (self.config['dataset']['name'] not in ['etth1', 'etth2'] and 
            "synthetic" not in self.config['dataset']['name']):
            logger.info("Plotting ACF...")
            self.evaluator.plot_acf(
                mean_data_df,
                save_path=os.path.join(
                    self.config['paths']['plots_dir'],
                    'acf_plot.png'
                )
            )
    
    def _get_yita_save_path(self):
        """获取yita保存路径"""
        import os
        return os.path.join(
            self.config['paths']['results_dir'],
            f"all_yita_array_{self.log_model.context_length}_{self.log_model.prediction_length}_{self.log_model.max_epochs}.csv"
        )
    
    def _visualize_final_forecast(self, final_res):
        """可视化最终预测"""
        import os
        self.evaluator.plot_final_forecast(
            final_res,
            self.data_loader.test_data,
            series_idx=getattr(self, 'series_idx', 0),
            prediction_length=self.mean_model.prediction_length,
            save_path=os.path.join(
                self.config['paths']['plots_dir'],
                'final_forecast.png'
            )
        )

# ============================================================
#  Bootstrap 
# ============================================================

class BootstrapProcessor(BaseProcessor):
    """Native Bootstrap 处理器"""

    def __init__(self, config: DictConfig, components: Dict[str, Any]):
        super().__init__(config, components)
        self.pro_type = "bootstrap"

        # 关键路径：preds_and_true 由 mean model 训练后生成，bootstrap_err 是本流程产物
        self.preds_and_true_path = os.path.join(
            self.config['paths']['results_dir'],
            f"{self.config['dataset']['name']}_log_mse_losses.csv"
        )
        self.bootstrap_errs_save_path = os.path.join(
            self.config['paths']['results_dir'],
            "bootstrap_err.csv"
        )

    # ------------------------------------------------------------------
    # train
    # ------------------------------------------------------------------
    def train(self, args) -> Dict[str, Any]:
        """
        Bootstrap 训练流程：
          1. 训练 Mean Model（与 probres 相同）
          2. 生成 mean predictions（写出 preds_and_true_path）
          3. 计算 bootstrap 残差并保存
        """
        logger.info("=" * 50)
        logger.info("[Bootstrap] Starting training...")

        # 1. 训练 Mean Model
        logger.info("Training Mean Model...")
        self.trainer.train_mean_model(force_retrain=args.force_retrain)

        # 确保 predictor 已加载
        if self.mean_model.predictor is None:
            self.mean_model.load_predictor()

        # 2. 生成 mean predictions（同时落盘 preds_and_true_path）
        logger.info("Generating mean model predictions...")
        self.trainer.generate_mean_predictions()

        # （可选）评估 Mean Model
        train_result = {}
        if args.evaluate:
            logger.info("Evaluating Mean Model...")
            forecasts, tss = self.mean_model.predict(
                self.data_loader.test_data,
                num_samples=self.config['sampling']['num_samples']
            )
            mean_agg_metrics, mean_ts_metrics = self.evaluator.evaluate_predictions(
                forecasts, tss
            )
            logger.info(f"Mean Model metrics: {mean_agg_metrics}")
            train_result['mean_metrics'] = (mean_agg_metrics, mean_ts_metrics)
            self.mean_agg_metrics = mean_agg_metrics
            self.mean_ts_metrics = mean_ts_metrics

        # 3. 计算并保存 bootstrap 残差
        logger.info("Calculating bootstrap errors...")
        self._calculate_bootstrap_errs()

        return train_result

    # ------------------------------------------------------------------
    # predict
    # ------------------------------------------------------------------
    def predict(self, args, train_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Bootstrap 预测流程：
          1. 加载 bootstrap 残差并 resample
          2. rolling_forecast_native_bootstrap
          3. 评估 & 保存结果
        """
        logger.info("=" * 50)
        logger.info("[Bootstrap] Starting prediction...")

        # 确保模型已加载
        if self.mean_model.predictor is None:
            self.mean_model.load_predictor()

        # 1. resample bootstrap 残差
        logger.info("Resampling bootstrap errors...")
        bootstrap_err_sampling = self.trainer.resample_yita(self.bootstrap_errs_save_path)
        logger.info(f"Bootstrap error sampling shape: {bootstrap_err_sampling.shape}")

        # 2. rolling forecast（native bootstrap 专用接口）
        logger.info("Performing bootstrap rolling forecast...")
        final_res = self.trainer.rolling_forecast_native_bootstrap(
            bootstrap_err_sampling,
            force_reforcast=args.reforcast
        )

        # 3. 评估
        if args.evaluate:
            logger.info("=" * 50)
            logger.info("Evaluating bootstrap predictions...")
            mean_forecasts, tss = self.mean_model.predict(
                self.data_loader.test_data,
                num_samples=self.config['sampling']['num_samples']
            )
            our_agg_metrics, our_ts_metrics = self.evaluator.evaluate_sample_forecast(
                final_res,
                tss,
                self.mean_model.prediction_length
            )

            # 同时计算 Mean Model baseline 指标
            mean_agg_metrics = self.mean_agg_metrics
            mean_ts_metrics = self.mean_ts_metrics
            if mean_agg_metrics is None or mean_ts_metrics is None:
                logger.info("Mean Model metrics: ReCalculate...")
                mean_agg_metrics, mean_ts_metrics = self.evaluator.evaluate_predictions(
                    mean_forecasts, tss
                )

            # 保存实验结果
            if self.path_manager:
                self.path_manager.save_experiment_results(
                    exp_dir=Path(self.exp_dir),
                    mean_metrics=mean_agg_metrics,
                    mean_ts_metrics=mean_ts_metrics,
                    final_metrics=our_agg_metrics,
                    final_ts_metrics=our_ts_metrics,
                    config=self.config
                )

        return {'final_res': final_res}

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _calculate_bootstrap_errs(self) -> None:
        """
        从 preds_and_true_path 读取预测值与真值，
        计算每条序列的残差并追加写入 bootstrap_errs_save_path。
        若文件已存在则跳过（幂等）。
        """
        if os.path.exists(self.bootstrap_errs_save_path):
            logger.info(
                f"Bootstrap errors file already exists, skipping: "
                f"{self.bootstrap_errs_save_path}"
            )
            return

        logger.info(f"Reading predictions from: {self.preds_and_true_path}")
        df = pd.read_csv(self.preds_and_true_path)
        df["error"] = df["mean_true"] - df["mean_pred"]

        bootstrap_errs = [
            group["error"].to_numpy(dtype=float)
            for _, group in df.groupby("series_id", sort=True)
        ]

        bootstrap_errs_df = pd.DataFrame(bootstrap_errs)
        bootstrap_errs_df.to_csv(
            self.bootstrap_errs_save_path,
            mode='a', index=False, header=False
        )
        logger.info(
            f"Bootstrap errors saved to: {self.bootstrap_errs_save_path} "
            f"(shape: {bootstrap_errs_df.shape})"
        )


class QuantileProcessor(BaseProcessor):
    """分位数处理器 - 待实现"""

    def __init__(self, config: DictConfig, components: Dict[str, Any]):
        super().__init__(config, components)
        self.pro_type = "quantile"
        # 直接在此处构建 QuantileTrainer，不污染公共 components
        from src.training.quantile_trainer import QuantileTrainer
        self.quantile_trainer = QuantileTrainer(
            config,
            self.data_loader,
            self.mean_model,
            self.evaluator
        )
    
    def train(self, args) -> Dict[str, Any]:
        """Quantile 训练流程"""
        logger.info("=" * 50)
        logger.info("[Quantile] Starting training...")
        
        self.quantile_trainer.train_mean_model(force_retrain=args.force_retrain)

        train_result = {}
        if args.evaluate:
            forecasts, tss = self.quantile_trainer.predict()
            train_result['forecasts'] = forecasts
            train_result['tss'] = tss
        return {}
        
    
    def predict(self, args, train_result: Dict[str, Any]) -> Dict[str, Any]:
        logger.info("=" * 50)
        logger.info("[Quantile] Starting prediction...")

        # 复用 train 阶段的预测，避免重复推理
        if train_result and 'forecasts' in train_result:
            forecasts = train_result['forecasts']
            tss = train_result['tss']
            logger.info("[Quantile] Reusing forecasts from training stage.")
        else:
            forecasts, tss = self.quantile_trainer.predict()

        predict_result = {}
        if args.evaluate:
            agg_metrics, ts_metrics = self.quantile_trainer.evaluate(forecasts, tss)
            predict_result['agg_metrics'] = agg_metrics
            predict_result['ts_metrics'] = ts_metrics
            logger.info(f"[Quantile] agg_metrics: {agg_metrics}")

            if self.path_manager:
                self.path_manager.save_experiment_results(
                    exp_dir=Path(self.exp_dir),
                    mean_metrics=agg_metrics,
                    mean_ts_metrics=ts_metrics,
                    final_metrics=None,
                    final_ts_metrics=None,
                    config=self.config
                )

        return predict_result