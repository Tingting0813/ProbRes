"""
时间序列预测主程序
"""
import os
from omegaconf import OmegaConf, DictConfig
import argparse
import logging
import warnings
import numpy as np
from pathlib import Path

import pandas as pd
from gluonts.model.predictor import Predictor
from config_manager import ConfigManager, ProcessTypeFactory

# 导入自定义模块
from src.data.data_loader import DataLoader
from src.models.mean_model import MeanModel
from src.models.log_model import LogModel
from src.training.trainer import Trainer
from src.evaluation.evaluator import ModelEvaluator
from src.utils.path_manager import PathManager

# 配置日志
def setup_logging(log_level="INFO"):
    """设置日志配置"""
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

def load_config(config_path: str) -> DictConfig:
    """加载配置文件"""
    cfg = OmegaConf.load(config_path)
    return cfg


def initialize_components(config, exp_dir):
    pro_type = config.pro_type
    logger = logging.getLogger(__name__)
    logger.info(f"Initializing components for pro_type='{pro_type}'...")

    # 所有模式公共组件
    data_loader = DataLoader(config)
    mean_model  = MeanModel(config)
    evaluator   = ModelEvaluator(config)

    data_loader.load_dataset()
    logger.info(f"Dataset info: {data_loader.get_dataset_info()}")

    components = {
        'data_loader': data_loader,
        'mean_model':  mean_model,
        'evaluator':   evaluator,
        'exp_dir' : exp_dir,
        'log_model':   None,  # quantile 模式不需要
        'trainer':     None,  # quantile 模式不需要
    }

    if pro_type == 'probres':
        logger.info("Initializing LogModel and Trainer for probres mode...")
        log_model = LogModel(config)
        trainer   = Trainer(config, data_loader, mean_model, log_model)
        components['log_model'] = log_model
        components['trainer']   = trainer
    elif pro_type == 'bootstrap':
        # ++ bootstrap 模式 Trainer（用于 mean 预测和 rolling_forecast, 但是不需要log_model
        logger.info("Initializing LogModel and Trainer for bootstrap mode...")
        trainer   = Trainer(config, data_loader, mean_model, None)
        components['trainer']   = trainer

    # quantile 模式：QuantileTrainer 在 QuantileProcessor.__init__ 内部创建
    # 不需要在此处初始化任何额外组件

    return components

def main(args):
    """主函数"""
    logger = logging.getLogger(__name__)
    
    # 设置日志
    setup_logging(args.log_level)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    
    # ===================配置================
    # 加载配置
    config = load_config(args.config)
    config_manager = ConfigManager(config, args)
    
    # 初始化路径管理器（这里假设你有这个）
    project_root = Path(__file__).resolve().parent
    path_manager = PathManager(base_dir=project_root, prob_type=args.pro_type) 
    
    config, exp_dir, path_manager = config_manager.load_and_prepare_config(path_manager)
    logger.info(f"wangme config {config}")
    logger.info(f"wangme exp_dir {exp_dir}")
    # logger.info("wangme config {config}")
    # =====================================
    
    # 初始化组件
    components = initialize_components(config, exp_dir)
    components['path_manager'] = path_manager
    
    # 根据pro_type获取相应的处理器
    logger.info(f"Using processor type: {args.pro_type}")
    processor = ProcessTypeFactory.get_processor(args.pro_type, config, components)
    
    # 执行流程
    train_result = None
    if args.mode == 'train' or args.mode == 'all':
        train_result = processor.train(args)
    
    if args.mode == 'predict' or args.mode == 'all':
        predict_result = processor.predict(args, train_result or {})
    
    logger.info("=" * 50)
    logger.info("Process completed successfully!")


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Time Series Forecasting")
    parser.add_argument("--config", type=str, required=True,
                       help="Path to config file")
    parser.add_argument("--mode", type=str, default="all",
                       choices=["train", "predict", "all"],
                       help="Running mode")
    parser.add_argument("--force-retrain", action="store_true",
                       help="Force retrain models")
    parser.add_argument("--evaluate", action="store_true", default=True,
                       help="Evaluate models")
    parser.add_argument("--visualize", action="store_true", default=True,
                       help="Generate visualizations")
    parser.add_argument("--series-idx", type=int, default=0,
                       help="Time series index for visualization")
    parser.add_argument("--reforcast", action="store_true", default=False,
                       help="force rolling forcast one more time")
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    # 方法相关配置
    parser.add_argument("--pro-type", type=str, default="probres", required=True, dest="pro_type",
                       choices=["probres", "quantile", "bootstrap"],
                       help="Processing type: probres (probability residuals) or quantile")
    
    # OmegaConf动态参数覆盖
    parser.add_argument("--max-epochs", type=int, default=None, dest="max_epochs",
                       help="Override max_epochs for both mean_model and log_model")
    parser.add_argument("--mean-epochs", type=int, default=None, dest="mean_epochs",
                       help="Override max_epochs for mean_model only")
    parser.add_argument("--log-epochs", type=int, default=None, dest="log_epochs",
                       help="Override max_epochs for log_model only")
    parser.add_argument("--seed", type=int, default=None, dest="seed",
                       help="Random seed, Override if have")
    parser.add_argument("--quantile", type=float, default=0.4, dest="quantile",
                       help="Override quantile lag, only need when pro-type == quantile ")
    
    args = parser.parse_args()
    main(args)