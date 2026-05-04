"""
路径管理器 - 统一管理实验路径
"""
import os
import json

from .helpers import filter_metrics

from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
from omegaconf import OmegaConf, DictConfig



class PathManager:
    """
    初始化路径管理器
    
    Args:
        base_dir: 基础目录（项目根目录）
        pro_type: 处理类型 ('probres' | 'quantile' | 'bootstrap')
    """
    
    def __init__(self, base_dir: str = ".", prob_type: str = "probres"):
        self.base_dir = Path(base_dir)
        self.pro_type = prob_type


        self.res_dir = self.base_dir / "res"
        self.res_dir.mkdir(parents=True, exist_ok=True)

        # 全局结果文件 - 放在项目根目录下
        if prob_type == "quantile":
            self.global_metrics_file = self.res_dir / "quantile_metrics.json"
        elif prob_type == "bootstrap":                              # ++ bootstrap 专属
            self.global_metrics_file = self.res_dir / "bootstrap_metrics.json"
        elif prob_type == "cqr":                                      # 新增
            self.global_metrics_file = self.res_dir / "cqr_metrics.json"
        else:  # probres
            self.global_metrics_file = self.res_dir / "final_metrics.json"
        
        # # 全局结果文件
        # self.global_metrics_file = self.res_dir / "final_metrics.json"

        # 实验结果子目录 - 根据pro_type分别放置在res下
        if prob_type == "quantile":
            self.res_dir = self.res_dir / "quantile"
        elif prob_type == "cqr":
            self.res_dir = self.res_dir / "cqr"
        # else:  # probres
        #     self.res_dir = self.res_dir
        
        self.res_dir.mkdir(parents=True, exist_ok=True)
        
    def create_experiment_dir(self, config: DictConfig) -> Path:
        """
        创建实验目录
        
        Args:
            config: 配置字典
            
        Returns:
            实验目录路径
        """
        # 提取配置
        mean_model = config.mean_model
        dataset = config.dataset
        dataset_name = dataset.name

        if dataset_name.startswith("synthetic"):
            dataset_tag = f"{dataset_name}_{dataset.seed}"
        elif dataset_name.startswith("sp500"):
            if dataset.get("split", None) is None:
                split_style = "last"
            else:
                split_style = f"split_{int(dataset.split.train_ratio*100)}"
            dataset_tag = f"{dataset_name}_{dataset.type}_{split_style}"
        else:
            dataset_tag = dataset_name



        mean_name = f"{mean_model.model_type}_{mean_model.context_length}_{mean_model.prediction_length}"
        mean_train_epoch = mean_model.max_epochs

        # 根据pro_type构建实验目录名
        if self.pro_type in ("probres", "bootstrap"):
            log_model = config.log_model
            log_name = f"log_{log_model.context_length}_{log_model.prediction_length}"
            log_train_epoch = log_model.max_epochs
            exp_name = f"{dataset_tag}_{mean_name}_{log_name}_{mean_train_epoch}_{log_train_epoch}"
        if self.pro_type == "cqr":
            exp_name = f"{dataset_tag}_{mean_name}_{mean_train_epoch}_{config.cqr.alpha}_{config.cqr.cal_ratio}"
        else:  # quantile
            exp_name = f"{dataset_tag}_{mean_name}_{mean_train_epoch}_{config.quantile}"
        
        exp_dir = self.res_dir / exp_name
        
        # 创建目录结构
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "models").mkdir(exist_ok=True)
        (exp_dir / "predictions").mkdir(exist_ok=True)
        (exp_dir / "plots").mkdir(exist_ok=True)
        
        # 保存配置
        config_dict = OmegaConf.to_container(config, resolve=True)
        with open(exp_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
            
        return exp_dir
    
    def save_experiment_results(self, exp_dir: Path, 
                               mean_metrics: Dict[str, Any],
                               mean_ts_metrics: Dict[str, Any],
                               final_metrics: Dict[str, Any],
                               final_ts_metrics: Dict[str, Any],
                               config: DictConfig= None) -> None:
        """
        保存实验结果
        
        Args:
            exp_dir: 实验目录
            mean_metrics: Mean model的评估指标
            mean_ts_metrics: Mean model的时间序列指标
            final_metrics: 最终模型的评估指标（probres特有）
            final_ts_metrics: 最终模型的时间序列指标（probres特有）
            config: 实验配置（可选）
        """
        # 组合结果
        if self.pro_type in ("probres", "bootstrap"):
            # probres保持原有逻辑
            results = {
                "mean_model_results": filter_metrics(mean_metrics, mean_ts_metrics),
                "final_model_results": filter_metrics(final_metrics, final_ts_metrics),
            }
        elif self.pro_type == "cqr":
            results = {
                "uncalibrated_results": filter_metrics(mean_metrics, mean_ts_metrics),
                "final_model_results": filter_metrics(final_metrics, final_ts_metrics),
            }
        else:  # quantile
            # quantile只有mean_model结果
            results = {
                "mean_model_results": filter_metrics(mean_metrics, mean_ts_metrics),
            }
        
        print("+++++++++++++++++")
        print(results)
        print("+++++++++++++++++")
        
        
        # 保存到实验目录
        if self.pro_type in ("probres", "quantile"):
            with open(exp_dir / "metrics.json", 'w') as f:
                json.dump(results, f, indent=2)
        
        # 更新全局结果文件
        self.update_global_metrics(exp_dir.name, results, config)
    
    def update_global_metrics(self, exp_name: str, 
                            results: Dict[str, Any],
                            config: DictConfig = None) -> None:
        """
        更新全局指标文件
        
        Args:
            exp_name: 实验名称
            results: 包含mean和final的结果
            config: 实验配置
        """
        # 读取现有结果
        if self.global_metrics_file.exists():
            with open(self.global_metrics_file, 'r') as f:
                all_results = json.load(f)
        else:
            all_results = {}
        
        # 构建记录
        record = {
            "timestamp": datetime.now().isoformat(),
            "pro_type": self.pro_type,
            # "mean_model_results": results.get("mean_model_results", {}),
            # "final_model_results": results.get("final_model_results", {}),
        }
        
        if self.pro_type in ("probres", "bootstrap"):
            record["mean_model_results"] = results.get("mean_model_results", {})
            record["final_model_results"] = results.get("final_model_results", {})
            
            # 添加关键配置信息
            if config:
                record["config_summary"] = {
                    "mean_model_type": config['mean_model']['model_type'],
                    "mean_config": f"{config['mean_model']['context_length']}-{config['mean_model']['prediction_length']}",
                    "log_config": f"{config['log_model']['context_length']}-{config['log_model']['prediction_length']}"
                }
        elif self.pro_type == "cqr":
            record["uncalibrated_results"] = results.get("uncalibrated_results", {})
            record["final_model_results"] = results.get("final_model_results", {})
            if config:
                record["config_summary"] = {
                    "mean_model_type": config['mean_model']['model_type'],
                    "mean_config": (
                        f"{config['mean_model']['context_length']}-"
                        f"{config['mean_model']['prediction_length']}"
                    ),
                    "cqr_alpha": config.get('cqr', {}).get('alpha', 0.1),
                    "cqr_cal_ratio": config.get('cqr', {}).get('cal_ratio', 0.2),
                }
        else:  # quantile
            record["mean_model_results"] = results.get("mean_model_results", {})
            
            # 添加关键配置信息
            if config:
                record["config_summary"] = {
                    "mean_model_type": config['mean_model']['model_type'],
                    "mean_config": f"{config['mean_model']['context_length']}-{config['mean_model']['prediction_length']}",
                }
        
        all_results[exp_name] = record
        
        # 保存
        with open(self.global_metrics_file, 'w') as f:
            json.dump(all_results, f, indent=2)
    
    def get_latest_experiment(self) -> Optional[Path]:
        """获取最新的实验目录"""
        exp_dirs = [d for d in self.res_dir.iterdir() if d.is_dir()]
        if exp_dirs:
            return max(exp_dirs, key=lambda x: x.stat().st_mtime)
        return None
    
    def list_experiments(self) -> list:
        """列出所有实验"""
        return [d.name for d in self.res_dir.iterdir() if d.is_dir()]
    def get_global_metrics_file(self) -> Path:
        """获取全局指标文件路径"""
        return self.global_metrics_file
