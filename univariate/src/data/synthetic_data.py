import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
from torch.utils.data import Dataset
from omegaconf import DictConfig
from typing import Tuple, Optional, List, Dict, Any

# GluonTS imports
from gluonts.dataset.common import ListDataset
from gluonts.dataset.field_names import FieldName
# from gluonts.dataset.repository.datasets import MetaData


class SyntheticDataset(Dataset):
    """
    合成时间序列数据集，支持多种模型（GARCH, ARCH等），兼容GluonTS格式
    
    支持的模型类型：
    - garch: GARCH(p,q) 模型
    - arch: ARCH(p) 模型
    - 可扩展其他模型
    
    Attributes:
    -----------
    train : ListDataset
        训练数据集（GluonTS格式）
    test : ListDataset
        测试数据集（GluonTS格式，包含多个滚动窗口）
    """
    
    # 支持的模型类型
    SUPPORTED_MODELS = {'garch', 'arch', 'garch_m'}
    
    def __init__(self, config: DictConfig):
        """
        初始化合成数据集
        
        Parameters:
        -----------
        config : DictConfig
            配置对象，结构示例：
            
            方案1 - GARCH模型:
            dataset:
              name: "synthetic_garch11"
              regen: False
              freq: "h"
              seed: 1
              split:
                train_ratio: 0.9
              garch:
                name: "garch_1_1"
                burn_in: 30
                n_obs: 2400
                omega: 10
                alpha: 0.3
                beta: 0.5
                mu: 0
            
            方案2 - ARCH模型:
            dataset:
              name: "synthetic_arch4"
              freq: "h"
              seed: 1
              regen: False
              arch:
                name: "arch_4"
                burn_in: 30
                n_obs: 2400
                omega: 5
                alphas: [0.1, 0.15, 0.2, 0.25]
                mu: 0
            方案3 - GARCH-in-Mean 
            dataset:
                name: "synthetic_garch_m11"
                regen: False
                freq: "h"
                seed: 1
                split:
                    train_ratio: 0.9
                garch_m:
                    name: "garch_m_1_1"
                    burn_in: 30
                    n_obs: 2400
                    omega: 10
                    alpha: 0.3
                    beta: 0.5
                    lambda: 0.5      # 风险溢价参数
                    mu: 0
        """
        # 从配置中读取通用参数
        self._load_common_config(config)
        
        # 识别并加载特定模型配置
        self._load_model_config(config)
        
        # 验证参数有效性
        self._validate_parameters()

        if not self.regen and self.save_data_file.exists():
            self.df = pd.read_csv(self.save_data_file, parse_dates=["time"])
            self.returns, self.sigma2 = self.df["returns"].values.astype(np.float32), self.df["sigma_sq"].values.astype(np.float32)
            self.time_index = self.df["time"]
        else:       
            # 生成合成序列
            self.returns, self.sigma2 = self._generate_series()      
            # 创建时间索引
            self.time_index = self._create_time_index()
            # 创建DataFrame
            self.df = self._create_dataframe()     
            # 保存数据（如果配置中指定了路径）
            self._save_data()
        
        # 构建GluonTS格式的train/test数据集
        self._build_gluonts_datasets()
    
    def _load_common_config(self, config: DictConfig) -> None:
        """
        加载通用配置参数
        
        Parameters:
        -----------
        config : DictConfig
            OmegaConf配置对象
        """
        # 数据集基本信息
        self.dataset_name = config.dataset.name
        self.freq = config.dataset.get('freq', 'h')
        self.seed = config.dataset.get('seed', 42)
        self.regen = config.dataset.get('regen', False)
        
        # GluonTS特定参数
        self.train_test_split = config.dataset.split.get('train_ratio', 0.9)
        self.prediction_length = config.mean_model.prediction_length
        
        # 设置随机种子
        np.random.seed(self.seed)
        
        print(f"\n{'='*70}")
        print(f"{'加载数据集配置':^70}")
        print(f"{'='*70}")
        print(f"数据集名称: {self.dataset_name}")
        print(f"时间频率: {self.freq}")
        print(f"随机种子: {self.seed}")
        print(f"Train/Test 分割: {self.train_test_split * 100:.0f}% / {(1-self.train_test_split)*100:.0f}%")
        print(f"Prediction Length: {self.prediction_length}")
    
    def _load_model_config(self, config: DictConfig) -> None:
        """
        识别并加载特定模型的配置
        
        Parameters:
        -----------
        config : DictConfig
            OmegaConf配置对象
        """
        # 从数据集名称识别模型类型
        dataset_name_lower = self.dataset_name.lower()
        
        # 尝试按优先级识别模型
        self.model_type = None
        self.model_config = None
        self.save_data_file = None
        
        for model in self.SUPPORTED_MODELS:
            if model in dataset_name_lower:
                # 检查对应的配置是否存在
                if model in config.dataset:
                    self.model_type = model
                    self.model_config = config.dataset[model]
                    self.dataset_dir = Path(config.paths.dataset_path)
                    self.dataset_dir.mkdir(parents=True, exist_ok=True)
                    print(f"✓ 识别到模型类型: {model.upper()}")
                    break
        
        if self.model_type is None:
            raise ValueError(
                f"无法识别数据集名称 '{self.dataset_name}' 对应的模型。\n"
                f"支持的模型: {self.SUPPORTED_MODELS}\n"
                f"数据集名称应包含模型标识符，例如：\n"
                f"  - 'synthetic_garch11' → garch 模型\n"
                f"  - 'synthetic_garch_m11_tail' → garch 模型\n"
                f"  - 'synthetic_arch4' → arch 模型"
            )
        
        if self.model_config is None:
            raise ValueError(
                f"数据集名称中包含 '{self.model_type}'，但配置中缺少对应的 "
                f"config.dataset.{self.model_type} 部分"
            )
        
        # 根据模型类型加载特定参数: 目前只有garch 和 arch
        if self.model_type == 'garch':
            self._load_garch_config()
        elif self.model_type == 'arch':
            self._load_arch_config()
        elif self.model_type == 'garch_m':
            self._load_garch_m_config()
        
        self.save_data_file = self.dataset_dir / self.saving_file_name
        print(f"save_data_file: {self.save_data_file}")
    
    def _load_garch_config(self) -> None:
        """加载GARCH(p,q)模型配置"""
        self.model_name = self.model_config.get('name', 'garch_1_1')
        self.burn_in = self.model_config.get('burn_in', 30)
        self.n_obs = self.model_config.get('n_obs', 100 * 24)
        self.omega = self.model_config.get('omega', 10)
        self.alpha = self.model_config.get('alpha', 0.3)
        self.beta = self.model_config.get('beta', 0.5)
        self.mu = self.model_config.get('mu', 0)
        
        self.n_total = self.burn_in + self.n_obs

        self.saving_file_name = f'{self.model_name}_{self.seed}_{self.n_obs}_{self.alpha}_{self.beta}_{self.mu}.csv'
        
        print(f"\n【GARCH(1,1) 参数】")
        print(f"  模型名称: {self.model_name}")
        print(f"  Burn-in: {self.burn_in}")
        print(f"  观测数: {self.n_obs}")
        print(f"  omega: {self.omega}")
        print(f"  alpha: {self.alpha}")
        print(f"  beta: {self.beta}")
        print(f"  mu: {self.mu}")
    
    def _load_garch_m_config(self) -> None:
        """加载GARCH-in-Mean(1,1)模型配置"""
        self.model_name = self.model_config.get('name', 'garch_m_1_1')
        self.burn_in = self.model_config.get('burn_in', 30)
        self.n_obs = self.model_config.get('n_obs', 100 * 24)
        self.omega = self.model_config.get('omega', 10)
        self.alpha = self.model_config.get('alpha', 0.3)
        self.beta = self.model_config.get('beta', 0.5)
        self.mu = self.model_config.get('mu', 0)
        self.lambda_param = self.model_config.get('lambda', 0.5)  # 风险溢价参数
        
        self.n_total = self.burn_in + self.n_obs
        
        self.saving_file_name = f'{self.model_name}_{self.seed}_{self.n_obs}_{self.alpha}_{self.beta}_{self.lambda_param}_{self.omega}.csv'
        
        print(f"\n【GARCH-in-Mean(1,1) 参数】")
        print(f"  模型名称: {self.model_name}")
        print(f"  Burn-in: {self.burn_in}")
        print(f"  观测数: {self.n_obs}")
        print(f"  omega: {self.omega}")
        print(f"  alpha: {self.alpha}")
        print(f"  beta: {self.beta}")
        print(f"  lambda (风险溢价): {self.lambda_param}")
        print(f"  mu: {self.mu}")

    # def _load_arch_config(self) -> None:
    #     """加载ARCH(p)模型配置"""
    #     self.model_name = self.model_config.get('name', 'arch_4')
    #     self.burn_in = self.model_config.get('burn_in', 30)
    #     self.n_obs = self.model_config.get('n_obs', 100 * 24)
    #     self.omega = self.model_config.get('omega', 5)
    #     self.alphas = self.model_config.get('alphas', [0.1, 0.15, 0.2, 0.25])
    #     self.mu = self.model_config.get('mu', 0)
        
    #     # ARCH没有beta参数
    #     self.beta = 0
    #     self.alpha = None  # 用alphas代替
        
    #     self.n_total = self.burn_in + self.n_obs
        
    #     print(f"\n【ARCH({len(self.alphas)}) 参数】")
    #     print(f"  模型名称: {self.model_name}")
    #     print(f"  Burn-in: {self.burn_in}")
    #     print(f"  观测数: {self.n_obs}")
    #     print(f"  omega: {self.omega}")
    #     print(f"  alphas: {self.alphas}")
    #     print(f"  mu: {self.mu}")
    
    def _validate_parameters(self) -> None:
        """验证模型参数的有效性"""
        if self.omega <= 0:
            raise ValueError(f"omega 必须大于0，当前值: {self.omega}")
        
        if self.n_obs <= 0:
            raise ValueError(f"n_obs 必须大于0，当前值: {self.n_obs}")
        
        if self.burn_in < 0:
            raise ValueError(f"burn_in 必须非负，当前值: {self.burn_in}")
        
        if not (0 < self.train_test_split < 1):
            raise ValueError(
                f"train_test_split 必须在(0,1)之间，当前值: {self.train_test_split}"
            )
        
        if self.prediction_length <= 0:
            raise ValueError(
                f"prediction_length 必须大于0，当前值: {self.prediction_length}"
            )
        
        # 模型特定验证
        if self.model_type == 'garch':
            self._validate_garch()
        elif self.model_type == 'arch':
            self._validate_arch()
        elif self.model_type == 'garch_m':
            self._validate_garch_m()
    
    def _validate_garch(self) -> None:
        """验证GARCH参数"""
        if not (0 < self.alpha < 1):
            raise ValueError(f"alpha 必须在(0,1)之间，当前值: {self.alpha}")
        
        if not (0 < self.beta < 1):
            raise ValueError(f"beta 必须在(0,1)之间，当前值: {self.beta}")
        
        if self.alpha + self.beta >= 1:
            raise ValueError(
                f"alpha + beta 必须小于1（平稳性条件），当前值: {self.alpha + self.beta}"
            )
    
    def _validate_arch(self) -> None:
        """验证ARCH参数"""
        if not isinstance(self.alphas, (list, tuple, np.ndarray)):
            raise ValueError(f"alphas 必须是列表或数组")
        
        if len(self.alphas) == 0:
            raise ValueError("alphas 不能为空")
        
        for i, a in enumerate(self.alphas):
            if not (0 < a < 1):
                raise ValueError(f"alphas[{i}] 必须在(0,1)之间，当前值: {a}")
        
        if sum(self.alphas) >= 1:
            raise ValueError(
                f"sum(alphas) 必须小于1（平稳性条件），当前值: {sum(self.alphas)}"
            )
    
    def _validate_garch_m(self) -> None:
        """验证GARCH-in-Mean参数"""
        if not (0 < self.alpha < 1):
            raise ValueError(f"alpha 必须在(0,1)之间，当前值: {self.alpha}")
        
        if not (0 < self.beta < 1):
            raise ValueError(f"beta 必须在(0,1)之间，当前值: {self.beta}")
        
        if self.alpha + self.beta >= 1:
            raise ValueError(
                f"alpha + beta 必须小于1（平稳性条件），当前值: {self.alpha + self.beta}"
            )
        
        # lambda 可以是任意实数（通常为正表示风险溢价）
        if not isinstance(self.lambda_param, (int, float)):
            raise ValueError(f"lambda 必须是数值，当前值: {self.lambda_param}")
    
    def _generate_series(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        根据模型类型生成时间序列
        
        Returns:
        --------
        tuple
            (returns, sigma2) 两个数组，都已去除burn_in部分
        """
        if self.model_type == 'garch':
            return self._generate_garch_series()
        elif self.model_type == 'arch':
            return self._generate_arch_series()
        elif self.model_type == 'garch_m':
            return self._generate_garch_m_series()
        else:
            raise ValueError(f"未知模型类型: {self.model_type}")
    
    def _generate_garch_series(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成GARCH(1,1)时间序列
        
        GARCH(1,1)模型方程：
        - returns[t] = mu + sqrt(sigma2[t]) * epsilon[t]
        - sigma2[t] = omega + alpha * returns[t-1]^2 + beta * sigma2[t-1]
        
        Returns:
        --------
        tuple
            (returns, sigma2) 两个数组，都已去除burn_in部分
        """
        # 初始化数组
        returns = np.zeros(self.n_total)
        sigma2 = np.zeros(self.n_total)
        # epsilon = np.random.standard_normal(self.n_total)
        #############long tail#################
        df = 5  # 自由度，可以自己调整（必须 > 2）
        epsilon = np.random.standard_t(df, size=self.n_total)

        # normalize variance to 1
        epsilon = epsilon / np.sqrt(df / (df - 2))
        ##############################
        
        # 初始条件：无条件方差
        sigma2[0] = self.omega / (1 - self.alpha - self.beta)
        
        # 生成GARCH序列
        for t in range(1, self.n_total):
            # 条件方差方程
            sigma2[t] = self.omega + self.alpha * (returns[t-1]**2) + self.beta * sigma2[t-1]
            
            # 确保方差为正
            sigma2[t] = max(sigma2[t], 1e-8)
            
            # 收益率方程
            returns[t] = self.mu + np.sqrt(sigma2[t]) * epsilon[t]
        
        # 去除burn_in部分
        returns_clean = returns[self.burn_in:]
        sigma2_clean = sigma2[self.burn_in:]
        
        return returns_clean, sigma2_clean
    
    def _generate_garch_m_series(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成GARCH-in-Mean(1,1)时间序列
        
        GARCH-in-Mean模型方程：
        - returns[t] = mu + lambda * sigma2[t] + sqrt(sigma2[t]) * epsilon[t]
        - sigma2[t] = omega + alpha * returns[t-1]^2 + beta * sigma2[t-1]
        
        其中 lambda 是风险溢价参数，表示波动率对收益的影响
        
        Returns:
        --------
        tuple
            (returns, sigma2) 两个数组，都已去除burn_in部分
        """
        # 初始化数组
        returns = np.zeros(self.n_total)
        sigma2 = np.zeros(self.n_total)
        
        # 生成误差项（使用t分布以捕捉厚尾特性）
        df = 5  # 自由度
        epsilon = np.random.standard_t(df, size=self.n_total)
        # 标准化方差为1
        epsilon = epsilon / np.sqrt(df / (df - 2))
        
        # 初始条件：无条件方差
        sigma2[0] = self.omega / (1 - self.alpha - self.beta)
        print(f'wadsfjdlksf 999 {sigma2[0]}')
        # # ★ 关键修复：初始化第一个观测值
        # returns[0] = self.mu + self.lambda_param * sigma2[0] + np.sqrt(sigma2[0]) * epsilon[0]
        
        # 生成GARCH-in-Mean序列
        for t in range(1, self.n_total):
            # 条件方差方程
            sigma2[t] = self.omega + self.alpha * (returns[t-1]**2) + self.beta * sigma2[t-1]
            
            # 确保方差为正
            sigma2[t] = max(sigma2[t], 1e-8)
            
            # 均值方程：包含风险溢价项 lambda * sigma2[t]
            returns[t] = self.mu + self.lambda_param * sigma2[t] + np.sqrt(sigma2[t]) * epsilon[t]
        
        # 去除burn_in部分
        returns_clean = returns[self.burn_in:]
        sigma2_clean = sigma2[self.burn_in:]
        print(f'wadsfjdlksf {returns_clean[:10]}')
        print(f'wadsfjdlksf 2 {sigma2_clean[:10]}')
        
        return returns_clean, sigma2_clean

    def _generate_arch_series(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成ARCH(p)时间序列
        
        ARCH(p)模型方程：
        - returns[t] = mu + sqrt(sigma2[t]) * epsilon[t]
        - sigma2[t] = omega + sum(alpha_i * returns[t-i]^2)
        
        Returns:
        --------
        tuple
            (returns, sigma2) 两个数组，都已去除burn_in部分
        """
        p = len(self.alphas)
        
        # 初始化数组
        returns = np.zeros(self.n_total)
        sigma2 = np.zeros(self.n_total)
        epsilon = np.random.standard_normal(self.n_total)
        
        # 初始条件：无条件方差
        sigma2[0] = self.omega / (1 - sum(self.alphas))
        
        # 生成ARCH序列
        for t in range(1, self.n_total):
            # 条件方差方程
            sigma2[t] = self.omega
            for i in range(p):
                if t - i - 1 >= 0:
                    sigma2[t] += self.alphas[i] * (returns[t - i - 1] ** 2)
            
            # 确保方差为正
            sigma2[t] = max(sigma2[t], 1e-8)
            
            # 收益率方程
            returns[t] = self.mu + np.sqrt(sigma2[t]) * epsilon[t]
        
        # 去除burn_in部分
        returns_clean = returns[self.burn_in:]
        sigma2_clean = sigma2[self.burn_in:]
        
        return returns_clean, sigma2_clean
    
    def _create_time_index(self) -> pd.DatetimeIndex:
        """
        创建时间索引
        
        Returns:
        --------
        pd.DatetimeIndex
            从当前时间开始的时间序列
        """
        # 频率映射
        freq_map = {
            'h': 'H',       # 小时
            'H': 'H',
            'T': 'T',       # 分钟
            'min': 'T',
            'D': 'D',       # 天
            'd': 'D',
            'W': 'W',       # 周
            'w': 'W',
            'M': 'ME',      # 月
            'm': 'ME',
        }
        
        freq = freq_map.get(self.freq, 'H')
        
        # 创建时间索引（这里随便给一个写死的时间）
        start_time = datetime(2026, 4, 1)
        # start_time = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        time_index = pd.date_range(start=start_time, periods=self.n_obs, freq=freq)
        
        return time_index
    
    def _create_dataframe(self) -> pd.DataFrame:
        """
        创建DataFrame
        
        Returns:
        --------
        pd.DataFrame
            包含时间、收益率、波动率和平方收益率的DataFrame
        """
        df = pd.DataFrame({
            'time': self.time_index,
            'returns': self.returns,
            # 'sigma': np.sqrt(self.sigma2),
            'sigma_sq': self.sigma2,
            # 'returns_sq': self.returns ** 2,
        })
        
        return df
    
    def _save_data(self) -> None:
        """保存数据到CSV文件"""
        save_path = Path(self.save_data_file)
        print(f"数据需要保存到: {save_path}")
        # save_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.df.to_csv(save_path, index=False)
        print(f"✓ 数据已保存到: {save_path}")
    
    def _build_gluonts_datasets(self) -> None:
        """
        构建GluonTS格式的train/test数据集
        
        说明：
        ------
        训练集：包含前 train_ratio 的数据
        
        测试集：使用滚动窗口策略
        - 每个测试窗口包含：所有训练数据 + 部分测试数据
        - 按 prediction_length 步长滚动
        - 模型使用最后的 CONTEXT_LEN 步预测接下来的 prediction_length 步
        """
        # 计算训练/测试分割点
        n_total = len(self.returns)
        n_train = int(n_total * self.train_test_split)
        n_test = n_total - n_train
        
        # 验证测试区足够长
        if n_test < self.prediction_length:
            raise ValueError(
                f"测试区长度 {n_test} 小于 prediction_length {self.prediction_length}！"
            )
        
        # 转换为float32以节省内存
        values = self.returns.astype(np.float32)
        
        # 获取起始时间周期（GluonTS需要）
        start_time = self.time_index[0]
        start_period = pd.Period(start_time, freq=self.freq.upper() if len(self.freq) == 1 else 'H')
        
        print(f"\n{'='*70}")
        print(f"{'GluonTS 数据集统计信息':^70}")
        print(f"{'='*70}")
        print(f"总长度 = {n_total} | 训练 = {n_train} | 测试 = {n_test}")
        print(f"Prediction Length = {self.prediction_length}")
        
        # ─────────────────────────────────────────────
        # 构建 TRAIN 数据集
        # ─────────────────────────────────────────────
        train_entry = {
            FieldName.TARGET: values[:n_train],
            FieldName.START: start_period,
            FieldName.FEAT_STATIC_CAT: np.array([0], dtype=np.int32),
            FieldName.ITEM_ID: f"series_1_{self.model_type}_train",
        }
        
        self.train = ListDataset(
            data_iter=[train_entry],
            freq=self.freq,
        )
        
        # ─────────────────────────────────────────────
        # 构建 TEST 数据集（滚动窗口）
        # ─────────────────────────────────────────────
        n_windows = n_test // self.prediction_length
        
        print(f"测试窗口数 = {n_windows}")
        print(f"覆盖测试区 {n_windows * self.prediction_length}/{n_test} 步")
        print(f"{'='*70}\n")
        
        test_entries = []
        for i in range(n_windows):
            # 截止位置：训练区末尾 + (i+1)*prediction_length 步
            end_idx = n_train + (i + 1) * self.prediction_length
            
            test_entries.append({
                FieldName.TARGET: values[:end_idx],
                FieldName.START: start_period,
                FieldName.FEAT_STATIC_CAT: np.array([0], dtype=np.int32),
                FieldName.ITEM_ID: f"series_1_{self.model_type}_w{i}",
            })
        
        self.test = ListDataset(
            data_iter=test_entries,
            freq=self.freq,
        )
        
        # ─────────────────────────────────────────────
        # 保存元数据（可选）
        # ─────────────────────────────────────────────
        # self.metadata = MetaData(
        #     freq=self.freq,
        #     prediction_length=self.prediction_length,
        # )
        
        # 创建完整的 TrainDatasets 对象
        # self.train_test_datasets = TrainDatasets(
        #     # metadata=self.metadata,
        #     train=self.train,
        #     test=self.test,
        # )
    
    def __len__(self) -> int:
        """返回原始数据集长度"""
        return len(self.returns)
    
    def __getitem__(self, idx: int) -> Tuple[float, pd.Timestamp]:
        """
        获取单个样本
        
        Parameters:
        -----------
        idx : int
            索引
            
        Returns:
        --------
        tuple
            (收益率, 波动率, 时间戳)
        """
        return (
            self.returns[idx],
            # np.sqrt(self.sigma2[idx]),
            self.time_index[idx]
        )
    
    # def get_batch_sequence(
    #     self, 
    #     seq_length: int, 
    #     batch_size: Optional[int] = None
    # ) -> Tuple[np.ndarray, np.ndarray]:
    #     """
    #     生成时间序列预测的批次数据
        
    #     Parameters:
    #     -----------
    #     seq_length : int
    #         序列长度
    #     batch_size : int, optional
    #         批次大小。如果为None，返回所有可能的序列
            
    #     Returns:
    #     --------
    #     tuple
    #         (X, y) 其中X为输入序列 shape=(batch_size, seq_length)，
    #                 y为目标值 shape=(batch_size,)
    #     """
    #     X = []
    #     y = []
        
    #     max_idx = len(self.returns) - seq_length - 1
        
    #     if batch_size is None:
    #         batch_size = max_idx
        
    #     for _ in range(min(batch_size, max_idx)):
    #         start_idx = np.random.randint(0, max_idx)
    #         X.append(self.returns[start_idx:start_idx + seq_length])
    #         y.append(self.returns[start_idx + seq_length])
        
    #     return np.array(X), np.array(y)
    
    def get_statistics(self) -> Dict[str, float]:
        """
        获取数据统计信息
        
        Returns:
        --------
        dict
            包含各种统计量的字典
        """
        return {
            'mean_return': float(np.mean(self.returns)),
            'std_return': float(np.std(self.returns)),
            'mean_volatility': float(np.mean(np.sqrt(self.sigma2))),
            'min_return': float(np.min(self.returns)),
            'max_return': float(np.max(self.returns)),
            'skewness': float(self._calculate_skewness()),
            'kurtosis': float(self._calculate_kurtosis()),
        }
    
    def _calculate_skewness(self) -> float:
        """计算偏度"""
        return np.mean(((self.returns - np.mean(self.returns)) / np.std(self.returns)) ** 3)
    
    def _calculate_kurtosis(self) -> float:
        """计算峰度"""
        return np.mean(((self.returns - np.mean(self.returns)) / np.std(self.returns)) ** 4) - 3
    
    def plot(self, figsize: Tuple[int, int] = (14, 8)) -> None:
        """
        绘制收益率和波动率图表
        
        Parameters:
        -----------
        figsize : tuple
            图表大小
        """
        fig, axes = plt.subplots(3, 1, figsize=figsize)
        
        # 收益率
        axes[0].plot(self.time_index, self.returns, linewidth=0.8, color='blue')
        axes[0].set_title(f'{self.model_type.upper()} 收益率序列', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('收益率')
        axes[0].grid(True, alpha=0.3)
        
        # 波动率
        sigma = np.sqrt(self.sigma2)
        axes[1].plot(self.time_index, sigma, linewidth=0.8, color='red')
        axes[1].set_title('条件波动率', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('波动率')
        axes[1].grid(True, alpha=0.3)
        
        # 平方收益率
        axes[2].plot(self.time_index, self.returns**2, linewidth=0.8, color='green', alpha=0.7)
        axes[2].set_title('平方收益率', fontsize=12, fontweight='bold')
        axes[2].set_ylabel('收益率²')
        axes[2].set_xlabel('时间')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def print_dataset_info(self) -> None:
        """打印数据集详细信息"""
        print(f"\n{'='*70}")
        print(f"{'SyntheticDataset 信息':^70}")
        print(f"{'='*70}")
        
        print(f"\n【基本信息】")
        print(f"  数据集名称: {self.dataset_name}")
        print(f"  时间频率: {self.freq}")
        print(f"  随机种子: {self.seed}")
        
        print(f"\n【模型类型】")
        print(f"  模型: {self.model_type.upper()}")
        print(f"  模型名称: {self.model_name}")
        
        print(f"\n【数据集规模】")
        print(f"  总长度: {len(self)}")
        print(f"  训练集条数: {len(list(self.train))}")
        print(f"  测试集窗口数: {len(list(self.test))}")
        
        print(f"\n【GluonTS 配置】")
        print(f"  Prediction Length: {self.prediction_length}")
        print(f"  Train/Test 分割: {self.train_test_split * 100:.0f}% / {(1-self.train_test_split)*100:.0f}%")
        print(f"  频率: {self.freq}")
        
        print(f"\n【统计信息】")
        stats = self.get_statistics()
        for key, value in stats.items():
            print(f"  {key}: {value:.6f}")
        
        print(f"{'='*70}\n")
