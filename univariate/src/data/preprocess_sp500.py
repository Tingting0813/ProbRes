# ./src/data/preprocess_sp500.py

"""
S&P 500 数据预处理模块

功能：
1. 读取原始CSV文件 (date, open, high, low, close, volume, Name)
2. 根据Name字段映射到GICS分类
3. 计算对数收益率 (基于close价格)
4. 将数据按GICS分类组织到不同文件夹
5. 保存为处理后的CSV (date, log_returns)
"""

import numpy as np
import pandas as pd
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# GICS 11个行业分类
GICS_MAPPING = {
    'Energy': [
        'CVX', 'COP', 'EOG', 'MPC', 'PSX', 'SLB', 'CTRA', 'HES', 'OKE', 'KMI',
        'PXD', 'HAL', 'RRC', 'MRO', 'APA'
    ],

    'Materials': [
        'LIN', 'APD', 'ECL', 'SHW', 'NEM', 'FCX', 'DOW', 'DD',
        'CF', 'ALB', 'CTVA', 'WRK', 'IP', 'AMCR'
    ],

    'Industrials': [
        'BA', 'CAT', 'MMM', 'GE', 'RTX', 'HON', 'ITW', 'RSG',
        'ODFL', 'URI', 'LMT', 'NOC', 'CMI', 'CARR', 'WM'
    ],

    'Consumer Discretionary': [
        'AMZN', 'MCD', 'TSLA', 'HD', 'NKE', 'LOW', 'TJX', 'RCL', 'MAR',
        'F', 'GM', 'HLT', 'EXPE'
    ],

    'Consumer Staples': [
        'PG', 'KO', 'PEP', 'WMT', 'MO', 'CL', 'GIS', 'HSY', 'SJM',
        'KMB', 'K', 'CPB', 'EL', 'TAP', 'MNST',
        'PM'   # ✅ moved from Energy
    ],

    'Health Care': [
        'JNJ', 'UNH', 'PFE', 'ABBV', 'LLY', 'MRK', 'TMO', 'GILD',
        'AMGN', 'SYK', 'ZTS', 'VRTX', 'BIIB', 'EW', 'DXCM'
    ],

    'Financials': [
        'JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'BLK', 'SCHW', 'ICE',
        'AXP', 'BK', 'MMC', 'CB', 'SPGI', 'CFG', 'USB', 'KEY'
    ],

    'Information Technology': [
        'MSFT', 'AAPL', 'NVDA', 'AVGO', 'CRM', 'ADBE', 'CSCO',
        'QCOM', 'TXN', 'INTC', 'AMD', 'MU', 'AMAT', 'CDNS', 'NXPI', 'SNPS'
    ],

    'Communication Services': [
        'GOOGL', 'GOOG', 'META', 'DIS', 'CMCSA', 'T', 'VZ', 'NFLX',
        'CHTR', 'FOX', 'FOXA', 'EA', 'TTWO'
    ],

    'Utilities': [
        'NEE', 'DUK', 'SO', 'EXC', 'D', 'AEP', 'PPL', 'AWK', 'XEL',
        'SRE', 'ED', 'PNW', 'FE', 'CMS', 'NRG'
    ],

    'Real Estate': [
        'PLD', 'AMT', 'EQIX', 'DLR', 'CCI', 'WELL', 'VICI', 'O', 'PSA',
        'SPG', 'AVB', 'ARE', 'EXR', 'SBAC', 'STAG', 'UMH'
    ],
}


class SP500Preprocessor:
    """
    S&P 500 数据预处理器
    
    功能：
    - 从原始CSV读取数据
    - 根据股票代码映射到GICS分类
    - 计算对数收益率
    - 按分类组织输出数据
    """
    
    def __init__(
        self,
        input_dir: Path = Path('./dataset/individual_stocks_5yr'),
        output_dir: Path = Path('./dataset/sp500_processed'),
        custom_gics_mapping: Optional[Dict[str, str]] = None
    ):
        """
        初始化预处理器
        
        Parameters:
        -----------
        input_dir : Path
            输入数据目录，包含*_data.csv文件
        output_dir : Path
            输出数据目录，将创建GICS分类的子文件夹
        custom_gics_mapping : Optional[Dict]
            自定义的股票-GICS映射，格式: {ticker: 'GICS_Category'}
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        
        # 构建反向映射: ticker -> GICS分类
        self.ticker_to_gics = {}
        for gics, tickers in GICS_MAPPING.items():
            for ticker in tickers:
                self.ticker_to_gics[ticker.upper()] = gics
        
        # 如果提供了自定义映射，覆盖默认映射
        if custom_gics_mapping:
            self.ticker_to_gics.update({
                k.upper(): v for k, v in custom_gics_mapping.items()
            })
        
        # 统计信息
        self.stats = {
            'total_files': 0,
            'processed_files': 0,
            'failed_files': 0,
            'by_gics': defaultdict(int),
            'total_rows': 0,
        }
        
        logger.info(f"✓ 初始化预处理器")
        logger.info(f"  输入目录: {self.input_dir}")
        logger.info(f"  输出目录: {self.output_dir}")
        logger.info(f"  GICS分类数: {len(GICS_MAPPING)}")
        logger.info(f"  映射的股票数: {len(self.ticker_to_gics)}")
    
    def preprocess_all(self, create_all_category: bool = True) -> None:
        """
        处理所有CSV文件
        
        Parameters:
        -----------
        create_all_category : bool
            是否创建"ALL"文件夹，包含所有数据
        """
        print(f"\n{'='*70}")
        print(f"{'S&P 500 数据预处理':^70}")
        print(f"{'='*70}\n")
        
        # 检查输入目录
        if not self.input_dir.exists():
            raise FileNotFoundError(f"输入目录不存在: {self.input_dir}")
        
        # 获取所有CSV文件
        csv_files = sorted(self.input_dir.glob('*_data.csv'))
        self.stats['total_files'] = len(csv_files)
        
        if len(csv_files) == 0:
            raise FileNotFoundError(
                f"未找到CSV文件。期望文件名格式: *_data.csv\n"
                f"搜索路径: {self.input_dir}"
            )
        
        logger.info(f"发现 {len(csv_files)} 个CSV文件")
        
        # 用于存储所有数据（如果需要创建ALL类别）
        all_data = []
        
        # 处理每个CSV文件
        for csv_file in csv_files:
            ticker = csv_file.stem.replace('_data', '').upper()
            
            try:
                # 读取CSV
                df = pd.read_csv(csv_file)
                
                # 处理数据
                df_processed = self._process_single_file(df, ticker)
                
                if df_processed is None or len(df_processed) == 0:
                    logger.warning(f"✗ {ticker}: 处理后数据为空，跳过")
                    self.stats['failed_files'] += 1
                    continue
                
                # 确定GICS分类
                gics = self.ticker_to_gics.get(ticker, 'Other')
                if gics == 'Other':
                    logger.warning(f"⚠ {ticker}: 未找到GICS分类，默认为'Other'")
                
                # 创建输出目录
                output_category_dir = self.output_dir / gics
                output_category_dir.mkdir(parents=True, exist_ok=True)
                
                # 保存处理后的数据
                output_file = output_category_dir / f"{ticker}_data.csv"
                df_processed.to_csv(output_file, index=False)
                
                self.stats['processed_files'] += 1
                self.stats['by_gics'][gics] += 1
                self.stats['total_rows'] += len(df_processed)
                
                logger.info(
                    f"✓ {ticker:6s} → {gics:25s} | "
                    f"行数: {len(df_processed):5d} | {output_file.relative_to(self.output_dir)}"
                )
                
                # 添加到all_data
                if create_all_category:
                    df_processed['ticker'] = ticker
                    all_data.append(df_processed)
                
            except Exception as e:
                logger.error(f"✗ {ticker}: 处理失败 - {e}")
                self.stats['failed_files'] += 1
                continue
        
        # 创建ALL类别（包含所有数据）
        if create_all_category and len(all_data) > 0:
            all_df = pd.concat(all_data, ignore_index=True)
            
            # 按date和ticker排序
            all_df = all_df.sort_values(['date', 'ticker']).reset_index(drop=True)
            
            # 只保留date和log_returns列
            all_df_clean = all_df[['date', 'log_returns']].copy()
            
            output_all_dir = self.output_dir / 'ALL'
            output_all_dir.mkdir(parents=True, exist_ok=True)
            
            output_all_file = output_all_dir / 'all_stocks.csv'
            all_df_clean.to_csv(output_all_file, index=False)
            
            self.stats['by_gics']['ALL'] = len(all_data)
            
            logger.info(f"\n✓ 创建ALL类别: {len(all_df)} 行数据")
            logger.info(f"  文件: {output_all_file.relative_to(self.output_dir)}")
        
        # 打印统计信息
        self._print_statistics()
    
    def _process_single_file(self, df: pd.DataFrame, ticker: str) -> Optional[pd.DataFrame]:
        """
        处理单个CSV文件
        
        Parameters:
        -----------
        df : pd.DataFrame
            原始数据框
        ticker : str
            股票代码
            
        Returns:
        --------
        pd.DataFrame or None
            处理后的数据框，包含date和log_returns列
        """
        try:
            # 确保有必要的列
            required_cols = ['date', 'close']
            
            # 列名标准化（处理大小写）
            df.columns = df.columns.str.lower()
            
            if 'date' not in df.columns or 'close' not in df.columns:
                logger.warning(f"  {ticker}: 缺少'date'或'close'列")
                return None
            
            # 选择需要的列
            df_clean = df[['date', 'close']].copy()
            
            # 解析日期
            df_clean['date'] = pd.to_datetime(df_clean['date'])
            
            # 确保按日期排序
            df_clean = df_clean.sort_values('date').reset_index(drop=True)
            
            # 检查close列的数据类型并转换
            try:
                df_clean['close'] = pd.to_numeric(df_clean['close'], errors='coerce')
            except Exception as e:
                logger.warning(f"  {ticker}: 无法转换close列为数值 - {e}")
                return None
            
            # 移除任何NaN值
            df_clean = df_clean.dropna()
            
            if len(df_clean) < 2:
                logger.warning(f"  {ticker}: 有效数据少于2行，无法计算收益率")
                return None
            
            # 计算对数收益率: log(P_t / P_{t-1}) 这里乘100是为了数不要太小 percent log return
            df_clean['log_returns'] = np.log(
                df_clean['close'] / df_clean['close'].shift(1)
            ) * 100
            
            # 移除第一行（NaN log_returns）
            df_clean = df_clean.iloc[1:].reset_index(drop=True)
            
            # 只保留date和
            df_result = df_clean[['date', 'log_returns']].copy()
            
            return df_result
            
        except Exception as e:
            logger.error(f"  {ticker}: 处理异常 - {e}")
            return None
    
    def _print_statistics(self) -> None:
        """打印处理统计信息"""
        print(f"\n{'='*70}")
        print(f"{'处理统计':^70}")
        print(f"{'='*70}")
        print(f"\n【概览】")
        print(f"  总文件数:     {self.stats['total_files']}")
        print(f"  成功处理:     {self.stats['processed_files']}")
        print(f"  处理失败:     {self.stats['failed_files']}")
        print(f"  总行数:       {self.stats['total_rows']:,}")
        
        print(f"\n【按GICS分类统计】")
        for gics in sorted(self.stats['by_gics'].keys()):
            count = self.stats['by_gics'][gics]
            if gics == 'ALL':
                print(f"  {gics:25s}: {count:3d} 只股票")
            else:
                print(f"  {gics:25s}: {count:3d} 只股票")
        
        print(f"\n【输出目录结构】")
        self._print_directory_tree()
        print(f"{'='*70}\n")
    
    def _print_directory_tree(self, max_files_per_dir: int = 5) -> None:
        """打印输出目录树"""
        if not self.output_dir.exists():
            print(f"  输出目录不存在")
            return
        
        for category_dir in sorted(self.output_dir.iterdir()):
            if category_dir.is_dir():
                csv_files = list(category_dir.glob('*.csv'))
                print(f"  {category_dir.name}/")
                
                # 显示前max_files_per_dir个文件
                for csv_file in sorted(csv_files)[:max_files_per_dir]:
                    print(f"    ├── {csv_file.name}")
                
                if len(csv_files) > max_files_per_dir:
                    remaining = len(csv_files) - max_files_per_dir
                    print(f"    ├── ... ({remaining} 更多文件)")
                
                print(f"    └── 共 {len(csv_files)} 个文件")
    
    def get_statistics(self) -> Dict:
        """获取处理统计信息"""
        return self.stats.copy()
    
    @staticmethod
    def get_gics_categories() -> Dict[str, List[str]]:
        """获取GICS分类信息"""
        return GICS_MAPPING.copy()
    
    @staticmethod
    def get_ticker_to_gics_mapping() -> Dict[str, str]:
        """获取股票代码到GICS分类的映射"""
        mapping = {}
        for gics, tickers in GICS_MAPPING.items():
            for ticker in tickers:
                mapping[ticker.upper()] = gics
        return mapping