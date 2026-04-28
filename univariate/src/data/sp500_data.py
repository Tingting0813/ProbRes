# ./src/data/dataset_sp500.py

"""
S&P 500 GluonTS 数据集构建模块

功能：
1. 整合 SP500Preprocessor：若预处理数据不存在（或 regen=True），自动调用预处理器
2. 读取预处理后的 CSV 文件（由 SP500Preprocessor 生成）
3. 根据 config 中的 type/freq 字段选择对应 GICS 类别数据
4. 支持两种拆分模式：
   - 指定 train_ratio：按比例拆分，测试集采用滚动窗口策略
   - 未指定 train_ratio：将最后 context_length 步作为测试集（单窗口）
5. 返回 GluonTS ListDataset（self.train / self.test）

与 SP500Preprocessor 的协作关系：
  SP500Preprocessor.output_dir == SP500Dataset.processed_dir
  目录结构：
    <processed_dir>/
      ├── Information Technology/
      │   ├── AAPL_data.csv          ← 列: date, log_returns
      │   └── ...
      ├── Financials/
      │   └── ...
      └── ALL/
          └── all_stocks.csv
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List, Tuple

from omegaconf import DictConfig
from torch.utils.data import Dataset

from gluonts.dataset.common import ListDataset
from gluonts.dataset.field_names import FieldName

# 同目录下的预处理器
from .preprocess_sp500 import SP500Preprocessor

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# ── GICS 类型缩写映射 ──────────────────────────────────────────────────────────
GICS_TYPE_ALIAS: Dict[str, str] = {
    # 完整名称直接透传
    "Energy":                  "Energy",
    "Materials":               "Materials",
    "Industrials":             "Industrials",
    "Consumer Discretionary":  "Consumer Discretionary",
    "Consumer Staples":        "Consumer Staples",
    "Health Care":             "Health Care",
    "Financials":              "Financials",
    "Information Technology":  "Information Technology",
    "Communication Services":  "Communication Services",
    "Utilities":               "Utilities",
    "Real Estate":             "Real Estate",
    "ALL":                     "ALL",
    # 常用缩写
    "IT":  "Information Technology",
    "CS":  "Communication Services",
    "CD":  "Consumer Discretionary",
    "CST": "Consumer Staples",
    "HC":  "Health Care",
    "FIN": "Financials",
    "IND": "Industrials",
    "MAT": "Materials",
    "ENE": "Energy",
    "UTL": "Utilities",
    "RE":  "Real Estate",
}


class SP500Dataset(Dataset):
    """
    S&P 500 时间序列数据集，兼容 GluonTS 格式。

    内部流程
    --------
    1. 解析 config → 确定 GICS 类别 / 拆分模式 / 路径
    2. 检查预处理数据是否存在（或 regen=True）→ 按需调用 SP500Preprocessor
    3. 扫描对应 GICS 目录下的 CSV 文件
    4. 逐文件读取 log_returns，校验后缓存到 self.series
    5. 按拆分模式构建 self.train / self.test（GluonTS ListDataset）

    拆分模式
    --------
    模式 A — ratio（config 含 dataset.split.train_ratio）：
        每条时序按 train_ratio 拆分；
        测试集采用滚动窗口，步长 = prediction_length（与 SyntheticDataset 一致）。

    模式 B — context（config 不含 dataset.split 块）：
        每条时序最后 context_length 步留作测试集（单窗口）；
        测试集 target 为完整序列，GluonTS Evaluator 自动从末尾截取。

    Attributes
    ----------
    train : ListDataset
        GluonTS 训练集。
    test : ListDataset
        GluonTS 测试集。
    series : List[Dict]
        原始时序记录列表，每条含 ticker / target / start。
    """

    def __init__(
        self,
        config: DictConfig,
        raw_dir:       Path = Path("./src/dataset/individual_shocks_5yr"),
        processed_dir: Path = Path("./src/dataset/sp500_processed"),
    ) -> None:
        """
        Parameters
        ----------
        config : DictConfig
            完整配置对象，关键字段示例：

            dataset:
              name: "sp500"
              freq: "B"
              type: "IT"
              seed: 1
              regen: False          # True → 强制重新预处理
              split:                # 可选块
                train_ratio: 0.9

            mean_model:
              context_length: 72
              prediction_length: 12

        raw_dir : Path
            原始 CSV 目录（*_data.csv），传给 SP500Preprocessor.input_dir。
        processed_dir : Path
            预处理输出根目录，同时作为本类的数据读取根目录。
        """
        self.raw_dir       = Path(raw_dir)
        self.processed_dir = Path(processed_dir)

        # ── 1. 读取通用配置 ──────────────────────────────────────────
        self._load_common_config(config)

        # ── 2. 按需预处理 ────────────────────────────────────────────
        self._maybe_preprocess()

        # ── 3. 扫描 CSV 文件 ─────────────────────────────────────────
        self.csv_files: List[Path] = self._scan_csv_files()

        # ── 4. 读取所有时序 ───────────────────────────────────────────
        self.series: List[Dict] = self._load_all_series()

        # ── 5. 构建 GluonTS 数据集 ────────────────────────────────────
        self._build_gluonts_datasets()

    # ══════════════════════════════════════════════════════════════════
    # 1. 配置加载
    # ══════════════════════════════════════════════════════════════════

    def _load_common_config(self, config: DictConfig) -> None:
        """解析并缓存所有需要的配置字段。"""
        ds = config.dataset

        self.dataset_name      = ds.name
        self.freq              = ds.get("freq", "B")
        self.seed              = ds.get("seed", 42)
        self.regen             = ds.get("regen", False)
        self.prediction_length = config.mean_model.prediction_length
        self.context_length    = config.mean_model.context_length

        np.random.seed(self.seed)

        # ── 拆分模式 ──────────────────────────────────────────────────
        split_cfg        = ds.get("split", None)
        self.train_ratio = None
        if split_cfg is not None:
            self.train_ratio = split_cfg.get("train_ratio", None)

        if self.train_ratio is not None:
            if not (0.0 < self.train_ratio < 1.0):
                raise ValueError(
                    f"train_ratio 必须在 (0,1) 之间，当前值: {self.train_ratio}"
                )
            self.split_mode = "ratio"
        else:
            self.split_mode = "context"

        # ── GICS 类别 ─────────────────────────────────────────────────
        gics_key = ds.get("type", "ALL")
        self.gics_name = GICS_TYPE_ALIAS.get(gics_key)
        if self.gics_name is None:
            raise ValueError(
                f"未知的 type='{gics_key}'。\n"
                f"支持的取值: {sorted(GICS_TYPE_ALIAS.keys())}"
            )

        # ── 打印配置摘要 ──────────────────────────────────────────────
        print(f"\n{'='*70}")
        print(f"{'加载 SP500 数据集配置':^70}")
        print(f"{'='*70}")
        print(f"  数据集名称       : {self.dataset_name}")
        print(f"  GICS 类别        : {gics_key} → {self.gics_name}")
        print(f"  时间频率         : {self.freq}")
        print(f"  随机种子         : {self.seed}")
        print(f"  强制重新预处理   : {self.regen}")
        print(f"  拆分模式         : {self.split_mode}", end="")
        if self.split_mode == "ratio":
            print(
                f"  (train_ratio={self.train_ratio}, "
                f"{self.train_ratio*100:.0f}% / "
                f"{(1-self.train_ratio)*100:.0f}%)"
            )
        else:
            print(f"  (context_length={self.context_length})")
        print(f"  Prediction Length: {self.prediction_length}")
        print(f"  Context Length   : {self.context_length}")

    # ══════════════════════════════════════════════════════════════════
    # 2. 按需预处理（整合 SP500Preprocessor）
    # ══════════════════════════════════════════════════════════════════

    def _maybe_preprocess(self) -> None:
        """
        检查预处理数据是否已存在，按需调用 SP500Preprocessor。

        触发预处理的条件（任一满足）：
          - self.regen == True（强制重新生成）
          - 对应 GICS 类别目录不存在
          - 对应 GICS 类别目录存在但为空

        与 SyntheticDataset 的 regen 逻辑保持一致。
        """
        category_dir = self.processed_dir / self.gics_name

        # 判断是否需要（重新）预处理
        need_preprocess = self.regen

        if not need_preprocess:
            if not category_dir.exists():
                logger.info(
                    f"预处理目录不存在: {category_dir}，将自动运行预处理器。"
                )
                need_preprocess = True
            else:
                # 目录存在，但检查是否为空
                existing_files = (
                    list(category_dir.glob("*_data.csv"))
                    if self.gics_name != "ALL"
                    else [category_dir / "all_stocks.csv"]
                )
                valid_files = [f for f in existing_files if f.exists()]
                if len(valid_files) == 0:
                    logger.info(
                        f"预处理目录为空: {category_dir}，将自动运行预处理器。"
                    )
                    need_preprocess = True

        if need_preprocess:
            logger.info("=" * 60)
            logger.info("启动 SP500Preprocessor 进行数据预处理...")
            logger.info(f"  原始数据目录  : {self.raw_dir}")
            logger.info(f"  预处理输出目录: {self.processed_dir}")
            logger.info("=" * 60)

            preprocessor = SP500Preprocessor(
                input_dir=self.raw_dir,
                output_dir=self.processed_dir,
            )
            preprocessor.preprocess_all(create_all_category=True)

            logger.info("✓ 预处理完成。")
        else:
            logger.info(
                f"✓ 预处理数据已存在（regen=False），跳过预处理: {category_dir}"
            )

    # ══════════════════════════════════════════════════════════════════
    # 3. 文件扫描
    # ══════════════════════════════════════════════════════════════════

    def _scan_csv_files(self) -> List[Path]:
        """
        扫描对应 GICS 类别目录下的所有 CSV 文件。

        Returns
        -------
        List[Path]
            按文件名排序的 CSV 路径列表。
        """
        category_dir = self.processed_dir / self.gics_name

        if not category_dir.exists():
            # 预处理后仍不存在，说明该类别确实没有数据
            raise FileNotFoundError(
                f"预处理后仍找不到目录: {category_dir}\n"
                f"请检查原始数据中是否包含 '{self.gics_name}' 类别的股票。"
            )

        if self.gics_name == "ALL":
            csv_files = [category_dir / "all_stocks.csv"]
            if not csv_files[0].exists():
                raise FileNotFoundError(
                    f"找不到 ALL 合并文件: {csv_files[0]}"
                )
        else:
            csv_files = sorted(category_dir.glob("*_data.csv"))

        if len(csv_files) == 0:
            raise FileNotFoundError(
                f"在 {category_dir} 下未找到任何 CSV 文件。"
            )

        logger.info(
            f"✓ 扫描到 {len(csv_files)} 个 CSV 文件 → {category_dir}"
        )
        return csv_files

    # ══════════════════════════════════════════════════════════════════
    # 4. 数据读取
    # ══════════════════════════════════════════════════════════════════

    def _load_all_series(self) -> List[Dict]:
        """
        读取所有 CSV，返回时序字典列表。

        每个字典包含：
            ticker : str
            target : np.ndarray (float32)   ← log_returns
            start  : pd.Timestamp           ← 第一个交易日
        """
        series  = []
        skipped = 0

        for csv_file in self.csv_files:
            ticker = csv_file.stem.replace("_data", "")
            record = self._load_single_csv(csv_file, ticker)
            if record is None:
                skipped += 1
                continue
            series.append(record)

        if len(series) == 0:
            raise RuntimeError(
                "所有时序均被跳过，无法构建数据集。请检查预处理结果。"
            )

        logger.info(
            f"✓ 成功读取 {len(series)} 条时序，跳过 {skipped} 条"
        )
        return series

    def _load_single_csv(
        self, csv_file: Path, ticker: str
    ) -> Optional[Dict]:
        """
        读取并校验单个 CSV 文件（SP500Preprocessor 输出格式）。

        期望列：date, log_returns

        Returns
        -------
        dict or None
        """
        try:
            df = pd.read_csv(csv_file)
            df.columns = df.columns.str.lower().str.strip()

            if "date" not in df.columns or "log_returns" not in df.columns:
                logger.warning(
                    f"  {ticker}: 缺少 'date' 或 'log_returns' 列，跳过。"
                )
                return None

            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").reset_index(drop=True)
            df["log_returns"] = pd.to_numeric(
                df["log_returns"], errors="coerce"
            )
            df = df.dropna(subset=["log_returns"])

            # 最短长度校验
            min_len = self.context_length + self.prediction_length
            if len(df) < min_len:
                logger.warning(
                    f"  {ticker}: 有效行数 {len(df)} < "
                    f"context({self.context_length}) + "
                    f"pred({self.prediction_length}) = {min_len}，跳过。"
                )
                return None

            return {
                "ticker": ticker,
                "target": df["log_returns"].values.astype(np.float32),
                "start":  df["date"].iloc[0],
            }

        except Exception as e:
            logger.error(f"  {ticker}: 读取失败 - {e}")
            return None

    # ══════════════════════════════════════════════════════════════════
    # 5. GluonTS 数据集构建
    # ══════════════════════════════════════════════════════════════════

    def _build_gluonts_datasets(self) -> None:
        """根据拆分模式分发到对应的构建方法。"""
        if self.split_mode == "ratio":
            self._build_by_ratio()
        else:
            self._build_by_context()

    # ── 模式 A：按比例拆分 + 滚动窗口 ────────────────────────────────

    def _build_by_ratio(self) -> None:
        """
        按 train_ratio 拆分，测试集采用滚动窗口策略。

        滚动规则（与 SyntheticDataset._build_gluonts_datasets 一致）：
            n_windows = n_test // prediction_length
            window i  → target[ : n_train + (i+1)*prediction_length ]
        """
        train_entries: List[Dict] = []
        test_entries:  List[Dict] = []
        total_windows = 0

        for record in self.series:
            ticker = record["ticker"]
            target = record["target"]
            start  = record["start"]

            n_total = len(target)
            n_train = int(np.floor(n_total * self.train_ratio))
            n_test  = n_total - n_train

            if n_test < self.prediction_length:
                logger.warning(
                    f"  {ticker}: 测试区 {n_test} < "
                    f"prediction_length {self.prediction_length}，跳过。"
                )
                continue

            start_period = self._to_period(start)

            # 训练集（单条）
            train_entries.append({
                FieldName.TARGET:          target[:n_train],
                FieldName.START:           start_period,
                FieldName.FEAT_STATIC_CAT: np.array([0], dtype=np.int32),
                FieldName.ITEM_ID:         f"{ticker}_train",
            })

            # 测试集（滚动窗口）
            n_windows      = n_test // self.prediction_length
            total_windows += n_windows
            for i in range(n_windows):
                end_idx = n_train + (i + 1) * self.prediction_length
                test_entries.append({
                    FieldName.TARGET:          target[:end_idx],
                    FieldName.START:           start_period,
                    FieldName.FEAT_STATIC_CAT: np.array([0], dtype=np.int32),
                    FieldName.ITEM_ID:         f"{ticker}_w{i}",
                })

        if len(train_entries) == 0:
            raise RuntimeError(
                "ratio 模式下所有时序均被跳过，无法构建数据集。"
            )

        self.train = ListDataset(train_entries, freq=self.freq)
        self.test  = ListDataset(test_entries,  freq=self.freq)

        self._print_summary(
            mode="ratio",
            n_series=len(train_entries),
            total_windows=total_windows,
        )

    # ── 模式 B：context_length 单窗口 ─────────────────────────────────

    def _build_by_context(self) -> None:
        """
        将每条时序最后 context_length 步留作测试集（单窗口）。

        测试集 target 为完整序列；
        GluonTS Evaluator 会从末尾截取 prediction_length 步进行评估，
        并用末尾 context_length 步作为输入上下文。
        """
        train_entries: List[Dict] = []
        test_entries:  List[Dict] = []

        for record in self.series:
            ticker    = record["ticker"]
            target    = record["target"]
            start     = record["start"]

            n_total   = len(target)
            split_idx = n_total - self.context_length

            if split_idx < 1:
                logger.warning(
                    f"  {ticker}: 序列长度 {n_total} ≤ "
                    f"context_length {self.context_length}，跳过。"
                )
                continue

            start_period = self._to_period(start)

            # 训练集（不含最后 context_length 步）
            train_entries.append({
                FieldName.TARGET:          target[:split_idx],
                FieldName.START:           start_period,
                FieldName.FEAT_STATIC_CAT: np.array([0], dtype=np.int32),
                FieldName.ITEM_ID:         f"{ticker}_train",
            })

            # 测试集（完整序列，Evaluator 自动截断）
            test_entries.append({
                FieldName.TARGET:          target,
                FieldName.START:           start_period,
                FieldName.FEAT_STATIC_CAT: np.array([0], dtype=np.int32),
                FieldName.ITEM_ID:         f"{ticker}_test",
            })

        if len(train_entries) == 0:
            raise RuntimeError(
                "context 模式下所有时序均被跳过，无法构建数据集。"
            )

        self.train = ListDataset(train_entries, freq=self.freq)
        self.test  = ListDataset(test_entries,  freq=self.freq)

        self._print_summary(
            mode="context",
            n_series=len(train_entries),
            total_windows=len(test_entries),
        )

    # ══════════════════════════════════════════════════════════════════
    # 工具方法
    # ══════════════════════════════════════════════════════════════════

    def _to_period(self, ts: pd.Timestamp) -> pd.Period:
        """
        将 Timestamp 转为 GluonTS 所需的 pd.Period。

        单字符 freq 转大写；'B' 直接透传。
        """
        freq_upper = self.freq.upper() if len(self.freq) == 1 else self.freq
        return pd.Period(ts, freq=freq_upper)

    def _print_summary(
        self,
        mode: str,
        n_series: int,
        total_windows: int,
    ) -> None:
        """打印数据集构建摘要。"""
        train_list = list(self.train)
        test_list  = list(self.test)

        train_lens = [len(e[FieldName.TARGET]) for e in train_list]
        test_lens  = [len(e[FieldName.TARGET]) for e in test_list]

        print(f"\n{'='*70}")
        print(f"{'GluonTS SP500 数据集摘要':^70}")
        print(f"{'='*70}")
        print(f"  拆分模式         : {mode}")
        print(f"  GICS 类别        : {self.gics_name}")
        print(f"  频率 (freq)      : {self.freq}")
        print(f"  时序数量         : {n_series}")
        print(f"  训练集条目数     : {len(train_list)}")
        print(f"  测试集条目数     : {len(test_list)}  (总窗口 {total_windows})")
        print(
            f"  训练集目标长度   : min={min(train_lens)}, "
            f"max={max(train_lens)}, mean={np.mean(train_lens):.1f}"
        )
        print(
            f"  测试集目标长度   : min={min(test_lens)}, "
            f"max={max(test_lens)}, mean={np.mean(test_lens):.1f}"
        )
        print(f"  首条时序 start   : {train_list[0][FieldName.START]}")
        print(f"{'='*70}\n")

    # ══════════════════════════════════════════════════════════════════
    # Dataset 协议
    # ══════════════════════════════════════════════════════════════════

    def __len__(self) -> int:
        """返回时序条数（原始，不含窗口展开）。"""
        return len(self.series)

    def __getitem__(self, idx: int) -> Dict:
        """
        返回第 idx 条原始时序记录。

        Returns
        -------
        dict  →  keys: ticker, target (np.ndarray), start (pd.Timestamp)
        """
        return self.series[idx]

    # ══════════════════════════════════════════════════════════════════
    # 统计 & 展示
    # ══════════════════════════════════════════════════════════════════

    def get_statistics(self) -> Dict[str, float]:
        """计算所有时序合并后的统计量。"""
        all_values = np.concatenate(
            [rec["target"] for rec in self.series]
        )
        mu  = np.mean(all_values)
        std = np.std(all_values)

        return {
            "mean_return": float(mu),
            "std_return":  float(std),
            "min_return":  float(np.min(all_values)),
            "max_return":  float(np.max(all_values)),
            "skewness":    float(np.mean(((all_values - mu) / std) ** 3)),
            "kurtosis":    float(np.mean(((all_values - mu) / std) ** 4) - 3),
        }

    def print_dataset_info(self) -> None:
        """打印数据集详细信息。"""
        print(f"\n{'='*70}")
        print(f"{'SP500Dataset 信息':^70}")
        print(f"{'='*70}")

        print(f"\n【基本信息】")
        print(f"  数据集名称       : {self.dataset_name}")
        print(f"  GICS 类别        : {self.gics_name}")
        print(f"  时间频率         : {self.freq}")
        print(f"  随机种子         : {self.seed}")
        print(f"  原始数据目录     : {self.raw_dir}")
        print(f"  预处理输出目录   : {self.processed_dir}")

        print(f"\n【拆分配置】")
        print(f"  拆分模式         : {self.split_mode}")
        if self.split_mode == "ratio":
            print(
                f"  Train / Test     : "
                f"{self.train_ratio*100:.0f}% / "
                f"{(1-self.train_ratio)*100:.0f}%"
            )
        else:
            print(f"  测试窗口长度     : {self.context_length} 步")

        print(f"\n【数据集规模】")
        print(f"  时序数量         : {len(self)}")
        print(f"  训练集条目数     : {len(list(self.train))}")
        print(f"  测试集条目数     : {len(list(self.test))}")

        print(f"\n【GluonTS 配置】")
        print(f"  Prediction Length: {self.prediction_length}")
        print(f"  Context Length   : {self.context_length}")
        print(f"  频率             : {self.freq}")

        print(f"\n【统计信息（全部时序合并）】")
        for key, value in self.get_statistics().items():
            print(f"  {key:20s}: {value:.6f}")

        print(f"{'='*70}\n")