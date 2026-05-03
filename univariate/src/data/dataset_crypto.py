# ./src/data/dataset_crypto.py

"""
Crypto GluonTS 数据集构建模块

功能：
1. 整合 CryptoPreprocessor：若预处理数据不存在（或 regen=True），自动调用预处理器
2. 读取预处理后的 CSV 文件（由 CryptoPreprocessor 生成）
3. 根据 config 中的 type 字段选择对应类别数据
4. 支持两种拆分模式：
   - 指定 train_ratio：按比例拆分，测试集采用滚动窗口策略
   - 未指定 train_ratio：将最后 context_length 步作为测试集（单窗口）
5. 返回 GluonTS ListDataset（self.train / self.test）

目录结构（由 CryptoPreprocessor 生成）：
  <processed_dir>/
    ├── Layer1/
    │   ├── BTC_data.csv      ← 列: date, log_returns
    │   └── ...
    ├── DeFi/
    │   └── ...
    ├── Infrastructure/
    │   └── ...
    ├── Meme/
    │   └── ...
    ├── Exchange/
    │   └── ...
    └── ALL/
        ├── BTC_data.csv
        └── ...
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List

from omegaconf import DictConfig
from torch.utils.data import Dataset

from gluonts.dataset.common import ListDataset
from gluonts.dataset.field_names import FieldName

from .preprocess_crypto import CryptoPreprocessor

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# ── 类别别名映射 ───────────────────────────────────────────────────────────────
CATEGORY_ALIAS: Dict[str, str] = {
    "Layer1":         "Layer1",
    "DeFi":           "DeFi",
    "Infrastructure": "Infrastructure",
    "Meme":           "Meme",
    "Exchange":       "Exchange",
    "ALL":            "ALL",
    # 常用缩写
    "L1":   "Layer1",
    "DEFI": "DeFi",
    "INFRA": "Infrastructure",
    "MEME": "Meme",
    "EX":   "Exchange",
}


class CryptoDataset(Dataset):
    """
    Crypto 1h 时间序列数据集，兼容 GluonTS 格式。

    与 SP500Dataset 结构完全一致，差异仅在于：
    - 数据来源：Binance 1h K线（由 CryptoPreprocessor 拉取）
    - 类别体系：Layer1 / DeFi / Infrastructure / Meme / Exchange / ALL
    - 默认 freq：'h'（小时）

    config 示例
    -----------
    dataset:
      name: "crypto"
      freq: "h"
      type: "Layer1"      # 或 ALL / DeFi / L1 等
      seed: 42
      regen: False
      split:              # 可选
        train_ratio: 0.9

    mean_model:
      context_length: 168
      prediction_length: 24
    """

    def __init__(
        self,
        config: DictConfig,
        processed_dir: Path = Path("./src/dataset/crypto_processed"),
    ) -> None:
        self.processed_dir = Path(processed_dir)

        self._load_common_config(config)
        self._maybe_preprocess()

        self.csv_files: List[Path] = self._scan_csv_files()
        self.series:    List[Dict] = self._load_all_series()

        self._build_gluonts_datasets()

    # ══════════════════════════════════════════════════════════════════
    # 1. 配置加载
    # ══════════════════════════════════════════════════════════════════

    def _load_common_config(self, config: DictConfig) -> None:
        ds = config.dataset

        self.dataset_name      = ds.name
        self.freq              = ds.get("freq", "h")
        self.seed              = ds.get("seed", 42)
        self.regen             = ds.get("regen", False)
        self.n_candles         = ds.get("n_candles", 5000)
        self.prediction_length = config.mean_model.prediction_length
        self.context_length    = config.mean_model.context_length

        np.random.seed(self.seed)

        # 拆分模式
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

        # 类别
        cat_key = ds.get("type", "ALL")
        self.category_name = CATEGORY_ALIAS.get(cat_key)
        if self.category_name is None:
            raise ValueError(
                f"未知的 type='{cat_key}'。\n"
                f"支持的取值: {sorted(CATEGORY_ALIAS.keys())}"
            )

        print(f"\n{'='*70}")
        print(f"{'加载 Crypto 数据集配置':^70}")
        print(f"{'='*70}")
        print(f"  数据集名称       : {self.dataset_name}")
        print(f"  类别             : {cat_key} → {self.category_name}")
        print(f"  时间频率         : {self.freq}")
        print(f"  随机种子         : {self.seed}")
        print(f"  强制重新预处理   : {self.regen}")
        print(f"  K线数量          : {self.n_candles}")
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
    # 2. 按需预处理
    # ══════════════════════════════════════════════════════════════════

    def _maybe_preprocess(self) -> None:
        category_dir  = self.processed_dir / self.category_name
        need_preprocess = self.regen

        if not need_preprocess:
            if not category_dir.exists():
                logger.info(f"预处理目录不存在: {category_dir}，将自动运行预处理器。")
                need_preprocess = True
            else:
                existing_files = list(category_dir.glob("*_data.csv"))
                if len(existing_files) == 0:
                    logger.info(f"预处理目录为空: {category_dir}，将自动运行预处理器。")
                    need_preprocess = True

        if need_preprocess:
            logger.info("=" * 60)
            logger.info("启动 CryptoPreprocessor 进行数据预处理...")
            logger.info(f"  预处理输出目录: {self.processed_dir}")
            logger.info("=" * 60)

            preprocessor = CryptoPreprocessor(
                output_dir=self.processed_dir,
                n_candles=self.n_candles,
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
        category_dir = self.processed_dir / self.category_name

        if not category_dir.exists():
            raise FileNotFoundError(
                f"预处理后仍找不到目录: {category_dir}\n"
                f"请检查 CryptoPreprocessor 是否成功运行。"
            )

        csv_files = sorted(category_dir.glob("*_data.csv"))

        if len(csv_files) == 0:
            raise FileNotFoundError(
                f"在 {category_dir} 下未找到任何 CSV 文件。"
            )

        logger.info(f"✓ 扫描到 {len(csv_files)} 个 CSV 文件 → {category_dir}")
        return csv_files

    # ══════════════════════════════════════════════════════════════════
    # 4. 数据读取
    # ══════════════════════════════════════════════════════════════════

    def _load_all_series(self) -> List[Dict]:
        series  = []
        skipped = 0

        for csv_file in self.csv_files:
            symbol = csv_file.stem.replace("_data", "")
            record = self._load_single_csv(csv_file, symbol)
            if record is None:
                skipped += 1
                continue
            series.append(record)

        if len(series) == 0:
            raise RuntimeError("所有时序均被跳过，无法构建数据集。请检查预处理结果。")

        logger.info(f"✓ 成功读取 {len(series)} 条时序，跳过 {skipped} 条")
        return series

    def _load_single_csv(self, csv_file: Path, symbol: str) -> Optional[Dict]:
        try:
            df = pd.read_csv(csv_file)
            df.columns = df.columns.str.lower().str.strip()

            if "date" not in df.columns or "log_returns" not in df.columns:
                logger.warning(f"  {symbol}: 缺少 'date' 或 'log_returns' 列，跳过。")
                return None

            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").reset_index(drop=True)
            df["log_returns"] = pd.to_numeric(df["log_returns"], errors="coerce")
            df = df.dropna(subset=["log_returns"])

            min_len = self.context_length + self.prediction_length
            if len(df) < min_len:
                logger.warning(
                    f"  {symbol}: 有效行数 {len(df)} < "
                    f"context({self.context_length}) + "
                    f"pred({self.prediction_length}) = {min_len}，跳过。"
                )
                return None

            return {
                "symbol": symbol,
                "target": df["log_returns"].values.astype(np.float32),
                "start":  df["date"].iloc[0],
            }

        except Exception as e:
            logger.error(f"  {symbol}: 读取失败 - {e}")
            return None

    # ══════════════════════════════════════════════════════════════════
    # 5. GluonTS 数据集构建
    # ══════════════════════════════════════════════════════════════════

    def _build_gluonts_datasets(self) -> None:
        if self.split_mode == "ratio":
            self._build_by_ratio()
        else:
            self._build_by_context()

    def _build_by_ratio(self) -> None:
        train_entries: List[Dict] = []
        test_entries:  List[Dict] = []
        total_windows = 0

        for record in self.series:
            symbol = record["symbol"]
            target = record["target"]
            start  = record["start"]

            n_total = len(target)
            n_train = int(np.floor(n_total * self.train_ratio))
            n_test  = n_total - n_train

            if n_test < self.prediction_length:
                logger.warning(
                    f"  {symbol}: 测试区 {n_test} < "
                    f"prediction_length {self.prediction_length}，跳过。"
                )
                continue

            start_period = self._to_period(start)

            train_entries.append({
                FieldName.TARGET:          target[:n_train],
                FieldName.START:           start_period,
                FieldName.FEAT_STATIC_CAT: np.array([0], dtype=np.int32),
                FieldName.ITEM_ID:         f"{symbol}_train",
            })

            n_windows      = n_test // self.prediction_length
            total_windows += n_windows
            for i in range(n_windows):
                end_idx = n_train + (i + 1) * self.prediction_length
                test_entries.append({
                    FieldName.TARGET:          target[:end_idx],
                    FieldName.START:           start_period,
                    FieldName.FEAT_STATIC_CAT: np.array([0], dtype=np.int32),
                    FieldName.ITEM_ID:         f"{symbol}_w{i}",
                })

        if len(train_entries) == 0:
            raise RuntimeError("ratio 模式下所有时序均被跳过，无法构建数据集。")

        self.train = ListDataset(train_entries, freq=self.freq)
        self.test  = ListDataset(test_entries,  freq=self.freq)
        self._print_summary(mode="ratio", n_series=len(train_entries), total_windows=total_windows)

    def _build_by_context(self) -> None:
        train_entries: List[Dict] = []
        test_entries:  List[Dict] = []

        for record in self.series:
            symbol    = record["symbol"]
            target    = record["target"]
            start     = record["start"]

            n_total   = len(target)
            split_idx = n_total - self.context_length

            if split_idx < 1:
                logger.warning(
                    f"  {symbol}: 序列长度 {n_total} ≤ "
                    f"context_length {self.context_length}，跳过。"
                )
                continue

            start_period = self._to_period(start)

            train_entries.append({
                FieldName.TARGET:          target[:split_idx],
                FieldName.START:           start_period,
                FieldName.FEAT_STATIC_CAT: np.array([0], dtype=np.int32),
                FieldName.ITEM_ID:         f"{symbol}_train",
            })

            test_entries.append({
                FieldName.TARGET:          target,
                FieldName.START:           start_period,
                FieldName.FEAT_STATIC_CAT: np.array([0], dtype=np.int32),
                FieldName.ITEM_ID:         f"{symbol}_test",
            })

        if len(train_entries) == 0:
            raise RuntimeError("context 模式下所有时序均被跳过，无法构建数据集。")

        self.train = ListDataset(train_entries, freq=self.freq)
        self.test  = ListDataset(test_entries,  freq=self.freq)
        self._print_summary(mode="context", n_series=len(train_entries), total_windows=len(test_entries))

    # ══════════════════════════════════════════════════════════════════
    # 工具方法
    # ══════════════════════════════════════════════════════════════════

    def _to_period(self, ts: pd.Timestamp) -> pd.Period:
        freq_upper = self.freq.upper() if len(self.freq) == 1 else self.freq
        return pd.Period(ts, freq=freq_upper)

    def _print_summary(self, mode: str, n_series: int, total_windows: int) -> None:
        train_list = list(self.train)
        test_list  = list(self.test)

        train_lens = [len(e[FieldName.TARGET]) for e in train_list]
        test_lens  = [len(e[FieldName.TARGET]) for e in test_list]

        print(f"\n{'='*70}")
        print(f"{'GluonTS Crypto 数据集摘要':^70}")
        print(f"{'='*70}")
        print(f"  拆分模式         : {mode}")
        print(f"  类别             : {self.category_name}")
        # ./src/data/dataset_crypto.py

"""
Crypto GluonTS 数据集构建模块

功能：
1. 整合 CryptoPreprocessor：若预处理数据不存在（或 regen=True），自动调用预处理器
2. 读取预处理后的 CSV 文件（由 CryptoPreprocessor 生成）
3. 根据 config 中的 type 字段选择对应类别数据
4. 支持两种拆分模式：
   - 指定 train_ratio：按比例拆分，测试集采用滚动窗口策略
   - 未指定 train_ratio：将最后 context_length 步作为测试集（单窗口）
5. 返回 GluonTS ListDataset（self.train / self.test）

目录结构（由 CryptoPreprocessor 生成）：
  <processed_dir>/
    ├── Layer1/
    │   ├── BTC_data.csv      ← 列: date, log_returns
    │   └── ...
    ├── DeFi/
    │   └── ...
    ├── Infrastructure/
    │   └── ...
    ├── Meme/
    │   └── ...
    ├── Exchange/
    │   └── ...
    └── ALL/
        ├── BTC_data.csv
        └── ...
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List

from omegaconf import DictConfig
from torch.utils.data import Dataset

from gluonts.dataset.common import ListDataset
from gluonts.dataset.field_names import FieldName

from .preprocess_crypto import CryptoPreprocessor

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# ── 类别别名映射 ───────────────────────────────────────────────────────────────
CATEGORY_ALIAS: Dict[str, str] = {
    "Layer1":         "Layer1",
    "DeFi":           "DeFi",
    "Infrastructure": "Infrastructure",
    "Meme":           "Meme",
    "Exchange":       "Exchange",
    "ALL":            "ALL",
    # 常用缩写
    "L1":   "Layer1",
    "DEFI": "DeFi",
    "INFRA": "Infrastructure",
    "MEME": "Meme",
    "EX":   "Exchange",
}


class CryptoDataset(Dataset):
    """
    Crypto 1h 时间序列数据集，兼容 GluonTS 格式。

    与 SP500Dataset 结构完全一致，差异仅在于：
    - 数据来源：Binance 1h K线（由 CryptoPreprocessor 拉取）
    - 类别体系：Layer1 / DeFi / Infrastructure / Meme / Exchange / ALL
    - 默认 freq：'h'（小时）

    config 示例
    -----------
    dataset:
      name: "crypto"
      freq: "h"
      type: "Layer1"      # 或 ALL / DeFi / L1 等
      seed: 42
      regen: False
      split:              # 可选
        train_ratio: 0.9

    mean_model:
      context_length: 168
      prediction_length: 24
    """

    def __init__(
        self,
        config: DictConfig,
        processed_dir: Path = Path("./src/dataset/crypto_processed"),
    ) -> None:
        self.processed_dir = Path(processed_dir)

        self._load_common_config(config)
        self._maybe_preprocess()

        self.csv_files: List[Path] = self._scan_csv_files()
        self.series:    List[Dict] = self._load_all_series()

        self._build_gluonts_datasets()

    # ══════════════════════════════════════════════════════════════════
    # 1. 配置加载
    # ══════════════════════════════════════════════════════════════════

    def _load_common_config(self, config: DictConfig) -> None:
        ds = config.dataset

        self.dataset_name      = ds.name
        self.freq              = ds.get("freq", "h")
        self.seed              = ds.get("seed", 42)
        self.regen             = ds.get("regen", False)
        self.n_candles         = ds.get("n_candles", 5000)
        self.prediction_length = config.mean_model.prediction_length
        self.context_length    = config.mean_model.context_length

        np.random.seed(self.seed)

        # 拆分模式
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

        # 类别
        cat_key = ds.get("type", "ALL")
        self.category_name = CATEGORY_ALIAS.get(cat_key)
        if self.category_name is None:
            raise ValueError(
                f"未知的 type='{cat_key}'。\n"
                f"支持的取值: {sorted(CATEGORY_ALIAS.keys())}"
            )

        print(f"\n{'='*70}")
        print(f"{'加载 Crypto 数据集配置':^70}")
        print(f"{'='*70}")
        print(f"  数据集名称       : {self.dataset_name}")
        print(f"  类别             : {cat_key} → {self.category_name}")
        print(f"  时间频率         : {self.freq}")
        print(f"  随机种子         : {self.seed}")
        print(f"  强制重新预处理   : {self.regen}")
        print(f"  K线数量          : {self.n_candles}")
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
    # 2. 按需预处理
    # ══════════════════════════════════════════════════════════════════

    def _maybe_preprocess(self) -> None:
        category_dir  = self.processed_dir / self.category_name
        need_preprocess = self.regen

        if not need_preprocess:
            if not category_dir.exists():
                logger.info(f"预处理目录不存在: {category_dir}，将自动运行预处理器。")
                need_preprocess = True
            else:
                existing_files = list(category_dir.glob("*_data.csv"))
                if len(existing_files) == 0:
                    logger.info(f"预处理目录为空: {category_dir}，将自动运行预处理器。")
                    need_preprocess = True

        if need_preprocess:
            logger.info("=" * 60)
            logger.info("启动 CryptoPreprocessor 进行数据预处理...")
            logger.info(f"  预处理输出目录: {self.processed_dir}")
            logger.info("=" * 60)

            preprocessor = CryptoPreprocessor(
                output_dir=self.processed_dir,
                n_candles=self.n_candles,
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
        category_dir = self.processed_dir / self.category_name

        if not category_dir.exists():
            raise FileNotFoundError(
                f"预处理后仍找不到目录: {category_dir}\n"
                f"请检查 CryptoPreprocessor 是否成功运行。"
            )

        csv_files = sorted(category_dir.glob("*_data.csv"))

        if len(csv_files) == 0:
            raise FileNotFoundError(
                f"在 {category_dir} 下未找到任何 CSV 文件。"
            )

        logger.info(f"✓ 扫描到 {len(csv_files)} 个 CSV 文件 → {category_dir}")
        return csv_files

    # ══════════════════════════════════════════════════════════════════
    # 4. 数据读取
    # ══════════════════════════════════════════════════════════════════

    def _load_all_series(self) -> List[Dict]:
        series  = []
        skipped = 0

        for csv_file in self.csv_files:
            symbol = csv_file.stem.replace("_data", "")
            record = self._load_single_csv(csv_file, symbol)
            if record is None:
                skipped += 1
                continue
            series.append(record)

        if len(series) == 0:
            raise RuntimeError("所有时序均被跳过，无法构建数据集。请检查预处理结果。")

        logger.info(f"✓ 成功读取 {len(series)} 条时序，跳过 {skipped} 条")
        return series

    def _load_single_csv(self, csv_file: Path, symbol: str) -> Optional[Dict]:
        try:
            df = pd.read_csv(csv_file)
            df.columns = df.columns.str.lower().str.strip()

            if "date" not in df.columns or "log_returns" not in df.columns:
                logger.warning(f"  {symbol}: 缺少 'date' 或 'log_returns' 列，跳过。")
                return None

            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").reset_index(drop=True)
            df["log_returns"] = pd.to_numeric(df["log_returns"], errors="coerce")
            df = df.dropna(subset=["log_returns"])

            min_len = self.context_length + self.prediction_length
            if len(df) < min_len:
                logger.warning(
                    f"  {symbol}: 有效行数 {len(df)} < "
                    f"context({self.context_length}) + "
                    f"pred({self.prediction_length}) = {min_len}，跳过。"
                )
                return None

            return {
                "symbol": symbol,
                "target": df["log_returns"].values.astype(np.float32),
                "start":  df["date"].iloc[0],
            }

        except Exception as e:
            logger.error(f"  {symbol}: 读取失败 - {e}")
            return None

    # ══════════════════════════════════════════════════════════════════
    # 5. GluonTS 数据集构建
    # ══════════════════════════════════════════════════════════════════

    def _build_gluonts_datasets(self) -> None:
        if self.split_mode == "ratio":
            self._build_by_ratio()
        else:
            self._build_by_context()

    def _build_by_ratio(self) -> None:
        train_entries: List[Dict] = []
        test_entries:  List[Dict] = []
        total_windows = 0

        for record in self.series:
            symbol = record["symbol"]
            target = record["target"]
            start  = record["start"]

            n_total = len(target)
            n_train = int(np.floor(n_total * self.train_ratio))
            n_test  = n_total - n_train

            if n_test < self.prediction_length:
                logger.warning(
                    f"  {symbol}: 测试区 {n_test} < "
                    f"prediction_length {self.prediction_length}，跳过。"
                )
                continue

            start_period = self._to_period(start)

            train_entries.append({
                FieldName.TARGET:          target[:n_train],
                FieldName.START:           start_period,
                FieldName.FEAT_STATIC_CAT: np.array([0], dtype=np.int32),
                FieldName.ITEM_ID:         f"{symbol}_train",
            })

            n_windows      = n_test // self.prediction_length
            total_windows += n_windows
            for i in range(n_windows):
                end_idx = n_train + (i + 1) * self.prediction_length
                test_entries.append({
                    FieldName.TARGET:          target[:end_idx],
                    FieldName.START:           start_period,
                    FieldName.FEAT_STATIC_CAT: np.array([0], dtype=np.int32),
                    FieldName.ITEM_ID:         f"{symbol}_w{i}",
                })

        if len(train_entries) == 0:
            raise RuntimeError("ratio 模式下所有时序均被跳过，无法构建数据集。")

        self.train = ListDataset(train_entries, freq=self.freq)
        self.test  = ListDataset(test_entries,  freq=self.freq)
        self._print_summary(mode="ratio", n_series=len(train_entries), total_windows=total_windows)

    def _build_by_context(self) -> None:
        train_entries: List[Dict] = []
        test_entries:  List[Dict] = []

        for record in self.series:
            symbol    = record["symbol"]
            target    = record["target"]
            start     = record["start"]

            n_total   = len(target)
            split_idx = n_total - self.context_length

            if split_idx < 1:
                logger.warning(
                    f"  {symbol}: 序列长度 {n_total} ≤ "
                    f"context_length {self.context_length}，跳过。"
                )
                continue

            start_period = self._to_period(start)

            train_entries.append({
                FieldName.TARGET:          target[:split_idx],
                FieldName.START:           start_period,
                FieldName.FEAT_STATIC_CAT: np.array([0], dtype=np.int32),
                FieldName.ITEM_ID:         f"{symbol}_train",
            })

            test_entries.append({
                FieldName.TARGET:          target,
                FieldName.START:           start_period,
                FieldName.FEAT_STATIC_CAT: np.array([0], dtype=np.int32),
                FieldName.ITEM_ID:         f"{symbol}_test",
            })

        if len(train_entries) == 0:
            raise RuntimeError("context 模式下所有时序均被跳过，无法构建数据集。")

        self.train = ListDataset(train_entries, freq=self.freq)
        self.test  = ListDataset(test_entries,  freq=self.freq)
        self._print_summary(mode="context", n_series=len(train_entries), total_windows=len(test_entries))

    # ══════════════════════════════════════════════════════════════════
    # 工具方法
    # ══════════════════════════════════════════════════════════════════

    def _to_period(self, ts: pd.Timestamp) -> pd.Period:
        freq_upper = self.freq.upper() if len(self.freq) == 1 else self.freq
        return pd.Period(ts, freq=freq_upper)

    def _print_summary(self, mode: str, n_series: int, total_windows: int) -> None:
        train_list = list(self.train)
        test_list  = list(self.test)

        train_lens = [len(e[FieldName.TARGET]) for e in train_list]
        test_lens  = [len(e[FieldName.TARGET]) for e in test_list]

        print(f"\n{'='*70}")
        print(f"{'GluonTS Crypto 数据集摘要':^70}")
        print(f"{'='*70}")
        print(f"  拆分模式         : {mode}")
        print(f"  类别             : {self.category_name}")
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
        return len(self.series)

    def __getitem__(self, idx: int) -> Dict:
        return self.series[idx]

    # ══════════════════════════════════════════════════════════════════
    # 统计 & 展示
    # ══════════════════════════════════════════════════════════════════

    def get_statistics(self) -> Dict[str, float]:
        all_values = np.concatenate([rec["target"] for rec in self.series])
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
        print(f"\n{'='*70}")
        print(f"{'CryptoDataset 信息':^70}")
        print(f"{'='*70}")

        print(f"\n【基本信息】")
        print(f"  数据集名称       : {self.dataset_name}")
        print(f"  类别             : {self.category_name}")
        print(f"  时间频率         : {self.freq}")
        print(f"  随机种子         : {self.seed}")
        print(f"  预处理输出目录   : {self.processed_dir}")
        print(f"  K线数量          : {self.n_candles}")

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