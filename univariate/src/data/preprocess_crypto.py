# ./src/data/preprocess_crypto.py

"""
Crypto 数据预处理模块

功能：
1. 通过 ccxt (Binance) 拉取 1h OHLCV K线，最近 5000 根
2. 计算 close-to-close percent log returns
3. 按类别（Layer1 / DeFi / Infrastructure / Meme / Exchange）分目录保存
4. 每个币种单独保存为 {SYMBOL}_data.csv，列: date, log_returns
5. 支持 ALL 目录（与各类别结构完全一致）

输出目录结构：
  <output_dir>/
    ├── Layer1/
    │   ├── BTC_data.csv
    │   ├── ETH_data.csv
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

import time
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# ── 类别映射（过滤掉稳定币和 wrapped token，只保留 Binance 有 USDT 现货的） ──
CRYPTO_CATEGORY_MAPPING: Dict[str, List[str]] = {
    "Layer1": [
        "BTC", "ETH", "BNB", "XRP", "SOL", "TRX", "ADA", "DOGE",
        "AVAX", "DOT", "NEAR", "ETC", "TON", "XLM", "LTC", "BCH",
        "ATOM", "ALGO", "VET", "FIL",
    ],
    "DeFi": [
        "LINK", "UNI", "AAVE", "MKR", "CRV", "COMP", "SNX", "1INCH",
        "SUSHI", "YFI",
    ],
    "Infrastructure": [
        "SUI", "HBAR", "ARB", "OP", "APT", "SEI", "INJ", "FET",
        "RNDR", "GRT", "ICP", "QNT",
    ],
    "Meme": [
        "SHIB", "PEPE", "FLOKI", "BONK",
    ],
    "Exchange": [
        "OKB", "CRO",
    ],
}

# Binance 交易对后缀
_QUOTE = "USDT"


class CryptoPreprocessor:
    """
    Crypto 数据预处理器（Binance via ccxt）

    Parameters
    ----------
    output_dir : Path
        预处理输出根目录。
    n_candles : int
        每个币种拉取的 K 线数量（1h），默认 5000。
    request_delay : float
        每次 API 请求后的等待秒数，避免触发速率限制。
    """

    def __init__(
        self,
        output_dir: Path = Path("./src/dataset/crypto_processed"),
        n_candles: int = 5000,
        request_delay: float = 0.3,
    ) -> None:
        try:
            import ccxt
        except ImportError:
            raise ImportError(
                "请先安装 ccxt：pip install ccxt"
            )

        import ccxt

        self.output_dir    = Path(output_dir)
        self.n_candles     = n_candles
        self.request_delay = request_delay

        # 初始化 Binance（公开接口，无需 API key）
        self.exchange = ccxt.binance({
            "enableRateLimit": True,
            "options": {"defaultType": "spot"},
        })

        # 构建反向映射: symbol -> category
        self.symbol_to_category: Dict[str, str] = {}
        for category, symbols in CRYPTO_CATEGORY_MAPPING.items():
            for sym in symbols:
                self.symbol_to_category[sym.upper()] = category

        self.stats = {
            "total_symbols": 0,
            "processed":     0,
            "failed":        0,
            "by_category":   defaultdict(int),
            "total_rows":    0,
        }

        logger.info("✓ 初始化 CryptoPreprocessor")
        logger.info(f"  输出目录  : {self.output_dir}")
        logger.info(f"  K线数量   : {self.n_candles} (1h)")
        logger.info(f"  交易所    : Binance (公开接口)")
        logger.info(f"  币种总数  : {len(self.symbol_to_category)}")

    # ══════════════════════════════════════════════════════════════════
    # 公开接口
    # ══════════════════════════════════════════════════════════════════

    def preprocess_all(self, create_all_category: bool = True) -> None:
        """
        拉取所有币种数据并保存。

        Parameters
        ----------
        create_all_category : bool
            是否同时写入 ALL 目录（每币种一个文件，与其他类别结构一致）。
        """
        print(f"\n{'='*70}")
        print(f"{'Crypto 数据预处理 (Binance 1h)':^70}")
        print(f"{'='*70}\n")

        all_symbols = list(self.symbol_to_category.keys())
        self.stats["total_symbols"] = len(all_symbols)

        # 收集成功处理的 (symbol, df) 供 ALL 目录使用
        all_data: List[Tuple[str, pd.DataFrame]] = []

        for symbol in all_symbols:
            category = self.symbol_to_category[symbol]
            df_processed = self._fetch_and_process(symbol)

            if df_processed is None:
                self.stats["failed"] += 1
                continue

            # 保存到对应类别目录
            output_category_dir = self.output_dir / category
            output_category_dir.mkdir(parents=True, exist_ok=True)
            output_file = output_category_dir / f"{symbol}_data.csv"
            df_processed.to_csv(output_file, index=False)

            self.stats["processed"] += 1
            self.stats["by_category"][category] += 1
            self.stats["total_rows"] += len(df_processed)

            logger.info(
                f"✓ {symbol:8s} → {category:15s} | "
                f"行数: {len(df_processed):5d} | "
                f"{output_file.relative_to(self.output_dir)}"
            )

            if create_all_category:
                all_data.append((symbol, df_processed.copy()))

            time.sleep(self.request_delay)

        # ── ALL 目录 ──────────────────────────────────────────────────
        if create_all_category and len(all_data) > 0:
            output_all_dir = self.output_dir / "ALL"
            output_all_dir.mkdir(parents=True, exist_ok=True)

            for symbol, df_out in all_data:
                output_file = output_all_dir / f"{symbol}_data.csv"
                df_out.to_csv(output_file, index=False)

            self.stats["by_category"]["ALL"] = len(all_data)
            logger.info(
                f"\n✓ 创建ALL类别: {len(all_data)} 个币种，每个单独保存"
            )

        self._print_statistics()

    # ══════════════════════════════════════════════════════════════════
    # 内部方法
    # ══════════════════════════════════════════════════════════════════

    def _fetch_and_process(self, symbol: str) -> Optional[pd.DataFrame]:
        """
        从 Binance 拉取 1h K线并计算 percent log returns。

        Returns
        -------
        pd.DataFrame with columns [date, log_returns], or None on failure.
        """
        pair = f"{symbol}/{_QUOTE}"

        try:
            # 检查交易对是否存在
            markets = self.exchange.load_markets()
            if pair not in markets:
                logger.warning(f"  {symbol}: 交易对 {pair} 在 Binance 不存在，跳过")
                return None

            # 拉取 OHLCV（ccxt 返回 [[timestamp, o, h, l, c, v], ...]）
            ohlcv = self.exchange.fetch_ohlcv(
                pair,
                timeframe="1h",
                limit=self.n_candles,
            )

            if not ohlcv or len(ohlcv) < 2:
                logger.warning(f"  {symbol}: 返回数据为空或不足 2 行，跳过")
                return None

            df = pd.DataFrame(
                ohlcv,
                columns=["timestamp", "open", "high", "low", "close", "volume"],
            )
            df["date"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            df["date"] = df["date"].dt.tz_localize(None)  # 去掉 tz，保持 naive
            df = df.sort_values("date").reset_index(drop=True)

            df["close"] = pd.to_numeric(df["close"], errors="coerce")
            df = df.dropna(subset=["close"])

            if len(df) < 2:
                logger.warning(f"  {symbol}: 有效 close 数据不足 2 行，跳过")
                return None

            # percent log return: log(P_t / P_{t-1}) * 100
            df["log_returns"] = np.log(
                df["close"] / df["close"].shift(1)
            ) * 100

            df = df.iloc[1:].reset_index(drop=True)  # 去掉第一行 NaN
            df = df.dropna(subset=["log_returns"])

            return df[["date", "log_returns"]].copy()

        except Exception as e:
            logger.error(f"  {symbol}: 拉取/处理失败 - {e}")
            return None

    def _print_statistics(self) -> None:
        print(f"\n{'='*70}")
        print(f"{'处理统计':^70}")
        print(f"{'='*70}")
        print(f"\n【概览】")
        print(f"  总币种数:   {self.stats['total_symbols']}")
        print(f"  成功处理:   {self.stats['processed']}")
        print(f"  处理失败:   {self.stats['failed']}")
        print(f"  总行数:     {self.stats['total_rows']:,}")

        print(f"\n【按类别统计】")
        for cat in sorted(self.stats["by_category"].keys()):
            count = self.stats["by_category"][cat]
            print(f"  {cat:20s}: {count:3d} 个币种")

        print(f"\n【输出目录结构】")
        self._print_directory_tree()
        print(f"{'='*70}\n")

    def _print_directory_tree(self, max_files_per_dir: int = 5) -> None:
        if not self.output_dir.exists():
            print("  输出目录不存在")
            return

        for category_dir in sorted(self.output_dir.iterdir()):
            if not category_dir.is_dir():
                continue
            csv_files = list(category_dir.glob("*.csv"))
            print(f"  {category_dir.name}/")
            for f in sorted(csv_files)[:max_files_per_dir]:
                print(f"    ├── {f.name}")
            if len(csv_files) > max_files_per_dir:
                print(f"    ├── ... ({len(csv_files) - max_files_per_dir} 更多文件)")
            print(f"    └── 共 {len(csv_files)} 个文件")

    @staticmethod
    def get_categories() -> Dict[str, List[str]]:
        return CRYPTO_CATEGORY_MAPPING.copy()

    @staticmethod
    def get_symbol_to_category_mapping() -> Dict[str, str]:
        mapping = {}
        for cat, symbols in CRYPTO_CATEGORY_MAPPING.items():
            for sym in symbols:
                mapping[sym.upper()] = cat
        return mapping