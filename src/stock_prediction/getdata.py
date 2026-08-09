from __future__ import annotations  

import argparse
import datetime
import random       # 随机数生成（用于延迟请求）
from pathlib import Path
from typing import Iterable, Sequence

try:
    from .init import (
        TQDM_NCOLS,         
        NoneDataFrame,      
        daily_path,         
        pd,                 
        stock_data_queue,   # 股票数据队列（用于多线程）
        stock_list_queue,   # 股票列表队列（用于多线程）
        threading,          
        time,               
        tqdm,               
    )
except ImportError:
    # 防止导入失败
    import sys

    current_dir = Path(__file__).resolve().parent
    root_dir = current_dir.parent.parent
    src_dir = root_dir / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from stock_prediction.init import (
        TQDM_NCOLS,
        NoneDataFrame,
        daily_path,
        pd,
        stock_data_queue,
        stock_list_queue,
        threading,
        time,
        tqdm,
    )

try:
    import akshare as ak
except ImportError:
    ak = None

# 获取项目目录结构
current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent.parent
src_dir = root_dir / "src"

# 从配置文件中读取应用配置
from stock_prediction.app_config import AppConfig
from stock_prediction.datasource import get_manager  # 多源数据管理器
app_config = AppConfig.from_env_and_yaml(str(root_dir / 'config' / 'config.yaml'))

# 计算数据获取的时间范围
days_before = 0 - int(app_config.days_before)  # 获取多少天前的数据
time_interval = str(app_config.time_interval)  # 时间间隔（如：1分钟、5分钟等）


class DataConfig:
    """运行时配置类，控制使用哪个上游API"""
    def __init__(self) -> None:
        self.api = "akshare"       # 默认使用akshare API
        self.adjust = "hfq"        # 默认使用后复权(hfq)数据
        self.code = ""             # 股票代码
        self.source_name: str = "" # 指定单一数据源（空=自动fallback）


config = DataConfig()  # 创建配置实例


def set_adjust(adjust: str) -> None:
    """更新用于下游获取操作的复权标志"""
    config.adjust = adjust


def _rename_first_column(frame: pd.DataFrame, target_name: str) -> pd.DataFrame:
    """
    重命名DataFrame的第一列，不依赖于特定语言的列名
    
    参数:
        frame: 要处理的DataFrame
        target_name: 目标列名
    
    返回:
        处理后的DataFrame
    """
    if frame.columns.empty:  # 如果列名为空，直接返回
        return frame
    first = frame.columns[0]  # 获取第一列名
    if first != target_name:
        frame = frame.rename(columns={first: target_name})  # 重命名
    return frame


def get_stock_list() -> Sequence[str]:
    """根据配置的API提供商返回股票代码列表"""
    if config.api == "akshare":
        if ak is None:
            raise ImportError("未安装akshare库")
        # 使用akshare获取实时股票数据
        stock_frame = ak.stock_zh_a_spot_em()
        stock_frame = _rename_first_column(stock_frame, "code")  # 重命名第一列为"code"
        stock_list = stock_frame["code"].astype(str).tolist()
        stock_list_queue.put(stock_list)
        return stock_list

    raise ValueError(f"不支持的API提供商: {config.api}")


def _iterable_from_code(ts_code: str | Sequence[str]) -> Iterable[str]:
    """将股票代码参数转换为可迭代的列表，支持逗号分隔"""
    if isinstance(ts_code, str):
        if ts_code:
            # 支持 "000001,000333,..." 逗号分隔多代码
            parts = [p.strip() for p in ts_code.replace("，", ",").split(",") if p.strip()]
            return parts or [ts_code]
        return []  # 空字符串返回空列表
    return ts_code  # 已经是列表则直接返回


def get_stock_data(ts_code: Sequence[str] | str = "", save: bool = True, 
                   start_code: str = "", save_path: Path | str = "", datediff: int = -1):
    """
    下载指定符号的历史K线数据（多源自动 Fallback）
    
    参数:
        ts_code: 股票代码，可以是单个字符串或列表
        save: 是否保存到文件
        start_code: 从哪个股票代码开始（用于断点续传）
        save_path: 保存路径
        datediff: 获取多少天前的数据
    
    返回:
        如果save=False，返回DataFrame；否则返回None
    """
    
    if isinstance(save_path, str):
        save_path = Path(save_path)

    # 使用多源管理器
    mgr = get_manager()

    # 如果通过 --source 指定了单一源，只使用该源
    if hasattr(config, 'source_name') and config.source_name:
        matching = [s for s in mgr._sources if s.name == config.source_name]
        if matching:
            mgr._sources = matching
            print(f"使用指定数据源: {config.source_name}")
        else:
            print(f"警告: 未找到数据源 '{config.source_name}'，使用全部可用源")

    print(f"数据源优先级: {' → '.join(s.name for s in mgr._sources)}")

    stock_list = list(_iterable_from_code(ts_code))
    if not stock_list:
        # 未指定代码时尝试获取全市场列表（仅 akshare 支持）
        try:
            stock_list = list(get_stock_list())
            print(f"获取到 {len(stock_list)} 只股票")
        except Exception:
            print("无法获取全市场股票列表，请用 --code 指定具体股票代码")
            return None

    if start_code and start_code in stock_list:
        stock_list = stock_list[stock_list.index(start_code):]

    pbar = tqdm(total=len(stock_list), leave=False, ncols=TQDM_NCOLS) if save else None

    # 日期范围
    end_date = (datetime.datetime.now() + datetime.timedelta(days=0)).strftime("%Y-%m-%d 15:00:00")
    start_date = (datetime.datetime.now() + datetime.timedelta(days=datediff)).strftime("%Y-%m-%d 09:00:00")
    print(f"日期范围: {start_date} ~ {end_date} (时间差={datediff})")

    success_count = 0
    for code in stock_list:
        code_str = str(code).zfill(6)
        try:
            df = mgr.fetch(
                code=code_str,
                start_date=start_date,
                end_date=end_date,
                period=time_interval,
                verbose=True,
            )

            if df is None or df.empty:
                msg = f"{code_str}: 所有数据源均无法获取数据"
                if save and pbar is not None:
                    tqdm.write(msg)
                else:
                    print(msg)
            else:
                success_count += 1
                if save:
                    save_path.mkdir(parents=True, exist_ok=True)
                    df.to_csv(save_path / f"{code_str}.csv", index=False)
                else:
                    stock_data_queue.put(df)
                    return df
        except Exception as exc:
            msg = f"{code_str} 获取异常: {exc}"
            if save and pbar is not None:
                tqdm.write(msg)
            else:
                print(msg)

        if save and pbar is not None:
            pbar.update(1)

        time.sleep(random.uniform(0.1, 0.5))

    if pbar is not None:
        pbar.close()

    print(f"\n完成: {success_count}/{len(stock_list)} 只股票获取成功")
    return None

def main() -> None:
    """命令行入口点，用于获取股票数据（多源自动 Fallback）"""
    
    parser = argparse.ArgumentParser(description="股票数据获取工具（多源自动 Fallback）")
    parser.add_argument("--code", default="", type=str, help="单个股票代码或代码列表")
    parser.add_argument("--api", default="auto", type=str,
                        help="数据源: auto(自动 fallback), tencent, akshare")
    parser.add_argument("--adjust", default="hfq", type=str,
                        help="复权方式: none, qfq(前复权), 或 hfq(后复权)")
    parser.add_argument("--source", default="", type=str,
                        help="指定单一数据源: tencent / akshare（覆盖 --api）")
    args_parsed = parser.parse_args()

    # 更新配置
    config.api = args_parsed.api
    config.adjust = args_parsed.adjust
    config.code = args_parsed.code

    # 如果 --source 指定了单一源
    config.source_name = args_parsed.source or (
        args_parsed.api if args_parsed.api != "auto" else ""
    )

    stock_code = args_parsed.code
    
    # 如果命令行未指定代码，则使用配置文件中的代码
    if len(stock_code) == 0:
        stock_code = str(app_config.stock_code)

    # 获取数据
    if len(stock_code) > 0:
        get_stock_data(stock_code, save=True, save_path=daily_path, datediff=days_before)
    else:
        get_stock_data("", save=True, save_path=daily_path, datediff=-1)


if __name__ == "__main__":
    main()  # 程序入口