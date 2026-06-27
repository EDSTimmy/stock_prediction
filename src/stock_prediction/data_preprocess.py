from __future__ import annotations

import argparse
import os
import queue
import random
from pathlib import Path

try:
    from .common import load_data
    from .init import (
        TQDM_NCOLS,
        data_queue,
        daily_path,
        dill,
        glob,
        pd,
        pkl_path,
        tqdm,
    )
except ImportError:
    import sys

    current_dir = Path(__file__).resolve().parent
    root_dir = current_dir.parent.parent
    src_dir = root_dir / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from stock_prediction.common import load_data
    from stock_prediction.init import (
        TQDM_NCOLS,
        data_queue,
        daily_path,
        dill,
        glob,
        pd,
        pkl_path,
        tqdm,
    )


def preprocess_data(pkl_name: str = "train.pkl") -> int:
    """
    Convert the prepared daily CSV files into a serialized queue for training.
    将准备好的日线CSV文件转换为用于训练的序列化队列
    
    该函数执行以下步骤：
    1. 扫描daily目录，获取所有CSV文件的股票代码
    2. 随机打乱股票代码顺序（增加训练随机性）
    3. 使用load_data函数并行加载所有CSV数据到data_queue
    4. 从data_queue取出数据，过滤无效数据，放入新的dump_queue
    5. 将最终的dump_queue序列化保存为pkl文件
    
    参数:
        pkl_name: str, 输出的pkl文件名，默认"train.pkl"
        
    返回:
        int: dump_queue中的元素数量（成功处理的有效股票数量）
    """

    # 将路径字符串转换为Path对象，确保跨平台兼容性
    daily_dir = Path(daily_path)    # CSV文件目录
    pkl_dir = Path(pkl_path)        # pkl文件保存目录

    # 获取daily目录下所有CSV文件，并转换为字符串列表
    csv_files = [str(path) for path in daily_dir.glob("*.csv")]
    
    # 从CSV文件名中提取股票代码（去除.csv扩展名）
    ts_codes: list[str] = []
    for csv_file in csv_files:
        # os.path.basename获取文件名，rsplit(".", 1)从右边分割一次，去掉扩展名
        ts_codes.append(os.path.basename(csv_file).rsplit(".", 1)[0])
    
    # 随机打乱股票代码顺序，避免模型训练时受到原始顺序的影响
    random.shuffle(ts_codes)

    # 创建一个新的队列，用于存放经过验证的有效数据
    dump_queue: queue.Queue[pd.DataFrame] = queue.Queue()

    # 调用load_data函数并行加载所有股票数据
    # 参数True表示启用多线程加载，加载后的数据会放入全局的data_queue中
    load_data(ts_codes, True)
    
    # 创建进度条，显示处理进度
    # total: 总处理数量，leave: 完成后不保留进度条，ncols: 进度条宽度
    pbar = tqdm(total=len(ts_codes), leave=False, ncols=TQDM_NCOLS)

    # 从data_queue中取出数据，进行处理和过滤
    while not data_queue.empty():
        try:
            # 从队列获取数据，设置1秒超时防止无限等待
            data = data_queue.get(timeout=1)
            
            # 数据有效性检查：
            # 1. 检查data是否为空
            # 2. 检查第一行的ts_code列是否为"None"（这是之前保存的空数据标记）
            if data.empty or data["ts_code"].iloc[0] == "None":
                tqdm.write("data is empty or has invalid columns")  # 打印警告信息
                pbar.update(1)  # 更新进度条
                continue        # 跳过无效数据
            
            # 获取股票代码（用于可能的错误追踪）
            ts_code = data["ts_code"].iloc[0]
            
            # 将有效数据放入dump_queue
            dump_queue.put(data)
            
            # 更新进度条
            pbar.update(1)
            
        except Exception as exc:  # pragma: no cover - defensive logging
            # 捕获并记录处理过程中的异常，避免程序中断
            # 注意：ts_code可能未定义，但try块外部的代码不会执行到这里
            print(f"Error processing {ts_code}: {exc}")
            pbar.update(1)  # 即使出错也要更新进度条，保持计数准确
            continue

    # 将所有处理后的数据队列序列化保存到pkl文件
    # 使用dill而不是标准的pickle，因为dill可以序列化更复杂的对象（如队列）
    with open(pkl_dir / pkl_name, "wb") as fh:
        dill.dump(dump_queue, fh)
    
    # 关闭进度条
    pbar.close()
    
    # 打印最终处理结果统计
    print("dump_queue size:", dump_queue.qsize())
    
    # 返回有效数据数量
    return dump_queue.qsize()


def main() -> None:
    """Command-line entrypoint."""
    """命令行入口函数"""

    # 创建命令行参数解析器
    parser = argparse.ArgumentParser()
    
    # 添加命令行参数：--pklname，指定输出的pkl文件名
    parser.add_argument(
        "--pklname", 
        default="train.pkl",      # 默认文件名
        type=str,                 # 参数类型为字符串
        help="output pkl filename" # 帮助信息
    )
    
    # 解析命令行参数
    args = parser.parse_args()

    # 调用预处理函数，传入指定的pkl文件名
    preprocess_data(args.pklname)


# 程序入口点：如果直接运行此脚本，则执行main函数
if __name__ == "__main__":
    main()