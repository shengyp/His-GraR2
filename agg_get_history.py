import argparse
import gc
import os
from collections import defaultdict
from typing import DefaultDict, Dict, List, Tuple

import numpy as np
from tqdm import tqdm


Event = Tuple[int, int, int]  # (relation, object, time_idx)

# 类型别名定义：以主体 ID 为键的历史事件字典
# key: 主体实体 ID，value: 该主体发生过的所有事件列表
SubjectHistory = DefaultDict[int, List[Event]]


# 加载四元组数据
# 输入文件格式：每行包含 s(主体) r(关系) o(对象) t(时间) 四个整数，空格分隔
# 返回：四元组数组 [N, 4] 和所有出现的时间点数组
def load_quadruples(in_path: str, file_name: str):
    quadruples = []  # 存储解析后的四元组列表
    times = set()    # 收集所有出现的时间点（用于后续确定时间范围）
    
    # 拼接完整文件路径
    file_path = os.path.join(in_path, file_name)
    
    # 检查文件是否存在，不存在则抛出错误
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据文件不存在: {file_path}")
    
    # 打开文件并逐行读取
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            # 去除首尾空白并按空格分割
            parts = line.strip().split()
            # 跳过不完整的行（少于4个字段）
            if len(parts) < 4:
                continue
            try:
                # 将前4个字段转换为整数：s=主体, r=关系, o=对象, t=时间
                s, r, o, t = map(int, parts[:4])
            except ValueError:
                # 跳过转换失败的行（如包含非数字字符）
                continue
            # 将四元组添加到列表
            quadruples.append([s, r, o, t])
            # 记录出现的时间点
            times.add(t)
    
    # 检查是否成功加载了任何有效四元组
    if not quadruples:
        raise ValueError(f"{file_path} 中没有有效四元组")
    
    # 返回四元组数组（int64类型）和排序后的时间数组
    return np.asarray(quadruples, dtype=np.int64), np.asarray(sorted(times), dtype=np.int64)


# 按时间将数据分割成快照列表
# 每个快照包含同一时间步的所有三元组
# 返回：快照列表，每个元素是形状为 [num_triplets_at_time, 3] 的数组
def split_by_time(data: np.ndarray):
    # 空数据直接返回空列表
    if len(data) == 0:
        return []
    
    snapshots = []   # 存储所有快照
    current = []    # 当前时间步的三元组临时存储
    last_t = None   # 记录上一个处理的时间点
    
    # 遍历数据的每一行
    for row in data:
        t = int(row[3])  # 提取时间字段
        # 检测到时间变化时，保存当前快照并开始新的
        if last_t is None or t != last_t:
            if current:
                # 将当前时间步的所有三元组转为数组并添加到快照列表
                snapshots.append(np.asarray(current, dtype=np.int64))
            current = []  # 重置，开始收集新的时间步
            last_t = t    # 更新当前时间
        # 将三元组部分（不含时间）添加到当前列表
        current.append(row[:3])
    
    # 处理最后一个时间步的数据
    if current:
        snapshots.append(np.asarray(current, dtype=np.int64))
    
    return snapshots


# 从统计文件读取实体总数和关系总数
# stat.txt 文件格式：首行包含 "num_entities num_relations" 两个整数
def get_total_number(in_path: str, file_name: str):
    file_path = os.path.join(in_path, file_name)
    
    # 检查文件存在性
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"统计文件不存在: {file_path}")
    
    # 读取文件第一行
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                # 返回实体数量和关系数量
                return int(parts[0]), int(parts[1])
            except ValueError:
                continue
    # 无法解析时抛出错误
    raise ValueError(f"无法从 {file_path} 读取实体数和关系数")


# 更新主体历史记录
# 将当前时间步的三元组添加到每个主体的历史事件列表中
# 对于每个三元组 (s, r, o)，需要记录：
#   - 主体 s 参与关系 r 与对象 o
#   - 对象 o 参与反向关系 r+num_rels 与主体 s
def update_subject_history(subg_arr: np.ndarray, subject_history: SubjectHistory, num_rels: int, t_idx: int):
    # 空数组直接返回
    if len(subg_arr) == 0:
        return
    
    # 遍历当前时间步的所有三元组
    for s, r, o in subg_arr:
        s, r, o = int(s), int(r), int(o)
        # 记录主体 s 的历史事件：(关系ID, 对象ID, 时间步)
        subject_history[s].append((r, o, int(t_idx)))
        # 记录对象 o 的历史事件：(反向关系ID, 主体ID, 时间步)
        # 反向关系的 ID = 原关系ID + num_rels，用于区分方向
        subject_history[o].append((r + num_rels, s, int(t_idx)))


# 生成主体历史的快照（按时间片截断版）
# 关键功能：
#   1. 只保留 history_window 时间窗口内的事件（避免未来信息泄漏）
#   2. 限制每个时间片内每个实体的事件数量（max_events_per_slice）
# 
# 参数说明：
#   subject_history: 累积的主体历史字典
#   global_time_idx: 当前快照的全局时间索引（即"当前时间"）
#   history_window: 时间窗口大小，只保留 [global_time_idx - window, global_time_idx) 范围内的事件
#   max_events_per_slice: 每个实体在单一时间片内最多保留的事件数量
# 
# 返回：
#   快照字典，key 是主体 ID，value 是符合条件的事件列表
def snapshot_subject_history(subject_history: SubjectHistory, global_time_idx: int = None, history_window: int = None, max_events_per_slice: int = 40) -> Dict[int, List[Event]]:
    result = {}  # 初始化结果字典
    
    # 遍历每个主体及其历史事件
    for s, events in subject_history.items():
        events_by_time = {}  # 按时间分组的事件字典
        
        # ========== 第一步：过滤时间窗口内的事件，并按时间戳分组 ==========
        if global_time_idx is not None:
            # 计算最小时间边界：窗口下界
            # 如果设置了 history_window，则只保留 [min_time, global_time_idx) 的事件
            # 否则 min_time=0，保留所有历史
            min_time = global_time_idx - history_window if (history_window is not None and history_window > 0) else 0
            
            # 遍历该主体的所有历史事件
            for e in events:
                t = e[2]  # 提取事件时间戳
                # 只保留时间窗口内的事件（不包含当前时间，防止信息泄漏）
                if min_time <= t < global_time_idx:
                    # 按时间分组
                    if t not in events_by_time:
                        events_by_time[t] = []
                    events_by_time[t].append(e)
        else:
            # 如果没有设置时间限制（global_time_idx 为 None），直接按时间分组所有事件
            for e in events:
                t = e[2]
                if t not in events_by_time:
                    events_by_time[t] = []
                events_by_time[t].append(e)
                
        # ========== 第二步：对每个时间片分别执行数量截断，汇总结果 ==========
        filtered_events = []  # 过滤后的事件列表
        
        # 按时间顺序遍历每个时间片
        for t in sorted(events_by_time.keys()):
            slice_events = events_by_time[t]  # 当前时间片的事件
            # 限制每个时间片的事件数量：只保留最新的 max_events_per_slice 条
            if len(slice_events) > max_events_per_slice:
                slice_events = slice_events[-max_events_per_slice:]
            # 将该时间片的事件添加到结果列表
            filtered_events.extend(slice_events)
        
        # 只有当有有效事件时才添加到结果字典
        if filtered_events:
            result[int(s)] = filtered_events
            
    return result


# 主处理函数：遍历数据集的所有划分（训练/验证/测试），生成历史快照文件
# 
# 参数说明：
#   dataset_name: 数据集名称（如 "ICEWS14"）
#   data_root: 数据集根目录
#   save_root: 快照保存根目录
#   process_train: 是否处理训练集
#   process_test: 是否处理测试集
#   history_window: 历史时间窗口大小
#   max_events_per_slice: 每个时间片最大事件数
# 
# 返回：处理是否成功
def process_dataset(dataset_name: str, data_root: str = "./data", save_root: str = "./data",
                    process_train: bool = True, process_test: bool = True,
                    history_window: int = 10, max_events_per_slice: int = 40):
    """处理数据集并生成主体历史事件快照"""
    
    # 构建数据集完整路径
    dataset_path = os.path.join(data_root, dataset_name)
    
    # 检查数据集目录是否存在
    if not os.path.exists(dataset_path):
        return False

    # 从 stat.txt 读取关系数量（实体数量暂不使用）
    _, num_rels = get_total_number(dataset_path, 'stat.txt')
    
    # 初始化主体历史字典和全局时间索引
    subject_history: SubjectHistory = defaultdict(list)  # 累积的历史记录
    latest_t = 0  # 记录已处理的最大时间步

    # ========== 处理训练集 ==========
    if process_train:
        # 加载训练数据
        train_data, _ = load_quadruples(dataset_path, 'train.txt')
        # 按时间分割成快照列表
        train_list = split_by_time(train_data)
        if train_list:
            # 处理训练集数据，返回更新后的 latest_t 和 subject_history
            latest_t, subject_history = _process_data_split(
                dataset_name=dataset_name, data_list=train_list, save_root=save_root,
                split_name='train', global_num_rels=num_rels, latest_t=latest_t,
                shared_subject_history=subject_history, history_window=history_window,
                max_events_per_slice=max_events_per_slice
            )
            print(f"  训练集处理完成，latest_t={latest_t}")
        else:
            print("  警告: 训练集为空")

    # ========== 处理验证集 ==========
    valid_path = os.path.join(dataset_path, 'valid.txt')
    if os.path.exists(valid_path):
        # 加载验证数据
        valid_data, _ = load_quadruples(dataset_path, 'valid.txt')
        valid_list = split_by_time(valid_data)
        if valid_list:
            # 验证集复用训练集的历史记录，实现时序连续性
            latest_t, subject_history = _process_data_split(
                dataset_name=dataset_name, data_list=valid_list, save_root=save_root,
                split_name='valid', global_num_rels=num_rels, latest_t=latest_t,
                shared_subject_history=subject_history, history_window=history_window,
                max_events_per_slice=max_events_per_slice
            )
            print(f"  验证集处理完成，latest_t={latest_t}")

    # ========== 处理测试集 ==========
    if process_test:
        # 加载测试数据
        test_data, _ = load_quadruples(dataset_path, 'test.txt')
        test_list = split_by_time(test_data)
        if test_list:
            # 测试集同样复用之前的历史记录
            _process_data_split(
                dataset_name=dataset_name, data_list=test_list, save_root=save_root,
                split_name='test', global_num_rels=num_rels, latest_t=latest_t,
                shared_subject_history=subject_history, history_window=history_window,
                max_events_per_slice=max_events_per_slice
            )
            print("  测试集处理完成")
        else:
            print("  警告: 测试集为空")

    return True


# 核心数据处理函数：遍历时间快照，保存每个时间步的历史状态
# 
# 处理流程：
#   1. 对每个时间步，生成历史快照（调用 snapshot_subject_history）
#   2. 保存快照到 .npy 文件
#   3. 更新主体历史记录
#   4. 定期执行垃圾回收释放内存
# 
# 参数：
#   data_list: 按时间分割的数据列表
#   其他参数见 process_dataset
# 
# 返回：最终时间步索引和更新后的历史记录
def _process_data_split(dataset_name: str, data_list, save_root: str, split_name: str,
                        global_num_rels: int, latest_t: int = 0,
                        shared_subject_history: SubjectHistory = None,
                        history_window: int = 10, max_events_per_slice: int = 40):
    """处理数据分割并生成历史快照"""
    
    # 使用共享的历史记录（如果有），否则创建新的
    subject_history = shared_subject_history if shared_subject_history is not None else defaultdict(list)
    
    # 构建保存目录：save_root/dataset_name/his_dict_snap_{split_name}/
    save_dir_snap = os.path.join(save_root, dataset_name, f'his_dict_snap_{split_name}')
    os.makedirs(save_dir_snap, exist_ok=True)  # 创建目录（如果不存在）

    # 遍历每个时间步的快照
    for local_idx in tqdm(range(len(data_list)), desc=f"处理{dataset_name}-{split_name}"):
        # 计算全局时间索引 = 之前已处理的时间步 + 当前本地索引
        global_time_idx = latest_t + local_idx
        
        # 快照文件路径：global_s_{时间索引}.npy
        snap_file = os.path.join(save_dir_snap, f"global_s_{global_time_idx}.npy")
        
        # 生成当前时间步的历史快照（只包含当前时间之前的历史）
        # 注意：这里传入 global_time_idx 作为"当前时间"，实现因果约束
        np.save(snap_file, snapshot_subject_history(subject_history, global_time_idx, history_window, max_events_per_slice), allow_pickle=True)

        # 获取当前时间步的三元组数据
        current_graph = data_list[local_idx]
        
        # 更新主体历史记录：将当前时间步的事件添加到历史中
        if len(current_graph) > 0:
            update_subject_history(current_graph, subject_history, global_num_rels, global_time_idx)

        # 每处理10个时间步执行一次垃圾回收，防止内存占用过高
        if local_idx % 10 == 0:
            gc.collect()

    # 返回最终时间步和累积的历史记录
    return latest_t + len(data_list), subject_history


# 加载指定时间步的历史快照
# 用于训练/推理时读取预处理好的历史数据
# 
# 参数：
#   dataset_name: 数据集名称
#   time_idx: 要加载的时间步索引
#   data_root: 数据根目录
#   split_name: 数据划分（train/valid/test）
# 
# 返回：
#   快照字典，或 None（如果文件不存在）
def load_subject_history_data(dataset_name: str, time_idx: int, data_root: str = "./data", split_name: str = "train"):
    # 构造快照文件路径
    snap_file = os.path.join(data_root, dataset_name, f'his_dict_snap_{split_name}', f'global_s_{int(time_idx)}.npy')
    
    # 文件不存在返回 None
    if not os.path.exists(snap_file):
        return None
    
    # 加载 .npy 文件（包含 pickle 序列化的字典）
    return np.load(snap_file, allow_pickle=True).item()


# 命令行入口函数
# 解析参数并调用 process_dataset 处理指定的数据集
def main():
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='为新 AGG 预处理主体历史事件快照')
    
    # 添加命令行参数
    parser.add_argument('--datasets', nargs='+', default=["ICEWS14"], help='要处理的数据集列表')
    parser.add_argument('--data-root', type=str, default="./data", help='数据集根目录')
    parser.add_argument('--save-root', type=str, default="./data", help='保存根目录')
    parser.add_argument('--train-only', action='store_true', help='只处理训练集')
    parser.add_argument('--test-only', action='store_true', help='只处理测试集')
    parser.add_argument('--history-window', type=int, default=10, help='只保存最近 N 个时间片(窗口)的历史')
    parser.add_argument('--max-events-per-slice', type=int, default=40, help='每个实体在单个时间片内最多保留的事件数')
    
    # 解析命令行参数
    args = parser.parse_args()

    # 根据参数决定处理哪些数据划分
    process_train = not args.test_only  # 如果不是只测试，则处理训练集
    process_test = not args.train_only  # 如果不是只训练，则处理测试集

    success_count = 0  # 统计成功处理的数据集数量
    
    # 遍历每个数据集进行处理
    for dataset in args.datasets:
        print(f"\n正在处理数据集: {dataset}")
        if process_dataset(dataset, args.data_root, args.save_root, process_train, process_test, args.history_window, args.max_events_per_slice):
            success_count += 1
            print(f"[OK] {dataset} 处理成功")
        else:
            print(f"[FAIL] {dataset} 处理失败")

    # 输出处理结果统计
    print(f"\n处理完成: {success_count}/{len(args.datasets)} 个数据集成功")


# Python 脚本入口保护
# 确保脚本被直接运行时才执行 main()，被导入时不会执行
if __name__ == "__main__":
    main()
