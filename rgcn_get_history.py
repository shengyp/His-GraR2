
import os
import argparse
import time
import gc
from collections import defaultdict
from typing import List, Tuple, Dict
import numpy as np
import torch
import dgl


# 加载四元组数据文件
# 输入文件格式：每行包含 h(头实体) r(关系) t(尾实体) ts(时间戳) 四个整数，空格分隔
# 返回：形状为 [N, 4] 的 numpy 数组，每行 [head, rel, tail, time]
def load_quadruples(path: str) -> np.ndarray:
    """
    加载四元组数据文件

    从指定的数据文件中读取四元组数据，每个四元组包含：
    (head_entity_id, relation_id, tail_entity_id, timestamp)

    Args:
        path (str): 数据文件路径

    Returns:
        np.ndarray: 四元组数组，形状为 (N, 4)，每行格式 [head, rel, tail, time]
    """
    # 初始化空列表，用于临时存储解析的四元组
    data = []
    
    # 以 UTF-8 编码打开文件
    with open(path, 'r', encoding='utf-8') as f:
        # 逐行读取文件
        for line in f:
            # 去除首尾空白字符并按空格分割
            parts = line.strip().split()
            # 检查是否至少有4个字段，跳过格式不正确的行
            if len(parts) < 4:
                continue
            # 提取前4个字段：h=头实体, r=关系, t=尾实体, ts=时间戳
            h, r, t, ts = parts[:4]
            # 将字符串转换为整数并以元组形式添加到数据列表
            data.append((int(h), int(r), int(t), int(ts)))
    
    # 将列表转换为 numpy 数组，使用 64 位整数类型以支持大索引
    arr = np.array(data, dtype=np.int64)
    
    return arr


# 按时间戳将四元组数据分组
# 返回：排序后的唯一时间戳数组 和 时间戳到三元组列表的映射字典
def split_by_time(quads: np.ndarray) -> Tuple[np.ndarray, Dict[int, List[Tuple[int,int,int]]]]:
    """
    按时间戳将四元组数据分组

    将原始的四元组数据按时间戳重新组织，每个时间戳对应一个三元组列表。
    返回排序后的时间戳数组和时间戳到三元组列表的映射。

    Args:
        quads (np.ndarray): 四元组数组，形状为 (N, 4)，格式 [head, rel, tail, time]

    Returns:
        Tuple[np.ndarray, Dict[int, List[Tuple[int,int,int]]]]:
            - times: 排序后的唯一时间戳数组
            - time2triples: 时间戳到三元组列表的字典
    """
    # 提取第4列（索引为3）的所有唯一时间戳
    times = np.unique(quads[:, 3])
    # 对时间戳进行升序排序，确保时间顺序正确
    times = np.sort(times)
    
    # 创建默认字典：key 是时间戳，value 是三元组列表
    time2triples: Dict[int, List[Tuple[int,int,int]]] = defaultdict(list)

    # 遍历所有四元组
    for h, r, t, ts in quads:
        # 将三元组 (head, rel, tail) 添加到对应时间戳的列表中
        time2triples[int(ts)].append((int(h), int(r), int(t)))
    
    return times, time2triples


# 从历史时间片事件中为当前时间片的所有查询实体构建候选事件列表

def build_subject_event_lists(
    historical_triples: List[List[Tuple[int, int, int]]],  # 历史时间片的三元组列表
    current_triples: List[Tuple[int, int, int]],            # 当前时间片的三元组
    num_rels: int,                                           # 关系总数（用于计算逆关系偏移）
    preprocess_event_cap: int = None,                        # 安全上限，可选
) -> Dict[int, List[Tuple[int, int, int]]]:
    # incident 字典：key 是实体 ID，value 是该实体的所有事件列表
    # 事件格式：(src, r, dst, is_dir) - 源实体、关系、目标实体、是否直接事件
    incident = defaultdict(list)
    
    # direct_neighbors 字典：key 是实体 ID，value 是该实体的直接邻居集合
    direct_neighbors = defaultdict(set)

    # ========== 第一步：收集历史窗口内的直接事件 ==========
    # 遍历所有历史时间片的三元组
    for triples in historical_triples:
        for h, r, t in triples:
            # 记录头实体 h 的直接事件（h 作为 source）
            incident[h].append((h, r, t, True))
            # 记录 h 的直接邻居为 t
            direct_neighbors[h].add(t)

            # 记录尾实体 t 的反向事件（t 作为 source，关系偏移 num_rels）
            # 这样可以区分 "h ->[r]-> t" 和 "t ->[r+num_rels]-> h" 两种角色
            incident[t].append((t, r + num_rels, h, True))
            # 记录 t 的直接邻居为 h
            direct_neighbors[t].add(h)

    # ========== 第二步：确定当前时间片中涉及的查询实体 ==========
    query_entities = set()
    for h, r, t in current_triples:
        query_entities.add(h)  # 头实体
        query_entities.add(t)  # 尾实体

    # ========== 第三步：加入一层邻居事件 ==========
    # 获取所有需要处理的实体（直接事件涉及的 + 邻居涉及的）
    all_entities = set(incident.keys()) | set(direct_neighbors.keys())
    
    # 限制参数：避免图过于稠密
    max_neighbors_per_entity = 10    # 每个实体最多考虑的邻居数
    max_events_per_neighbor = 5     # 每个邻居最多贡献的事件数

    # 为每个实体添加邻居事件
    for e in all_entities:
        # 获取该实体的邻居列表，最多取 max_neighbors_per_entity 个
        neighbors = list(direct_neighbors.get(e, set()))[:max_neighbors_per_entity]
        for n in neighbors:
            # 获取该邻居的事件列表，最多取 max_events_per_neighbor 个
            neighbor_events = incident.get(n, [])[:max_events_per_neighbor]
            # 将邻居事件添加到当前实体（标记为非直接事件）
            for (src, r, dst, _) in neighbor_events:
                incident[e].append((src, r, dst, False))

    # ========== 第四步：去重并排序 ==========
    subj2events: Dict[int, List[Tuple[int, int, int]]] = {}
    
    # 只处理查询实体
    for e in all_entities:
        if e not in query_entities:
            continue

        # 分离直接事件和邻居事件
        direct = [(s, r, d) for (s, r, d, is_dir) in incident[e] if is_dir]
        neighb = [(s, r, d) for (s, r, d, is_dir) in incident[e] if not is_dir]

        # 排序：直接事件在前，邻居事件在后（保持优先级）
        ordered = direct + neighb

        # 去重：使用集合记录已见过的 (s, r, d) 组合
        seen = set()
        deduped = []
        for s, r, d in ordered:
            key = (s, r, d)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(key)

        # 应用安全上限（可选）
        if preprocess_event_cap is not None and len(deduped) > preprocess_event_cap:
            deduped = deduped[:preprocess_event_cap]

        # 处理空事件列表的情况（使用自环作为占位符）
        if len(deduped) == 0:
            subj2events[e] = [(e, 0, e)]  # (self, relation=0, self) 自环
        else:
            subj2events[e] = deduped

    return subj2events


# 从事件列表构建同构图（DGL 格式）

def build_graph_from_events(events: List[Tuple[int,int,int]]) -> dgl.DGLGraph:
    """
    从事件列表构建同构图
    构建一个同构图，边类型存储在edata['type']中，节点携带ndata['id']（全局实体ID）

    Args:
        events (List[Tuple[int,int,int]]): 三元组事件列表，每个元素为(s, r, o)格式

    Returns:
        dgl.DGLGraph: 构建的同构图，包含节点特征和边特征
    """
    # ========== 第一阶段：收集并索引所有节点 ==========
    nodes = set()
    for s, r, o in events:
        nodes.add(s)   # 添加头实体
        nodes.add(o)   # 添加尾实体
    
    # 排序节点列表，保证构建结果的一致性
    nodes = sorted(list(nodes))
    
    # 创建全局实体 ID 到局部索引的映射（局部索引从 0 开始）
    global2local = {nid: i for i, nid in enumerate(nodes)}

    # ========== 处理空事件列表的特殊情况 ==========
    if len(events) == 0:
        # 创建空图（无节点无边）
        g = dgl.graph(([], []), num_nodes=len(nodes))
        # 设置空的节点特征
        g.ndata['id'] = torch.tensor(nodes, dtype=torch.int64) if nodes else torch.zeros((0,), dtype=torch.int64)
        g.ndata['norm'] = torch.ones((len(nodes), 1))
        g.edata['type'] = torch.zeros((0,), dtype=torch.int64)
        return g

    # ========== 第二阶段：构建边列表 ==========
    # 源节点列表：通过全局 ID 映射到局部索引
    src = [global2local[s] for (s, _, o) in events]
    # 目标节点列表
    dst = [global2local[o] for (s, _, o) in events]
    # 边类型列表（关系 ID）
    ety = [r for (_, r, _) in events]

    # ========== 第三阶段：创建 DGL 图 ==========
    g = dgl.graph((
        torch.tensor(src, dtype=torch.int64),   # 源节点张量
        torch.tensor(dst, dtype=torch.int64)     # 目标节点张量
    ), num_nodes=len(nodes))                     # 指定节点数量
    
    # 设置边类型特征（关系 ID）
    g.edata['type'] = torch.tensor(ety, dtype=torch.int64)
    # 设置节点 ID 特征（全局实体 ID）
    g.ndata['id'] = torch.tensor(nodes, dtype=torch.int64)

    # ========== 第四阶段：计算 Laplacian 归一化系数 ==========
    # 计算每个节点的入度（指向该节点的边数）
    indeg = g.in_degrees().float().clamp(min=1.0)  # clamp 防止除零
    # 计算归一化系数：1/sqrt(入度)，用于图卷积时的对称归一化
    g.ndata['norm'] = (1.0 / torch.sqrt(indeg)).unsqueeze(-1)
    
    return g


# 保存时间切片的图数据到二进制文件
# 
# 保存内容：
#   - 图结构：节点、边及其特征
#   - 辅助信息：主体 ID 列表
# 
# 文件格式：.bin 二进制文件，可被 dgl.load_graphs 加载
def save_time_slice_graphs(save_dir: str, t_idx: int, graphs: List[dgl.DGLGraph], subject_ids: List[int]):
    """
    保存时间切片的图数据

    将指定时间片的所有图数据保存到二进制文件中，包括图结构和辅助信息。
    处理空图列表的特殊情况，避免DGL保存时的错误。

    Args:
        save_dir (str): 保存目录路径，用于存储图数据文件
        t_idx (int): 时间片索引，作为文件名的一部分
        graphs (List[dgl.DGLGraph]): 要保存的图列表，每个图对应一个实体
        subject_ids (List[int]): 对应的主体ID列表，与graphs一一对应
    """
    # 构建保存文件路径：save_dir/graph_{t_idx}.bin
    path = os.path.join(save_dir, f'graph_{t_idx}.bin')
    
    # 辅助数据字典：存储主体 ID 列表
    aux = {'subject_ids': torch.tensor(subject_ids, dtype=torch.int64)}

    # ========== 处理空图列表的特殊情况 ==========
    if not graphs:
        # 创建一个空图以避免 dgl.save_graphs 出错
        empty_g = dgl.graph(([], []), num_nodes=0)
        empty_g.ndata['id'] = torch.zeros((0,), dtype=torch.int64)     # 空的节点 ID
        empty_g.ndata['norm'] = torch.zeros((0, 1))                     # 空的归一化系数
        empty_g.edata['type'] = torch.zeros((0,), dtype=torch.int64)    # 空的边类型
        graphs = [empty_g]

    # 使用 DGL 的 save_graphs 保存图数据和辅助信息
    dgl.save_graphs(path, graphs, aux)


# 从 stat.txt 文件加载数据集统计信息
# 
# stat.txt 文件格式：每行一个字段，或 TAB 分隔
#   - parts[0]: 实体总数
#   - parts[1]: 关系总数
def load_dataset_stats(data_root: str, dataset_name: str):
    """
    从stat.txt文件加载数据集统计信息

    Args:
        data_root: 数据根目录
        dataset_name: 数据集名称

    Returns:
        tuple: (num_entities, num_relations)
    """
    # 构建 stat.txt 文件路径
    stat_path = os.path.join(data_root, dataset_name, 'stat.txt')
    
    # 检查文件是否存在
    if os.path.exists(stat_path):
        with open(stat_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            # 尝试 TAB 分隔
            parts = content.split('\t')
            if len(parts) >= 2:
                num_entities = int(parts[0].strip())
                num_relations = int(parts[1].strip())
                print(f"Loaded stats from stat.txt: entities={num_entities}, relations={num_relations}")
                return num_entities, num_relations
    
    # 文件不存在或格式错误，返回 None
    return None, None


# 主处理函数：处理数据集的图预处理，支持训练集、验证集和测试集
# 
# 处理流程：
#   1. 加载数据统计信息（实体数、关系数）
#   2. 按顺序处理训练集、验证集、测试集
#   3. 每个划分使用全局时间索引，确保时序连续性
#   4. 每个划分复用前一个划分的历史记录
def process_dataset_graphs(
    dataset_name: str,
    data_root: str,
    save_root: str,
    history_window: int = 5,
    preprocess_event_cap: int = None,
    process_train: bool = True,
    process_test: bool = True,
):
    """
    处理数据集的图预处理，支持训练集和测试集分别处理

    Args:
        dataset_name (str): 数据集名称，用于定位数据文件和保存路径
        data_root (str): 数据根目录，包含原始数据文件
        save_root (str): 保存根目录，用于存储处理后的图数据
        preprocess_event_cap (int): 预处理阶段的安全上限
        history_window (int): 历史时间窗口大小，默认5
        process_train (bool): 是否处理训练集，默认True
        process_test (bool): 是否处理测试集，默认True
    """
    # 构建数据集目录路径
    ds_dir = os.path.join(data_root, dataset_name)

    # 从 stat.txt 加载实体数和关系数
    num_entities, num_rels = load_dataset_stats(data_root, dataset_name)

    # 检查是否成功加载统计信息
    if num_rels is None:
        raise ValueError(f"Cannot load stats from stat.txt for dataset {dataset_name}. Please ensure stat.txt exists in {ds_dir}")

    print(f'[{dataset_name}] Processing with num_relations={num_rels}, global time indexing')

    # 全局时间索引起点（用于跨划分的时序连续性）
    latest_t = 0
    # 训练集处理后的历史上下文（将传递给验证集和测试集）
    train_history_context = None

    # ========== 处理训练集 ==========
    if process_train:
        train_path = os.path.join(ds_dir, 'train.txt')
        if os.path.exists(train_path):
            print(f'Processing training set...')
            # 构建训练集保存目录
            train_save_dir = os.path.join(save_root, dataset_name, 'graph_snapshots_train')
            os.makedirs(train_save_dir, exist_ok=True)
            
            # 加载训练集四元组数据
            train_quads = load_quadruples(train_path)
            
            # 处理训练集数据
            latest_t, train_history_context = _process_data_split(
                train_quads, num_rels, history_window, train_save_dir,
                dataset_name, 'train', preprocess_event_cap=preprocess_event_cap,
                initial_history=None, latest_t=latest_t,
            )
            print(f'Training set processed, latest_t={latest_t}')

    # ========== 处理验证集 ==========
    valid_path = os.path.join(ds_dir, 'valid.txt')
    if os.path.exists(valid_path):
        print(f'Processing valid set (continuing from latest_t={latest_t})...')
        # 构建验证集保存目录
        valid_save_dir = os.path.join(save_root, dataset_name, 'graph_snapshots_valid')
        os.makedirs(valid_save_dir, exist_ok=True)
        
        # 加载验证集数据
        valid_quads = load_quadruples(valid_path)

        # 验证集的历史来自于训练集的最后若干时间片
        initial_history = train_history_context[-history_window:] if train_history_context and len(train_history_context) >= history_window else train_history_context

        # 处理验证集
        latest_t, valid_history_context = _process_data_split(
            valid_quads, num_rels, history_window, valid_save_dir,
            dataset_name, 'valid', preprocess_event_cap=preprocess_event_cap,
            initial_history=initial_history, latest_t=latest_t,
        )
        print(f'Valid set processed, latest_t={latest_t}')
        
        # 将验证集的历史上下文赋值给 train_history_context（供测试集使用）
        train_history_context = valid_history_context

    # ========== 处理测试集 ==========
    if process_test:
        test_path = os.path.join(ds_dir, 'test.txt')
        if os.path.exists(test_path):
            print(f'Processing test set (continuing from latest_t={latest_t})...')
            # 构建测试集保存目录
            test_save_dir = os.path.join(save_root, dataset_name, 'graph_snapshots_test')
            os.makedirs(test_save_dir, exist_ok=True)
            
            # 加载测试集数据
            test_quads = load_quadruples(test_path)

            # 测试集的历史来自于验证集（或训练集）
            initial_history = train_history_context[-history_window:] if train_history_context and len(train_history_context) >= history_window else train_history_context

            # 处理测试集
            _process_data_split(
                test_quads, num_rels, history_window, test_save_dir,
                dataset_name, 'test', preprocess_event_cap=preprocess_event_cap,
                initial_history=initial_history, latest_t=latest_t,
            )
            print(f'Test set processed with global time indexing')


# 核心数据处理函数：遍历时间快照，为每个查询实体构建历史图
# 
# 处理流程：
#   1. 按时间分组四元组数据
#   2. 对每个时间步，收集历史窗口内的三元组
#   3. 构建每个主体的事件列表（直接事件 + 邻居事件）
#   4. 将事件列表转换为 DGL 图
#   5. 保存图数据到文件
# 
# 全局时间索引机制：
#   - 确保训练集、验证集、测试集的时间连续性
#   - 每个时间步的图保存为 graph_{global_time_idx}.bin
def _process_data_split(
    quads: np.ndarray,
    num_rels: int,
    history_window: int,
    save_dir: str,
    dataset_name: str,
    split_name: str,
    preprocess_event_cap: int = None,
    initial_history: List[List[Tuple[int, int, int]]] = None,  # 前一个划分的最后若干时间片
    latest_t: int = 0,                                         # 全局时间索引起点
):
    """
    处理单个数据分割（训练集或测试集），使用全局时间索引
    initial_history: 来自上一个数据集（如训练集）的最后几个时间片的三元组列表
    latest_t: 全局时间索引起点

    Args:
        quads (np.ndarray): 四元组数据数组，形状为(N, 4)，格式为[head, rel, tail, time]
        num_rels (int): 关系数量，用于计算逆关系偏移
        max_events_per_subject (int): 每个主体的最大事件数量限制
        history_window (int): 历史时间窗口大小
        save_dir (str): 图数据保存目录
        dataset_name (str): 数据集名称，用于日志输出
        split_name (str): 数据分割名称（'train' 或 'test'）
        initial_history (List[List[Tuple[int,int,int]]], optional): 初始历史上下文，用于跨分割的历史延续
        latest_t (int): 全局时间索引起点

    Returns:
        new_latest_t: 更新后的全局时间索引
        history_context: 该分割的完整历史上下文（用于传递给下一个分割）
    """
    # 按时间分组四元组数据
    times, time2triples = split_by_time(quads)

    # 输出处理信息
    print(f'[{dataset_name}-{split_name}] unique times: {len(times)}, history_window: {history_window}, global latest_t: {latest_t}')

    # ========== 遍历每个时间片进行处理 ==========
    for i, ts in enumerate(times):
        # 计算全局时间索引 = 起始时间 + 局部索引
        global_time_idx = latest_t + i
        
        # 记录开始时间，用于性能监控
        start_time = time.time()

        # ========== 构建当前时刻的完整历史列表 ==========
        # 目标：收集 [global_time_idx - history_window, global_time_idx) 范围内的历史
        historical_triples = []  # 存储历史三元组列表

        # 遍历历史窗口范围
        for j in range(max(0, global_time_idx - history_window), global_time_idx):
            # 情况1：j 在当前数据分割的时间范围内
            if j >= latest_t:
                local_idx = j - latest_t  # 计算在当前分割中的局部索引
                if local_idx < len(times):
                    hist_ts = times[local_idx]
                    historical_triples.append(time2triples[int(hist_ts)])
            # 情况2：j 在前一个分割的时间范围内，需要从 initial_history 获取
            elif initial_history and (j - latest_t + len(initial_history)) >= 0:
                hist_idx = j - latest_t + len(initial_history)
                if hist_idx < len(initial_history):
                    historical_triples.append(initial_history[hist_idx])

        # 反转历史顺序：最近的时间片排在前面
        # 这样在事件选择时优先考虑最近的事件
        historical_triples.reverse()

        # 获取当前时间片的实际三元组
        current_triples = time2triples[int(ts)]
        
        # 输出进度信息
        print(f'Processing {split_name} t={i} (original_ts={ts}) with {len(current_triples)} current triples, {len(historical_triples)} historical slices...')

        # ========== 跳过过大的时间片（防止内存溢出）==========
        if len(current_triples) > 10000:
            print(f'  Warning: t={i} has {len(current_triples)} triples, which is very large. Skipping...')
            save_time_slice_graphs(save_dir, i, [], [])
            continue

        try:
            # ========== 构建每个主体的事件列表 ==========
            subj2events = build_subject_event_lists(
                historical_triples=historical_triples,
                current_triples=current_triples,
                num_rels=num_rels,
                preprocess_event_cap=preprocess_event_cap,
            )
            print(f'  Built event lists for {len(subj2events)} subjects from historical data')

            # ========== 将事件列表转换为 DGL 图 ==========
            graphs = []   # 存储构建的图
            subj_ids = [] # 存储对应的主体 ID

            for j, (subj, evs) in enumerate(subj2events.items()):
                # 每处理 50 个主体输出一次进度
                if j % 50 == 0 and j > 0:
                    elapsed = time.time() - start_time
                    print(f'  Processing subject {j}/{len(subj2events)} (elapsed: {elapsed:.1f}s)...')

                    # 如果处理时间超过 5 分钟，跳出循环保存部分结果
                    if elapsed > 300:
                        print(f'  Timeout reached for t={i}, saving partial results...')
                        break

                # 从事件列表构建图
                g = build_graph_from_events(evs)
                graphs.append(g)
                subj_ids.append(subj)

            # ========== 保存当前时间片的图数据 ==========
            # 使用全局时间索引作为文件名
            save_time_slice_graphs(save_dir, global_time_idx, graphs, subj_ids)
            
            # 记录文件路径
            graph_file = os.path.join(save_dir, f"graph_{global_time_idx}.bin")
            elapsed = time.time() - start_time
            print(f'{split_name} t={global_time_idx} (original_ts={ts}) | subjects={len(graphs)} saved: {graph_file} (took {elapsed:.1f}s)')

            # ========== 定期垃圾回收 ==========
            if i % 5 == 0:
                gc.collect()

        except Exception as e:
            # 处理异常情况
            print(f'Error processing {split_name} t={i}: {e}')
            # 保存空图以保持索引连续性
            save_time_slice_graphs(save_dir, i, [], [])
            continue

    print(f'Total {len(times)} {split_name} time slices processed and saved.')

    # ========== 收集历史上下文（供下一个分割使用）==========
    times, time2triples = split_by_time(quads)  # 重新获取时间分组
    # 按时间顺序收集所有时间片的三元组
    history_context = [time2triples[ts] for ts in sorted(time2triples.keys())]

    # 更新全局时间索引
    new_latest_t = latest_t + len(times)
    
    return new_latest_t, history_context


# 命令行入口函数
def main():
    """
    主函数：解析命令行参数并处理数据集
    """
    # 创建命令行参数解析器
    ap = argparse.ArgumentParser(description='时序知识图谱历史数据预处理工具')
    
    # 添加命令行参数
    ap.add_argument('--dataset', type=str, required=True, help='数据集名称，例如 YAGO 或 WIKI')
    ap.add_argument('--data-root', type=str, default='./data', help='数据根目录')
    ap.add_argument('--save-root', type=str, default='./data', help='保存根目录')
    ap.add_argument('--history-window', type=int, default=8, help='RGCN预处理时使用的历史时间片窗口大小')
    ap.add_argument('--preprocess-event-cap', type=int, default=None,
                   help='预处理阶段的安全上限，仅用于防止极端大图；不是实验主超参数')
    ap.add_argument('--process-train', action='store_true', default=True, help='处理训练集')
    ap.add_argument('--process-test', action='store_true', default=True, help='处理测试集')
    ap.add_argument('--train-only', action='store_true', help='仅处理训练集')
    ap.add_argument('--test-only', action='store_true', help='仅处理测试集')
    
    # 解析命令行参数
    args = ap.parse_args()

    # ========== 根据参数确定处理模式 ==========
    # 如果不是仅测试集，则处理训练集
    process_train = not args.test_only
    # 如果不是仅训练集，则处理测试集
    process_test = not args.train_only

    # 输出处理模式信息
    if args.train_only:
        print("仅处理训练集")
    elif args.test_only:
        print("仅处理测试集")
    else:
        print("处理训练集和测试集")

    # ========== 调用核心处理函数 ==========
    process_dataset_graphs(
        dataset_name=args.dataset,
        data_root=args.data_root,
        save_root=args.save_root,
        history_window=args.history_window,
        preprocess_event_cap=args.preprocess_event_cap,
        process_train=process_train,
        process_test=process_test,
    )


# 脚本入口点：当作为主程序运行时执行 main 函数
if __name__ == '__main__':
    main()
