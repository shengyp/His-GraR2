

"""
时序知识图谱工具函数库

此模块提供时序知识图谱处理的核心工具函数，包括：
1. 数据加载和预处理
2. 图构建和操作
3. 评测指标计算和过滤
4. 时间片数据处理
5. 混合精度训练支持

主要功能：
- 加载四元组数据（实体-关系-实体-时间戳）
- 按时间分割数据为快照
- 构建DGL图结构
- 评测排名计算和过滤
- 自动混合精度训练支持
"""

import numpy as np
import torch
import dgl
import os
import pickle
from tqdm import tqdm
from collections import defaultdict
from typing import Optional

try:
    from torch.cuda.amp import autocast as _amp_autocast
except Exception:
    _amp_autocast = None

class _NullContext:
    """
    空上下文管理器，用于在不支持AMP时提供兼容接口
    """
    def __enter__(self): return self
    def __exit__(self, exc_type, exc_val, exc_tb): return False

class autocast_if_available:
    """
    条件自动混合精度上下文管理器

    根据CUDA可用性和AMP支持情况，自动选择是否启用混合精度训练。
    当不支持AMP时，使用空上下文管理器保持接口兼容性。
    """
    def __init__(self, enabled: Optional[bool] = None):
        """
        初始化混合精度上下文管理器

        Args:
            enabled (bool, optional): 是否启用混合精度。如果为None，则自动检测CUDA可用性
        """
        if enabled is None:
            enabled = torch.cuda.is_available()  # 自动检测CUDA是否可用
        self._enabled = bool(enabled) and (_amp_autocast is not None)  # 检查AMP是否可用
        # 根据是否启用选择相应的上下文管理器
        self._ctx = _amp_autocast(enabled=True) if self._enabled else _NullContext()

    def __enter__(self):
        """进入上下文管理器"""
        return self._ctx.__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出上下文管理器"""
        return self._ctx.__exit__(exc_type, exc_val, exc_tb)
# ---------------------------------------------------------------------

def _neg_inf_like(x: torch.Tensor) -> torch.Tensor:
    """
    生成与输入张量形状相同的负无穷大值

    用于评测过滤时，将不应该预测的实体得分设为负无穷大。
    自动处理不同数据类型，包括float16的特殊情况。

    Args:
        x (torch.Tensor): 参考张量，用于确定形状、设备和数据类型

    Returns:
        torch.Tensor: 与x具有相同形状、设备和数据类型的负无穷大张量
    """
    if not x.is_floating_point():
        x = x.to(torch.float32)  # 转换为浮点类型以支持无穷大值

    dtype = x.dtype
    if dtype == torch.float16:
        # float16的最小值太大，使用固定值-3e4作为负无穷大
        return torch.tensor(-3e4, dtype=dtype, device=x.device)
    else:
        # 对于其他浮点类型，使用该类型的理论最小值的一半
        finfo = torch.finfo(dtype)
        return torch.tensor(finfo.min / 2, dtype=dtype, device=x.device)

def sort_and_rank(score, target):
    """
    对预测分数进行排序并计算排名

    Args:
        score (torch.Tensor): 预测分数矩阵 [batch_size, num_entities]
        target (torch.Tensor): 真实目标实体ID [batch_size]

    Returns:
        torch.Tensor: 每个样本中真实目标的排名 [batch_size]
    """
    # 对分数进行降序排序，返回排序后的索引
    _, indices = torch.sort(score, dim=1, descending=True)
    # 找到真实目标在排序后索引中的位置（即排名）
    indices = torch.nonzero(indices == target.view(-1, 1))
    indices = indices[:, 1].view(-1)  # 提取排名列
    return indices

def sort_and_rank_filter(batch_a, batch_r, score, target, all_ans):
    """
    带过滤的排序和排名计算

    在计算排名前，先过滤掉不应该预测的实体（即训练集中已存在的三元组）。

    Args:
        batch_a (torch.Tensor): 批次中的头部实体ID
        batch_r (torch.Tensor): 批次中的关系ID
        score (torch.Tensor): 预测分数矩阵 [batch_size, num_entities]
        target (torch.Tensor): 真实目标实体ID [batch_size]
        all_ans (dict): 过滤答案字典，格式为 {head: {rel: set(tail)}}

    Returns:
        torch.Tensor: 过滤后的排名 [batch_size]
    """
    for i in range(len(batch_a)):
        ans = target[i]  # 当前样本的真实答案
        # 获取该(head, rel)对在训练集中出现过的所有tail实体
        b_multi = list(all_ans[batch_a[i].item()][batch_r[i].item()])
        ground = score[i][ans]  # 保存真实答案的分数

        # 将训练集中出现过的tail实体分数设为负无穷大（过滤掉）
        score[i][b_multi] = ground.new_tensor(_neg_inf_like(ground))
        score[i][ans] = ground  # 恢复真实答案的分数

    # 对过滤后的分数进行排序和排名计算
    _, indices = torch.sort(score, dim=1, descending=True)
    indices = torch.nonzero(indices == target.view(-1, 1))
    indices = indices[:, 1].view(-1)
    return indices

def filter_score_rhe_online(test_triples, score, all_data_by_time, time_idx, num_rels):
    """
    基于当前时间片的在线实体过滤

    只过滤当前时间片中同时发生的三元组，避免预测已存在的事实。
    支持正向关系和逆向关系的过滤。

    Args:
        test_triples (torch.Tensor): 测试三元组 [batch_size, 3] (head, rel, tail)
        score (torch.Tensor): 预测分数 [batch_size, num_entities]
        all_data_by_time (list): 按时间片组织的数据，每个元素是一个时间片的三元组列表
        time_idx (int): 当前时间片索引
        num_rels (int): 关系数量（不含逆向关系）
    """
    # 检查输入参数的有效性
    if all_data_by_time is None or time_idx >= len(all_data_by_time):
        return score  # 数据无效，直接返回原分数

    # 确保分数张量是浮点类型
    if not score.is_floating_point():
        score = score.float()

    neg_inf = _neg_inf_like(score)  # 获取负无穷大值
    tt_cpu = test_triples.detach().cpu()  # 将测试三元组移至CPU
    B = tt_cpu.shape[0]  # 批次大小

    # 获取当前时间片的数据
    current_slice = all_data_by_time[time_idx]
    if current_slice is None or len(current_slice) == 0:
        return score  # 当前时间片没有数据，返回原分数

    # 构建(head, rel) -> objects的映射，用于过滤
    hr_to_objects = {}
    for triple in current_slice:
        h, r, t = int(triple[0]), int(triple[1]), int(triple[2])

        # 添加正向关系 (h, r) -> t
        key = (h, r)
        if key not in hr_to_objects:
            hr_to_objects[key] = set()
        hr_to_objects[key].add(t)

        # 添加逆向关系 (t, r+num_rels) -> h
        if r < num_rels:  # 只为正向关系添加逆向映射
            inv_key = (t, r + num_rels)
            if inv_key not in hr_to_objects:
                hr_to_objects[inv_key] = set()
            hr_to_objects[inv_key].add(h)

    # 对每个测试样本进行过滤
    for i in range(B):
        h, r, t = tt_cpu[i]
        h_item, r_item, t_item = int(h), int(r), int(t)

        # 检查当前(head, rel)对是否有需要过滤的对象
        key = (h_item, r_item)
        if key in hr_to_objects:
            filter_objects = hr_to_objects[key].copy()
            filter_objects.discard(t_item)  # 移除真实的tail（不应该过滤自己）

            # 如果有需要过滤的对象，将它们的分数设为负无穷大
            if filter_objects:
                filter_ids = list(filter_objects)
                idx = torch.as_tensor(filter_ids, device=score.device, dtype=torch.long)
                # 确保索引在有效范围内
                idx = idx[(idx >= 0) & (idx < score.shape[1])]
                if idx.numel() > 0:
                    score[i, idx] = neg_inf  # 过滤掉这些预测

    return score

def filter_score(test_triples, score, all_ans):
    """
    全局实体过滤函数

    过滤掉训练集中出现过的所有(head, rel, tail)三元组，
    确保不会预测已知的事实。

    Args:
        test_triples (torch.Tensor): 测试三元组 [batch_size, 3] (head, rel, tail)
        score (torch.Tensor): 预测分数 [batch_size, num_entities]
        all_ans (dict): 全局答案字典，格式为 {head: {rel: set(tail)}}
    """
    if all_ans is None:
        return score  # 无过滤数据，直接返回原分数

    if not score.is_floating_point():
        score = score.float()  # 确保分数是浮点类型

    neg_inf = _neg_inf_like(score)  # 获取负无穷大值
    tt_cpu = test_triples.detach().cpu()  # 将三元组移至CPU
    B = tt_cpu.shape[0]  # 批次大小

    for i in range(B):
        h, r, t = tt_cpu[i]
        h_item, r_item, t_item = int(h), int(r), int(t)

        # 检查该(head, rel)对是否有对应的答案
        if h_item in all_ans and r_item in all_ans[h_item]:
            cand = all_ans[h_item][r_item]  # 获取所有可能的tail实体

            # 如果真实答案是唯一的，直接跳过（避免过滤自己）
            if t_item in cand and len(cand) == 1:
                continue

            # 获取除真实答案外的所有候选答案
            ids = [x for x in cand if x != t_item]
            if not ids:
                continue

            # 将这些候选答案的分数设为负无穷大
            idx = torch.as_tensor(ids, device=score.device, dtype=torch.long)
            idx = idx[(idx >= 0) & (idx < score.shape[1])]  # 确保索引有效
            if idx.numel() > 0:
                score[i, idx] = neg_inf

    return score


def filter_score_r_rhe_online(test_triples, score, all_data_by_time, time_idx, num_rels):
    """
    关系预测的在线过滤函数

    过滤当前时间片中已存在的(head, tail)对的所有关系，
    用于关系预测任务的公平评测。

    Args:
        test_triples (torch.Tensor): 测试三元组 [batch_size, 3] (head, rel, tail)
        score (torch.Tensor): 关系预测分数 [batch_size, num_relations*2]
        all_data_by_time (list): 按时间片组织的数据
        time_idx (int): 当前时间片索引
        num_rels (int): 正向关系数量
    """
    # 检查输入参数有效性
    if all_data_by_time is None or time_idx >= len(all_data_by_time):
        return score

    if not score.is_floating_point():
        score = score.float()

    neg_inf = _neg_inf_like(score)
    tt_cpu = test_triples.detach().cpu()
    B = tt_cpu.shape[0]

    # 获取当前时间片数据
    current_slice = all_data_by_time[time_idx]
    if current_slice is None or len(current_slice) == 0:
        return score

    # 构建(head, tail) -> relations的映射
    ht_to_relations = {}
    for triple in current_slice:
        h, r, t = int(triple[0]), int(triple[1]), int(triple[2])
        key = (h, t)  # head-tail对作为键
        if key not in ht_to_relations:
            ht_to_relations[key] = set()
        ht_to_relations[key].add(r)  # 记录该head-tail对的所有关系

    # 对每个测试样本进行关系过滤
    for i in range(B):
        h, r, t = tt_cpu[i]
        h_item, r_item, t_item = int(h), int(r), int(t)

        # 检查当前(head, tail)对是否有需要过滤的关系
        key = (h_item, t_item)
        if key in ht_to_relations:
            filter_relations = ht_to_relations[key].copy()
            filter_relations.discard(r_item)  # 移除真实关系（不应该过滤自己）

            # 如果有需要过滤的关系，将它们的分数设为负无穷大
            if filter_relations:
                filter_ids = list(filter_relations)
                idx = torch.as_tensor(filter_ids, device=score.device, dtype=torch.long)
                idx = idx[(idx >= 0) & (idx < score.shape[1])]  # 确保索引有效
                if idx.numel() > 0:
                    score[i, idx] = neg_inf

    return score

def filter_score_r(test_triples, score, all_ans):
    """
    全局关系过滤函数

    过滤掉训练集中出现过的所有(head, tail, rel)三元组，
    用于关系预测任务的公平评测。

    Args:
        test_triples (torch.Tensor): 测试三元组 [batch_size, 3] (head, rel, tail)
        score (torch.Tensor): 关系预测分数 [batch_size, num_relations*2]
        all_ans (dict): 全局答案字典，格式为 {head: {tail: set(rel)}}
    """
    if all_ans is None:
        return score
    if not score.is_floating_point():
        score = score.float()
    neg_inf = _neg_inf_like(score)
    tt_cpu = test_triples.detach().cpu()
    B = tt_cpu.shape[0]
    for i in range(B):
        h, r, t = tt_cpu[i]
        h_item, r_item, t_item = int(h), int(r), int(t)
        if h_item in all_ans and t_item in all_ans[h_item]:
            cand = all_ans[h_item][t_item]
            if r_item in cand and len(cand) == 1:
                continue
            ids = [x for x in cand if x != r_item]
            if not ids:
                continue
            idx = torch.as_tensor(ids, device=score.device, dtype=torch.long)
            idx = idx[(idx >= 0) & (idx < score.shape[1])]
            if idx.numel() == 0:
                continue
            score[i, idx] = neg_inf
    return score

def get_total_rank(test_triples, score, all_ans, eval_bz, rel_predict=0, all_data_by_time=None, time_idx=None, num_rels=None):
    """
    计算评测排名，支持多种过滤策略

    计算MRR (Mean Reciprocal Rank) 和 Hits@K，支持全局过滤和时间在线过滤。
    可用于实体预测(rel_predict=0)或关系预测(rel_predict=1)。

    Args:
        test_triples (list or numpy.ndarray): 测试三元组
        score (torch.Tensor): 预测分数 [num_triples, num_candidates]
        all_ans (dict): 全局过滤答案字典
        eval_bz (int): 评测批次大小
        rel_predict (int): 预测类型，0=实体预测，1=关系预测
        all_data_by_time (list): 按时间组织的数据，用于在线过滤
        time_idx (int): 时间索引，用于在线过滤
        num_rels (int): 关系数量，用于在线过滤

    Returns:
        tuple: (mrr_filter, mrr_raw, ranks_filter, ranks_raw)
            - mrr_filter (float): 过滤后的MRR
            - mrr_raw (float): 原始MRR
            - ranks_filter (list): 过滤后的排名列表
            - ranks_raw (list): 原始排名列表
    """
    num_triples = len(test_triples)
    n_batch = (num_triples + eval_bz - 1) // eval_bz  # 计算批次数
    rank_filter, rank = [], []  # 存储过滤后和原始的排名

    # 确定使用的过滤策略
    use_rhe_filtering = (all_data_by_time is not None and time_idx is not None and num_rels is not None)
    use_global_filtering = (all_ans is not None)
    
    # 分批次处理所有测试三元组
    for idx in range(n_batch):
        # 计算当前批次的起始和结束索引
        s, e = idx * eval_bz, min(num_triples, (idx + 1) * eval_bz)
        triples_batch = test_triples[s:e]  # 当前批次的三元组
        score_batch = score[s:e]           # 当前批次的预测分数

        if not score_batch.is_floating_point():
            score_batch = score_batch.float()  # 确保分数是浮点类型

        # 根据预测类型确定目标（实体或关系）
        target = triples_batch[:, 2] if rel_predict == 0 else triples_batch[:, 1]

        # 计算原始排名（无过滤）
        rank_batch = sort_and_rank(score_batch, target)
        rank.extend(rank_batch.cpu().numpy())

        # 根据过滤策略选择相应的过滤函数
        if use_rhe_filtering:
            # 使用时间在线过滤
            if rel_predict == 0:
                # 实体预测：过滤当前时间片的已知三元组
                score_batch_filter = filter_score_rhe_online(
                    triples_batch, score_batch.clone(), all_data_by_time, time_idx, num_rels
                )
            else:
                # 关系预测：过滤当前时间片的已知关系
                score_batch_filter = filter_score_r_rhe_online(
                    triples_batch, score_batch.clone(), all_data_by_time, time_idx, num_rels
                )
        elif use_global_filtering:
            # 使用全局过滤
            if rel_predict == 0:
                # 实体预测：过滤训练集中出现过的三元组
                score_batch_filter = filter_score(triples_batch, score_batch.clone(), all_ans)
            else:
                # 关系预测：过滤训练集中出现过的关系
                score_batch_filter = filter_score_r(triples_batch, score_batch.clone(), all_ans)
        else:
            # 无过滤
            score_batch_filter = score_batch.clone()

        # 计算过滤后的排名
        rank_batch_filter = sort_and_rank(score_batch_filter, target)
        rank_filter.extend(rank_batch_filter.cpu().numpy())
    
    # 计算最终的评测指标
    rank = np.array(rank); rank_filter = np.array(rank_filter)
    mrr = np.mean(1.0 / (rank + 1))              # 原始MRR
    mrr_filter = np.mean(1.0 / (rank_filter + 1)) # 过滤后MRR

    return mrr_filter, mrr, rank_filter.tolist(), rank.tolist()

def stat_ranks(rank_list, method):
    """
    统计排名指标

    计算MRR和Hits@K指标，支持多种输入格式。

    Args:
        rank_list (list): 排名列表的列表
        method (str): 方法名称，用于日志输出

    Returns:
        tuple: (mrr, hit_values)
            - mrr (torch.Tensor): 平均倒数排名
            - hit_values (list): Hits@1, Hits@3, Hits@10的值
    """
    hits = [1, 3, 10]  # 评测的Hits@K指标
    all_ranks = []

    # 收集所有排名数据，支持多种输入格式
    for ranks in rank_list:
        if isinstance(ranks, torch.Tensor):
            all_ranks.extend(ranks.cpu().numpy().tolist())
        elif isinstance(ranks, np.ndarray):
            all_ranks.extend(ranks.tolist())
        elif isinstance(ranks, list):
            all_ranks.extend(ranks)
        else:
            all_ranks.append(ranks)

    # 计算MRR和Hits@K
    total_rank = torch.tensor(all_ranks, dtype=torch.float32)
    mrr = torch.mean(1.0 / (total_rank + 1))  # 平均倒数排名

    hit_values = []
    for hit in hits:
        # 计算Hits@hit：真实答案排名小于hit的比例
        avg_count = torch.mean((total_rank < hit).float())
        hit_values.append(avg_count.item())

    return mrr, hit_values


def build_sub_graph(num_nodes, num_rels, triples, use_cuda, gpu):
    """
    构建子图（带自环）

    构建包含自环边的图，用于RGCN训练。

    Args:
        num_nodes (int): 节点数量
        num_rels (int): 关系数量
        triples (torch.Tensor): 三元组 [num_triples, 3] (head, rel, tail)
        use_cuda (bool): 是否使用CUDA
        gpu (int): GPU设备ID

    Returns:
        dgl.DGLGraph: 构建的图
    """
    def comp_deg_norm(g):
        """计算度归一化因子（基于入度）"""
        in_deg = g.in_degrees(range(g.number_of_nodes())).float()
        in_deg[torch.nonzero(in_deg == 0).view(-1)] = 1  # 避免除零
        norm = 1.0 / in_deg
        return norm

    # 创建空图并添加节点
    g = dgl.DGLGraph()
    g.add_nodes(num_nodes)

    # 添加边
    src, rel, dst = triples.transpose()
    g.add_edges(src, dst)

    # 计算并设置归一化因子
    norm = comp_deg_norm(g)
    g.ndata.update({'norm': norm.view(-1, 1)})

    # 设置边类型
    g.edata['type'] = torch.LongTensor(rel)

    # 添加自环边
    g = dgl.add_self_loop(g)

    # 移至GPU（如果需要）
    if use_cuda:
        g.ndata.update({k: v.cuda(gpu) for k, v in g.ndata.items()})
        g.edata.update({k: v.cuda(gpu) for k, v in g.edata.items()})

    return g

def build_graph(num_nodes, num_rels, triples, use_cuda=False, gpu=0):
    """
    构建双向图

    从三元组构建无向图，自动添加反向边和反向关系。

    Args:
        num_nodes (int): 节点数量
        num_rels (int): 正向关系数量
        triples (torch.Tensor): 三元组 [num_triples, 3] (head, rel, tail)
        use_cuda (bool): 是否使用CUDA
        gpu (int): GPU设备ID

    Returns:
        dgl.DGLGraph: 构建的双向图
    """
    # 解包三元组
    src, rel, dst = triples.transpose()

    # 添加反向边：(head, rel, tail) -> (tail, rel+num_rels, head)
    src, dst = np.concatenate((src, dst)), np.concatenate((dst, src))
    rel = np.concatenate((rel, rel + num_rels))  # 反向关系ID = 正向ID + num_rels

    # 创建DGL图
    g = dgl.graph((src, dst), num_nodes=num_nodes)

    # 设置边类型（包含正向和反向关系）
    g.edata['type'] = torch.LongTensor(rel)

    # 计算度归一化因子
    in_deg = g.in_degrees(range(g.number_of_nodes())).float()
    in_deg[torch.nonzero(in_deg == 0).view(-1)] = 1  # 避免除零
    norm = 1.0 / in_deg
    g.ndata['norm'] = norm.view(-1, 1)

    # 移至GPU
    if use_cuda:
        g = g.to(torch.device(f'cuda:{gpu}'))

    return g

def build_graphs_for_snapshots(train_list, num_nodes, num_rels, use_cuda=False, gpu=0):
    """
    为时间快照列表构建图

    为每个时间快照构建对应的图结构，用于时序图神经网络。

    Args:
        train_list (list): 时间快照列表，每个元素是一个时间片的 triples
        num_nodes (int): 节点数量
        num_rels (int): 关系数量
        use_cuda (bool): 是否使用CUDA
        gpu (int): GPU设备ID

    Returns:
        list: 图列表，与train_list一一对应，空快照对应None
    """
    graphs = []
    for snapshot in train_list:
        if len(snapshot) > 0:
            # 为非空快照构建图
            g = build_graph(num_nodes, num_rels, snapshot, use_cuda, gpu)
            graphs.append(g)
        else:
            # 空快照用None表示
            graphs.append(None)
    return graphs


def append_object(e1, e2, r, d):
    """
    向答案字典添加对象

    用于构建答案过滤字典的辅助函数。

    Args:
        e1: 第一个实体
        e2: 第二个实体
        r: 关系
        d: 答案字典
    """
    if not e1 in d: d[e1] = {}
    if not r in d[e1]: d[e1][r] = set()
    d[e1][r].add(e2)

def add_subject(e1, e2, r, d, num_rel):
    """
    添加主体到答案字典（用于逆向关系）

    Args:
        e1: 头实体
        e2: 尾实体
        r: 关系ID
        d: 答案字典
        num_rel: 正向关系数量
    """
    if not e2 in d: d[e2] = {}
    if not r+num_rel in d[e2]: d[e2][r+num_rel] = set()
    d[e2][r+num_rel].add(e1)

def add_object(e1, e2, r, d, num_rel):
    """
    添加对象到答案字典（用于正向关系）

    Args:
        e1: 头实体
        e2: 尾实体
        r: 关系ID
        d: 答案字典
        num_rel: 正向关系数量
    """
    if not e1 in d: d[e1] = {}
    if not r in d[e1]: d[e1][r] = set()
    d[e1][r].add(e2)

def load_all_answers_for_filter(total_data, num_rel, rel_p=False):
    """
    构建用于过滤评估的答案集合

    创建全局答案字典，用于评测时的负采样过滤。

    Args:
        total_data (list): 所有三元组数据
        num_rel (int): 关系数量（未使用）
        rel_p (bool): 是否为关系预测模式

    Returns:
        dict: 答案字典
            - 实体预测模式: {head: {rel: set(tail)}}
            - 关系预测模式: {head: {tail: set(rel)}}
    """
    def _append_object(e1, e2, r, d):
        """向答案字典添加条目"""
        if not e1 in d: d[e1] = {}
        if not r in d[e1]: d[e1][r] = set()
        d[e1][r].add(e2)

    all_ans = {}

    # 构建答案字典
    for triple in total_data:
        if rel_p:
            # 关系预测：head -> rel -> tail
            _append_object(triple[0], triple[1], triple[2], all_ans)
        else:
            # 正向关系：head -> rel -> tail
            _append_object(triple[0], triple[2], triple[1], all_ans)
            # 【修复】：添加逆向关系：tail -> rel + num_rel -> head
            _append_object(triple[2], triple[0], triple[1] + num_rel, all_ans)

    return all_ans

def load_all_answers_for_time_filter(total_data, num_rels, num_nodes, rel_p=False):
    all_ans_list = []
    all_snap = split_by_time(total_data)
    for t_idx in range(len(all_snap)):
        all_ans_t = {}
        for snap_idx in range(t_idx + 1):
            snap = all_snap[snap_idx]
            for triple in snap:
                if rel_p:
                    append_object(triple[0], triple[1], triple[2], all_ans_t)
                else:
                    append_object(triple[0], triple[2], triple[1], all_ans_t)
        all_ans_list.append(all_ans_t)
    return all_ans_list


def construct_snap(test_triples, num_nodes, num_rels, final_score, topk):
    """
    基于预测分数构造时间快照（实体预测）

    从预测分数中选择Top-K个候选实体，构造新的时间快照。

    Args:
        test_triples (torch.Tensor): 测试三元组 [batch_size, 3] (head, rel, tail)
        num_nodes (int): 节点数量
        num_rels (int): 关系数量
        final_score (torch.Tensor): 预测分数 [batch_size, num_nodes]
        topk (int): 选择Top-K个候选

    Returns:
        numpy.ndarray: 构造的时间快照 [batch_size*topk, 3] (head, rel, candidate_tail)
    """
    # 对分数进行降序排序，获取Top-K候选的索引
    sorted_score, sorted_idx = torch.sort(final_score, dim=1, descending=True)
    top_idx = sorted_idx[:, :topk]

    constructed_snap = []
    for i in range(len(test_triples)):
        h, r = test_triples[i][0], test_triples[i][1]  # 原始的head和relation
        for j in range(topk):
            t = top_idx[i][j].item()  # Top-K候选tail实体
            constructed_snap.append([h, r, t])

    return np.array(constructed_snap)

def construct_snap_r(test_triples, num_nodes, num_rels, final_r_score, topk):
    """
    基于预测分数构造时间快照（关系预测）

    从预测分数中选择Top-K个候选关系，构造新的时间快照。

    Args:
        test_triples (torch.Tensor): 测试三元组 [batch_size, 3] (head, rel, tail)
        num_nodes (int): 节点数量
        num_rels (int): 关系数量
        final_r_score (torch.Tensor): 关系预测分数 [batch_size, num_rels*2]
        topk (int): 选择Top-K个候选

    Returns:
        numpy.ndarray: 构造的时间快照 [batch_size*topk, 3] (head, candidate_rel, tail)
    """
    # 对关系分数进行降序排序，获取Top-K候选关系的索引
    sorted_score, sorted_idx = torch.sort(final_r_score, dim=1, descending=True)
    top_idx = sorted_idx[:, :topk]

    constructed_snap = []
    for i in range(len(test_triples)):
        h, t = test_triples[i][0], test_triples[i][2]  # 原始的head和tail
        for j in range(topk):
            r = top_idx[i][j].item()  # Top-K候选关系
            constructed_snap.append([h, r, t])

    return np.array(constructed_snap)

def get_total_number(inPath, fileName):
    """
    从stat文件获取实体和关系总数

    Args:
        inPath (str): 文件路径
        fileName (str): 文件名（通常是'stat.txt'）

    Returns:
        tuple: (num_entities, num_relations)
    """
    with open(os.path.join(inPath, fileName), 'r') as fr:
        for line in fr:
            line_split = line.split()
            return int(line_split[0]), int(line_split[1])

def _read_triplets_as_list(filename, load_time):
    """
    从文件读取三元组数据

    支持3列格式 (head, rel, tail) 和4列格式 (head, rel, tail, timestamp)。

    Args:
        filename (str): 数据文件路径
        load_time (bool): 是否加载时间戳

    Returns:
        list: 三元组列表，每个元素是 [h, r, t] 或 [h, r, t, ts]
    """
    if not os.path.exists(filename):
        return []

    l = []
    with open(filename, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue

            try:
                if len(parts) >= 4:
                    # 4列格式：包含时间戳
                    h, r, t, ts = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
                    l.append([h, r, t, ts])
                elif len(parts) == 3:
                    # 3列格式：不含时间戳
                    h, r, t = int(parts[0]), int(parts[1]), int(parts[2])
                    if load_time:
                        l.append([h, r, t, 0])  # 添加默认时间戳
                    else:
                        l.append([h, r, t])
                else:
                    continue  # 跳过格式错误的行
            except ValueError:
                continue  # 跳过无法解析的行

    return l

class Data:
    """
    数据集容器类

    存储知识图谱数据集的各个部分：训练集、验证集、测试集。

    Attributes:
        train (list): 训练数据
        valid (list): 验证数据
        test (list): 测试数据
        num_nodes (int): 实体数量
        num_rels (int): 关系数量
    """
    def __init__(self, train, valid, test, num_nodes, num_rels):
        self.train = train
        self.valid = valid
        self.test = test
        self.num_nodes = num_nodes
        self.num_rels = num_rels

def load_from_local(dir, dataset, load_time=True):
    """
    从本地目录加载知识图谱数据集

    Args:
        dir (str): 数据集根目录
        dataset (str): 数据集名称
        load_time (bool): 是否加载时间戳

    Returns:
        Data: 包含训练、验证、测试数据的数据集对象
    """
    # 构建文件路径
    train_path = os.path.join(dir, dataset, 'train.txt')
    valid_path = os.path.join(dir, dataset, 'valid.txt')
    test_path  = os.path.join(dir, dataset, 'test.txt')
    stat_path  = os.path.join(dir, dataset, 'stat.txt')

    # 读取统计信息
    with open(stat_path, 'r') as f:
        parts = f.readline().strip().split()
        if len(parts) < 2:
            raise ValueError(f"stat.txt 格式不正确：期望至少2列，实际: {parts}")
        num_nodes, num_rels = int(parts[0]), int(parts[1])

    # 加载各个数据集
    train = _read_triplets_as_list(train_path, load_time)
    valid = _read_triplets_as_list(valid_path, load_time)  # 若文件不存在，返回 []
    test  = _read_triplets_as_list(test_path,  load_time)

    return Data(train, valid, test, num_nodes, num_rels)

def load_data(dataset, bfs_level=3, relabel=False, load_time=False):
    """
    加载数据集的便捷函数

    Args:
        dataset (str): 数据集名称
        bfs_level (int): BFS层数（兼容性参数，未使用）
        relabel (bool): 是否重标记（兼容性参数，未使用）
        load_time (bool): 是否加载时间戳

    Returns:
        Data: 数据集对象
    """
    return load_from_local('./data', dataset, load_time)

def split_by_time(data):
    snapshot_list = []

    if data is None or len(data) == 0:
        return snapshot_list
    
    first_item = data[0]
    if hasattr(first_item, '__len__') and len(first_item) < 4:
        return [np.array([[triple[0], triple[1], triple[2]] for triple in data])]
    snapshots = defaultdict(list)
    for triple in data:
        time_stamp = triple[3]
        snapshots[time_stamp].append([triple[0], triple[1], triple[2]])
    sorted_times = sorted(snapshots.keys())
    for time_stamp in sorted_times:
        snapshot_list.append(np.array(snapshots[time_stamp]))
    if len(snapshot_list) > 0:
        try:
            nodes = [len(set(snap[:, 0]) | set(snap[:, 2])) for snap in snapshot_list]
            rels = [len(set(snap[:, 1])) for snap in snapshot_list]
            edges_per_snapshot = [len(snap) for snap in snapshot_list]
            

            entity_sets = [set(snap[:, 0]) | set(snap[:, 2]) for snap in snapshot_list]
            relation_sets = [set(snap[:, 1]) for snap in snapshot_list]
            
            total_entities = len(set().union(*entity_sets)) if entity_sets else 0
            total_relations = len(set().union(*relation_sets)) if relation_sets else 0
            
            avg_entity_coverage = np.mean([n / total_entities for n in nodes]) if total_entities > 0 else 0
            avg_relation_coverage = np.mean([r / (total_relations * 2) for r in rels]) if total_relations > 0 else 0
            
            print("# Sanity Check:  ave node num : {:.4f}, ave rel num : {:.4f}, snapshots num: {:04d}, "
                  "max edges num: {:04d}, min edges num: {:04d}, total entities: {:04d}, total relations: {:04d}, "
                  "avg entity coverage: {:.4f}, avg relation coverage: {:.4f}"
                  .format(np.average(nodes), np.average(rels), len(snapshot_list),
                          max(edges_per_snapshot), min(edges_per_snapshot),
                          total_entities, total_relations, avg_entity_coverage, avg_relation_coverage))
        except Exception as e:
            print(f"警告: 统计信息计算失败: {e}")
    else:
        print("警告: 没有时间片数据")
    return snapshot_list

# 兼容旧接口
def load_time_snapshot_graphs(dataset_name, time_idx, data_root="./data"):
    """
    加载时间快照图（兼容旧接口）

    从pickle文件中加载预构建的图快照，用于向后兼容。

    Args:
        dataset_name (str): 数据集名称
        time_idx (int): 时间索引
        data_root (str): 数据根目录

    Returns:
        dict or None: 实体图字典，如果文件不存在或加载失败则返回None
    """
    graph_file = os.path.join(data_root, dataset_name, 'graph_snapshots', f'graph_{time_idx}.pkl')
    if not os.path.exists(graph_file):
        return None
    try:
        with open(graph_file, 'rb') as f:
            entity_graphs = pickle.load(f)
        return entity_graphs
    except Exception as e:
        print(f"Warning: Failed to load graph snapshot {graph_file}: {e}")
        return None

if __name__ == '__main__':
    print("Unified utility module loaded successfully!")
