
from __future__ import annotations
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from agg_get_history import load_subject_history_data


def get_device(emb) -> torch.device:
    """
    获取嵌入向量所在设备（CPU 或 CUDA GPU）的辅助函数。
    这是为了统一处理不同类型的嵌入对象，确保后续操作在正确的设备上执行。
    
    参数:
        emb: 可以是 nn.Module（包含嵌入层）、nn.Parameter（可学习参数）或 torch.Tensor
        
    返回:
        torch.device: 嵌入向量所在的设备对象
    """
    # 如果是神经网络模块（如 nn.Embedding），遍历其所有参数
    # 返回第一个参数所在的设备（通常所有参数在同一设备）
    if isinstance(emb, nn.Module):
        for p in emb.parameters():
            return p.device
        # 如果模块没有参数（如空模型），默认返回 CPU
        return torch.device("cpu")
    # 如果已经是张量，直接返回其设备
    if isinstance(emb, torch.Tensor):
        return emb.device
    # 其他情况默认返回 CPU
    return torch.device("cpu")


def embed_lookup(emb, idx: torch.Tensor) -> torch.Tensor:
    """
    根据索引从嵌入表中查询对应的嵌入向量的统一接口。
    支持三种常见的嵌入表示方式，屏蔽底层差异。
    
    参数:
        emb: 嵌入表，支持 nn.Embedding、nn.Parameter 或普通 torch.Tensor
        idx: 要查询的索引张量，形状为 [N]
        
    返回:
        torch.Tensor: 查询到的嵌入向量，形状为 [N, embed_dim]

    """
    # 情况1: PyTorch 的嵌入层，直接调用其前向方法
    if isinstance(emb, nn.Embedding):
        return emb(idx)
    # 情况2: 可学习的参数矩阵，使用 index_select 按索引提取
    # index_select(dim, index) 表示在指定维度上按索引选择
    if isinstance(emb, nn.Parameter):
        return emb.index_select(0, idx)
    # 情况3: 普通张量，同样使用 index_select
    if isinstance(emb, torch.Tensor):
        return torch.index_select(emb, 0, idx)
    # 不支持的类型，抛出明确错误
    raise ValueError("Unsupported embedding type")


def batch_get_relation_context(triplets, query_entities, num_rels, rel_embeds, pool: str = 'mean'):
    """
    计算 f_ave(r_tq)：当前时间步每个查询实体的池化关系上下文。

    参数:
        triplets: 所有三元组，形状为 [num_triplets, 3]，每行为 (subject, relation, object)
        query_entities: 需要计算上下文的查询实体 ID 列表/张量
        num_rels: 关系总数（用于区分正向和反向关系）
        rel_embeds: 关系嵌入矩阵，形状为 [2*num_rels, embed_dim]
                    前 num_rels 个是原始关系，后 num_rels 个是反向关系
        pool: 池化方式，'mean' 表示平均池化，'max' 表示最大池化
        
    返回:
        torch.Tensor: 每个查询实体的关系上下文，形状为 [num_query_entities, embed_dim]
    """
    # 获取关系嵌入所在设备
    device = get_device(rel_embeds)
    # 获取嵌入维度（最后一个维度）
    embed_dim = rel_embeds.shape[-1]
    
    # 构建实体到关系的映射字典
    # key: 实体 ID，value: 该实体参与的所有关系 ID 集合
    entity_to_rels = defaultdict(set)
    
    # 确保 triplets 是 Python 列表格式，便于迭代
    # 如果是 PyTorch 张量则转换为列表
    triplet_list = triplets.tolist() if isinstance(triplets, torch.Tensor) else triplets
    
    # 遍历所有三元组，构建实体-关系映射
    for s, r, o in triplet_list:
        s, r, o = int(s), int(r), int(o)
        # 实体 s 作为头实体参与关系 r
        entity_to_rels[s].add(r)
        # 实体 o 作为尾实体参与关系 r，其反向关系 ID 为 r + num_rels
        # 这样可以区分"谁是关系的主体"
        entity_to_rels[o].add(r + num_rels)
    
    # 初始化输出张量，用于存储每个查询实体的关系上下文
    # 默认值为零向量（表示该实体没有任何历史关系）
    rel_contexts = torch.zeros(len(query_entities), embed_dim, device=device)
    
    # 统一 query_entities 为列表格式
    query_list = query_entities.tolist() if isinstance(query_entities, torch.Tensor) else list(query_entities)
    
    # 遍历每个查询实体
    for i, ent in enumerate(query_list):
        # 获取该实体关联的所有关系 ID
        rel_ids = entity_to_rels.get(int(ent))
        # 如果该实体没有任何关系关联，跳过（保持为零向量）
        if not rel_ids:
            continue
        
        # 将关系 ID 转换为张量
        rel_ids_tensor = torch.tensor(list(rel_ids), dtype=torch.long, device=device)
        # 查询关系嵌入
        rel_emb = embed_lookup(rel_embeds, rel_ids_tensor)
        
        # 根据池化方式聚合关系嵌入
        if pool == 'max':
            # 最大池化：在关系维度取最大值，捕获最重要的关系特征
            rel_contexts[i] = rel_emb.max(dim=0)[0]
        else:
            # 平均池化：计算所有关系的平均嵌入
            rel_contexts[i] = rel_emb.mean(dim=0)
    
    return rel_contexts


def precompute_relation_context(triplets, num_rels, rel_embeds, pool: str = 'mean'):
    """
    预计算所有实体的 relation context。
    
    与 batch_get_relation_context 不同，这个函数一次性计算数据集中所有实体的上下文，
    并以字典形式返回，便于后续快速查询。适用于已知所有实体的场景。
    
    参数:
        triplets: 所有三元组 [num_triplets, 3]
        num_rels: 关系总数
        rel_embeds: 关系嵌入矩阵
        pool: 池化方式，'mean' 或 'max'
        
    返回:
        dict: key 是实体 ID，value 是该实体的 context 张量
              如果没有实体则返回空字典
    """
    # 获取设备信息
    device = get_device(rel_embeds)
    # 获取嵌入维度
    embed_dim = rel_embeds.shape[-1]
    
    # 收集所有出现的实体 ID（去重）
    all_entities = set()
    triplet_list = triplets.tolist() if isinstance(triplets, torch.Tensor) else triplets
    
    # 遍历所有三元组，从 subject 和 object 位置收集实体 ID
    for s, r, o in triplet_list:
        all_entities.add(int(s))
        all_entities.add(int(o))
    
    # 如果没有任何实体，返回空字典
    if not all_entities:
        return {}
    
    # 构建实体到关系的映射（这里用列表而非集合，允许重复关系）
    entity_to_rels = defaultdict(list)
    for s, r, o in triplet_list:
        s, r, o = int(s), int(r), int(o)
        # 正向关系：实体作为头实体
        entity_to_rels[s].append(r)
        # 反向关系：实体作为尾实体
        entity_to_rels[o].append(r + num_rels)
    
    # 计算最大实体 ID，用于确定输出空间大小
    max_ent = max(all_entities) + 1
    # 初始化结果字典
    context_dict = {}
    
    # 遍历所有实体，计算其关系上下文
    for ent in all_entities:
        rel_ids = entity_to_rels.get(ent, [])
        # 如果实体没有任何关联关系，上下文为零向量
        if not rel_ids:
            context_dict[ent] = torch.zeros(embed_dim, device=device)
            continue
        
        # 转换为张量并查询嵌入
        rel_ids_tensor = torch.tensor(rel_ids, dtype=torch.long, device=device)
        rel_emb = embed_lookup(rel_embeds, rel_ids_tensor)
        
        # 根据池化方式计算上下文
        if pool == 'max':
            context_dict[ent] = rel_emb.max(dim=0)[0]
        else:
            context_dict[ent] = rel_emb.mean(dim=0)
    
    return context_dict


class SubjectHistoryProcessor:
    """
    加载以主体为中心的事件历史数据。
    
    这个类负责从磁盘加载特定时间步的历史事件数据，并提供缓存机制以避免重复加载。
    "以主体为中心"意味着数据按主体（subject）ID 组织，每个主体关联其历史事件列表。
    """

    def __init__(self, dataset_name: Optional[str] = None, data_root: str = "./data", split_name: str = "train"):
        """
        初始化历史数据处理器。
        
        参数:
            dataset_name: 数据集名称，用于定位数据目录
            data_root: 数据根目录，默认为当前目录下的 "data" 文件夹
            split_name: 数据划分名称（"train"、"valid" 或 "test"）
        """
        self.dataset_name = dataset_name
        self.data_root = data_root
        self.split_name = split_name
        self._history_cache: Dict[Tuple[int, str], Dict[int, List[Tuple[int, int, int]]]] = {}

    def clear_cache(self):
        """清空所有缓存的历史数据。"""
        self._history_cache.clear()

    def clear_old_cache(self, keep_recent: int = 10):
        """
        清理旧的缓存数据，保留最近的若干个时间步。

        参数:
            keep_recent: 保留最近多少个时间步的缓存
        """
        # 如果缓存大小已在限制内，无需清理
        if len(self._history_cache) <= keep_recent:
            return
        # 按时间步排序，保留最近的 keep_recent 个
        old_keys = sorted(self._history_cache.keys())[:-keep_recent]
        for key in old_keys:
            self._history_cache.pop(key, None)

    def load_subject_history(self, time_idx: int, split_name: Optional[str] = None):
        """
        加载指定时间步的主体历史数据。
        参数:
            time_idx: 时间步索引
            split_name: 可选的数据划分名称，默认使用初始化时设定的值
            
        返回:
            dict: key 是主体 ID，value 是该主体在该时间步之前的历史事件列表
                 每条事件记录为 (关系 ID, 尾实体 ID, 事件时间戳) 的元组
        """
        # 如果未指定划分名称，使用默认值
        split_name = split_name or self.split_name
        # 构建缓存键
        cache_key = (int(time_idx), split_name)
        
        # 命中缓存，直接返回
        if cache_key in self._history_cache:
            return self._history_cache[cache_key]
        
        # 缓存未命中，从磁盘加载数据
        data = load_subject_history_data(self.dataset_name, int(time_idx), self.data_root, split_name)
        
        # 如果加载失败（文件不存在或格式错误），返回空字典
        if data is None:
            self._history_cache[cache_key] = {}
            return {}
        
        # 将加载的数据转换为内部格式：主体 ID 映射到事件列表
        # 事件格式：(关系 ID, 对象 ID, 时间戳)
        history = {int(s): [(int(r), int(o), int(t)) for r, o, t in events] for s, events in data.items()}
        
        # 存入缓存
        self._history_cache[cache_key] = history
        return history


class ScaledDotProductAttention(nn.Module):
    """
    缩放点积注意力机制（Scaled Dot-Product Attention）。

    """

    def __init__(self, temperature: float):
        """
        初始化注意力模块。
        
        参数:
            temperature: 缩放因子，通常设为 √d_k（查询/键的维度）
        """
        super().__init__()  # 调用父类 nn.Module 的初始化
        # 保存缩放温度因子
        self.temperature = temperature

    def forward(self, q, k, v, mask=None):
        """
        前向传播：计算缩放点积注意力。
        
        参数:
            q: 查询张量，形状 [batch, seq_len_q, d_k]
            k: 键张量，形状 [batch, seq_len_k, d_k]
            v: 值张量，形状 [batch, seq_len_v, d_v]，通常 seq_len_v = seq_len_k
            mask: 可选的注意力掩码，用于防止看到某些位置（如 padding 或未来信息）
            
        返回:
            output: 注意力加权后的输出，形状 [batch, seq_len_q, d_v]
            attn: 注意力权重矩阵，形状 [batch, seq_len_q, seq_len_k]
        """
        # 计算 QK^T / temperature：查询与所有键的相似度
        # matmul 支持批量矩阵乘法：[B, N, D] @ [B, D, M] -> [B, N, M]
        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))
        
        # 应用掩码：将需要屏蔽的位置设为非常小的值
        # softmax 后这些位置的权重趋近于零
        if mask is not None:
            # 获取当前数据类型的最小值，确保掩码有效
            min_val = torch.finfo(attn.dtype).min
            # masked_fill：掩码为 True（需屏蔽）位置设为 min_val
            attn = attn.masked_fill(mask == 0, min_val)
        
        # softmax 归一化：将相似度转换为概率分布
        attn = F.softmax(attn, dim=-1)
        
        # 用归一化后的权重对 V 加权求和
        output = torch.matmul(attn, v)
        
        return output, attn


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制（Multi-Head Attention）。

    """

    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1, normalize_before=True):
        """
        初始化多头注意力层。

        """
        super().__init__()
        # 保存配置参数
        self.normalize_before = normalize_before
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v
        
        # 定义线性变换层，将输入投影到多头的 Q/K/V 空间
        # 每个头的维度是 d_k/d_v，所以总维度是 n_head * d_k/d_v
        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)  # 查询投影
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)  # 键投影
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)  # 值投影
        
        # 输出投影层：将多头拼接结果投影回原始维度
        self.fc = nn.Linear(n_head * d_v, d_model, bias=False)
        
        # 初始化单个头的注意力机制
        # 温度因子设为 √d_k，这是注意力缩放的标准选择
        self.attention = ScaledDotProductAttention(np.power(d_k, 0.5))
        
        # LayerNorm：稳定训练，加速收敛
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        
        # Dropout：在训练时随机丢弃部分激活值，防止过拟合
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        """
        多头注意力的前向传播。
        
        参数:
            q: 查询张量 [batch, seq_len, d_model]
            k: 键张量 [batch, seq_len, d_model]
            v: 值张量 [batch, seq_len, d_model]
            mask: 可选的注意力掩码
            
        返回:
            output: 注意力输出 [batch, seq_len, d_model]
            attn: 注意力权重（可选，用于可视化）
        """
        # 保存维度信息
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)
        
        # 残差连接：保存原始输入，用于跳跃连接
        residual = q
        
        # Pre-LN 变体：在变换前先做 LayerNorm（一些研究表明这比 Post-LN 更稳定）
        if self.normalize_before:
            q = self.layer_norm(q)
        
        # 线性投影 + 重塑为多头格式
        # [B, L, D] -> [B, L, n_head, d_k] -> [B, n_head, L, d_k]
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)
        
        # 调整维度顺序：将头维度提前，便于批量注意力计算
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        
        # 扩展掩码维度：适配多头格式
        if mask is not None:
            # 在第2维（头维度）前添加一维
            mask = mask.unsqueeze(1)
        
        # 计算注意力
        output, attn = self.attention(q, k, v, mask=mask)
        
        # 重塑回原始格式：[B, n_head, L, d_v] -> [B, L, n_head*d_v] -> [B, L, d_model]
        output = output.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        
        # Dropout + 输出投影
        output = self.dropout(self.fc(output))
        
        # 残差连接：output = output + residual
        output = output + residual
        
        # Post-LN 变体：如果没有在前面做 Pre-LN，则在这里做
        if not self.normalize_before:
            output = self.layer_norm(output)
        
        return output, attn


class PositionwiseFeedForward(nn.Module):
    """
    基于位置的前馈神经网络（Position-wise Feed-Forward Network）。

    """

    def __init__(self, d_in, d_hid, dropout=0.1, normalize_before=True):
        """
        初始化 FFN 层。
        
        参数:
            d_in: 输入/输出维度
            d_hid: 隐藏层维度（通常大于 d_in，如 4 倍）
            dropout: Dropout 概率
            normalize_before: 是否使用 Pre-LN
        """
        super().__init__()
        self.normalize_before = normalize_before
        
        # 两层全连接网络，中间隐藏层维度较大
        self.w_1 = nn.Linear(d_in, d_hid)  # 扩展维度
        self.w_2 = nn.Linear(d_hid, d_in)   # 收缩回原始维度
        
        # LayerNorm 和 Dropout
        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        FFN 前向传播。
        
        参数:
            x: 输入张量 [batch, seq_len, d_in]
            
        返回:
            张量 [batch, seq_len, d_in]
        """
        # 保存残差
        residual = x
        
        # Pre-LN
        if self.normalize_before:
            x = self.layer_norm(x)
        
        # 两层网络 + GELU 激活函数
        # GELU 比 ReLU 更平滑，能产生更好的梯度流
        x = self.w_2(F.gelu(self.w_1(x)))
        
        # Dropout
        x = self.dropout(x)
        
        # 残差连接
        x = x + residual
        
        # Post-LN
        if not self.normalize_before:
            x = self.layer_norm(x)
        
        return x


class EncoderLayer(nn.Module):
    """
    Transformer 编码器层（Encoder Layer）。

    """

    def __init__(self, d_model, d_inner, n_head, d_k, d_v, dropout=0.1):
        """
        初始化编码器层。
        
        参数:
            d_model: 模型维度
            d_inner: FFN 隐藏层维度
            n_head: 注意力头数
            d_k: 键向量维度
            d_v: 值向量维度
            dropout: Dropout 概率
        """
        super().__init__()
        
        # 第一个子层：多头自注意力
        # 自注意力的 Q=K=V=enc_input，序列中的每个位置 attends 到所有位置
        self.slf_attn = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)
        
        # 第二个子层：基于位置的前馈网络
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner, dropout=dropout)

    def forward(self, enc_input, non_pad_mask=None, slf_attn_mask=None):
        """
        编码器层的前向传播。
        
        参数:
            enc_input: 编码器输入 [batch, seq_len, d_model]
            non_pad_mask: 非填充位置的掩码（1 表示有效，0 表示 padding）
            slf_attn_mask: 自注意力的掩码（如因果掩码，防止看到未来信息）
            
        返回:
            enc_output: 编码后的表示 [batch, seq_len, d_model]
        """
        # 子层1：多头自注意力
        # _ 表示不保留注意力权重（节省内存）
        enc_output, _ = self.slf_attn(enc_input, enc_input, enc_input, mask=slf_attn_mask)
        
        # 子层2：前馈网络
        enc_output = self.pos_ffn(enc_output)
        
        # 应用非填充掩码：将 padding 位置的输出置零
        if non_pad_mask is not None:
            enc_output = enc_output * non_pad_mask
        
        return enc_output


class Encoder(nn.Module):
    """
    Transformer 编码器（Encoder）。

    """

    def __init__(self, d_model, d_inner, n_layers, n_head, d_k, d_v, dropout=0.1):
        """
        初始化编码器。
        
        参数:
            d_model: 模型维度
            d_inner: FFN 隐藏层维度
            n_layers: 编码器层数
            n_head: 注意力头数
            d_k: 键向量维度
            d_v: 值向量维度
            dropout: Dropout 概率
        """
        super().__init__()
        
        # 使用 nn.ModuleList 保存多个编码器层
        # ModuleList 确保每个层都被正确注册到模型中，参与参数管理和移动
        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout)
            for _ in range(n_layers)
        ])

    def forward(self, src_seq, non_pad_mask=None, slf_attn_mask=None):
        """
        编码器的前向传播。
        
        参数:
            src_seq: 源序列 [batch, seq_len, d_model]
            non_pad_mask: 非填充位置掩码
            slf_attn_mask: 自注意力掩码
            
        返回:
            enc_output: 编码输出 [batch, seq_len, d_model]
        """
        # 初始化输出为输入
        enc_output = src_seq
        
        # 逐层处理
        for enc_layer in self.layer_stack:
            enc_output = enc_layer(enc_output, non_pad_mask=non_pad_mask, slf_attn_mask=slf_attn_mask)
        
        return enc_output


class HistoricalEmbeddingAggregator(nn.Module):
    """
    历史感知事件选择器与序列聚合器（History-aware Event Selector and Sequence Aggregator）。
    
    这是 His-GraR2 模型的核心组件，负责：
    1. 从实体的历史事件中筛选出与当前查询最相关的 K 个事件
    2. 使用时间衰减和相似度加权选择重要事件
    3. 通过 Transformer 编码历史序列
    4. 使用注意力机制聚合历史表示
    
    核心思想：
    - 不仅要考虑历史事件的实体相似度，还要考虑关系相似度
    - 时间更近的事件应该有更高的权重
    - 通过多头注意力自动学习事件间的依赖关系
    """

    def __init__(
        self,
        dataset_path: Optional[str] = None,
        num_rels: Optional[int] = None,
        d_model: int = 128,
        n_head: int = 4,
        n_layers: int = 2,
        d_k: int = 16,
        d_v: int = 16,
        d_inner: int = 1024,
        dropout: float = 0.1,
        num_relations: Optional[int] = None,
        dataset_name: Optional[str] = None,
        topk_history: int = 16,
        time_decay_lambda: float = 0.005,
        split_name: str = "train",
        max_position_embeddings: int = 8192,
    ):
        """
        初始化历史聚合器。
        
        参数:
            dataset_path: 数据集路径（已废弃，使用 dataset_name）
            num_rels: 关系总数
            d_model: 嵌入和模型的维度
            n_head: Transformer 的注意力头数
            n_layers: Transformer 编码器的层数
            d_k: 每个注意力头的键维度
            d_v: 每个注意力头的值维度
            d_inner: FFN 隐藏层维度
            dropout: Dropout 概率
            num_relations: 同 num_rels，别名参数
            dataset_name: 数据集名称
            topk_history: 每个查询保留的历史事件数量上限
            time_decay_lambda: 时间衰减系数 λ，控制历史事件随时间的衰减速度
            split_name: 数据划分名称
            max_position_embeddings: 位置嵌入的最大序列长度
        """
        super().__init__()
        
        # 兼容处理：num_rels 和 num_relations 任选其一
        self.num_rels = num_rels or num_relations
        self.d_model = d_model
        self.topk_history = topk_history
        self.split_name = split_name
        
        # 初始化历史数据处理器
        self.history_processor = SubjectHistoryProcessor(dataset_name=dataset_name, split_name=split_name)
        
        # f_ave 预计算缓存
        # key: (时间步索引, 划分名称) 元组
        # value: 字典，实体 ID 映射到其关系上下文
        self._relation_context_cache: Dict[int, Dict[int, torch.Tensor]] = {}
        
        # 位置嵌入：为序列中的每个位置学习一个嵌入向量
        # 这让模型能够区分"第1个事件"和"第5个事件"
        self.pos_embedding = nn.Embedding(max_position_embeddings, d_model)
        # 使用正态分布初始化，标准差 0.02（Transformer 的标准做法）
        nn.init.normal_(self.pos_embedding.weight, std=0.02)
        
        # 时间衰减参数 λ（可学习）
        self.lam = nn.Parameter(torch.tensor([time_decay_lambda], dtype=torch.float32))
        
        # 时间编码参数：将时间差映射到嵌入空间
        # 使用公式: cos(dt * w_t + b_t) 生成时间相关表示
        self.w_t = nn.Parameter(torch.randn(d_model))
        self.b_t = nn.Parameter(torch.randn(d_model))
        
        # 事件投影层：将 (对象嵌入 + 关系嵌入) 投影到事件嵌入
        # 事件 = concat(对象嵌入, 关系嵌入) -> 投影 -> d_model 维
        self.event_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),  # 拼接后是 2*d_model
            nn.GELU(),                         # GELU 激活
            nn.Dropout(dropout),               # Dropout
            nn.Linear(d_model, d_model),       # 再投影回 d_model
        )
        
        # Transformer 编码器：聚合历史事件序列
        self.transformer = Encoder(d_model, d_inner, n_layers, n_head, d_k, d_v, dropout)
        
        # 注意力聚合层参数
        # 将 (编码后的历史表示, 查询关系嵌入, 关系上下文) 拼接后计算注意力权重
        d_attn = max(d_model, d_inner // 2)  # 注意力隐藏层维度
        self.W_a1 = nn.Linear(3 * d_model, d_attn)  # 3*d_model: 三个特征拼接
        self.W_a2 = nn.Linear(d_attn, 1)             # 输出标量注意力权重

    def preload_relation_context(self, time_idx: int, triples: torch.Tensor, rel_embeds, split_name: str = None):
        """
        预计算指定时间片的所有实体的 relation context。

        参数:
            time_idx: 时间步索引
            triples: 该时间步的三元组数据
            rel_embeds: 关系嵌入矩阵
            split_name: 数据划分名称
        """
        split_name = split_name or self.split_name
        cache_key = (int(time_idx), split_name)
        
        # 如果已经缓存过，直接返回
        if cache_key in self._relation_context_cache:
            return
        
        # 禁用梯度计算（不需要反向传播）
        with torch.no_grad():
            # 计算所有实体的关系上下文
            context_dict = precompute_relation_context(triples, self.num_rels, rel_embeds, pool='mean')
            # detach() 断开计算图，确保缓存不参与梯度追踪
            # 这是关键的内存优化，防止缓存占用过多显存
            context_dict = {int(k): v.detach() for k, v in context_dict.items()}
        
        # 存入缓存
        self._relation_context_cache[cache_key] = context_dict

    def get_cached_relation_context(self, query_entities: torch.Tensor, time_idx: int, split_name: str = None):
        """
        从缓存中获取 relation context。
        
        用于训练时快速查询预计算的关系上下文。
        
        参数:
            query_entities: 查询实体 ID 列表
            time_idx: 时间步索引
            split_name: 数据划分名称
            
        返回:
            torch.Tensor: 查询实体的关系上下文，形状 [num_entities, embed_dim]
            None: 如果缓存不存在
        """
        split_name = split_name or self.split_name
        cache_key = (int(time_idx), split_name)
        
        # 缓存不存在
        if cache_key not in self._relation_context_cache:
            return None
        
        # 获取缓存的上下文字典
        context_dict = self._relation_context_cache[cache_key]
        device = query_entities.device
        embed_dim = next(iter(context_dict.values())).shape[0]  # 获取嵌入维度
        
        # 批量查询
        result = torch.zeros(len(query_entities), embed_dim, device=device)
        query_list = query_entities.tolist() if isinstance(query_entities, torch.Tensor) else list(query_entities)
        
        # 逐个查询并填充结果
        for i, ent in enumerate(query_list):
            if ent in context_dict:
                # detach() 确保从缓存获取的张量不关联计算图
                result[i] = context_dict[ent].detach()
        
        return result

    def clear_cache(self):
        """清空所有缓存，包括历史数据和关系上下文。"""
        self.history_processor.clear_cache()
        self._relation_context_cache.clear()

    def clear_current_timestep_cache(self):
        """
        清理当前时间步之前的缓存，保留最近若干时间步。
        
        这是一种内存管理策略，防止在处理长序列时缓存无限增长。
        """
        # 清理历史数据缓存
        self.history_processor.clear_old_cache(keep_recent=10)
        
        # 清理关系上下文缓存
        if len(self._relation_context_cache) > 10:
            keys_to_remove = sorted(self._relation_context_cache.keys())[:-10]
            for k in keys_to_remove:
                del self._relation_context_cache[k]

    def _prepare_triples(self, triples, device):
        """
        统一三元组的输入格式，确保输出为 PyTorch LongTensor。
        
        参数:
            triples: 输入三元组，支持 torch.Tensor、np.ndarray 或 Python 可迭代对象
            device: 目标设备
            
        返回:
            torch.Tensor: 形状为 [N, 3] 的三元组张量
        """
        # 如果已经是 PyTorch 张量
        if isinstance(triples, torch.Tensor):
            triples_t = triples
            # 处理一维张量情况（如单个三元组）
            if triples_t.dim() == 1:
                triples_t = triples_t.unsqueeze(0)  # [3] -> [1, 3]
            return triples_t.to(device).long()
        
        # 转换为 NumPy 数组
        arr = np.array(triples) if not isinstance(triples, np.ndarray) else triples
        
        # 处理单个三元组的情况 [3] -> [1, 3]
        if arr.ndim == 1 and arr.size == 3:
            arr = arr.reshape(1, 3)
        
        # 转换为 PyTorch 张量
        return torch.as_tensor(arr, device=device, dtype=torch.long)

    def _build_history_sequence(self, triples_t: torch.Tensor, time_idx: int, ent_embeds, rel_embeds,
                                direction: str, split_name: str):
        """
        构建历史事件序列的核心方法。
        
        步骤：
        1. 收集每个查询实体的候选历史事件
        2. 根据实体相似度和关系相似度计算综合得分
        3. 应用时间衰减
        4. 选择 Top-K 个最相关的事件
        5. 将事件转换为嵌入序列
        
        参数:
            triples_t: 当前时间步的三元组 [batch_size, 3]
            time_idx: 当前时间步索引
            ent_embeds: 实体嵌入矩阵
            rel_embeds: 关系嵌入矩阵
            direction: 聚合方向，'forward' 或 'inverse'
            split_name: 数据划分名称
            
        返回:
            X_seq: 历史事件嵌入序列 [batch_size, topk, d_model]
            dt_seq: 时间差序列 [batch_size, topk, 1]
            pad_mask: 填充掩码 [batch_size, topk]（True 表示填充位置）
            query_entity_ids: 查询实体 ID
            query_rel_ids: 查询关系 ID
        """
        device = triples_t.device
        batch_size = triples_t.size(0)
        topk = self.topk_history
        
        # 确定查询实体和查询关系
        # direction 决定使用 subject 还是 object 作为查询实体
        if direction == 'inverse':
            # 反向查询：object 预测 subject
            query_entity_ids = triples_t[:, 2].long()
            # 反向关系的索引偏移
            rel_offset = self.num_rels
        else:
            # 正向查询：subject 预测 object
            query_entity_ids = triples_t[:, 0].long()
            rel_offset = 0
        
        # 查询关系的嵌入索引（需要考虑方向偏移）
        query_rel_ids = triples_t[:, 1].long() + rel_offset
        
        # 查询实体的嵌入
        query_entity_emb = embed_lookup(ent_embeds, query_entity_ids)
        
        # 加载历史数据（已预处理，无未来信息泄漏）
        subject_history = self.history_processor.load_subject_history(time_idx, split_name)
        
        # 可学习的时间衰减参数 λ，使用 softplus 确保为正
        lam_pos = F.softplus(self.lam.to(device))
        
        # ========================
        # 第一步：收集候选事件
        # ========================
        batch_candidates = []
        max_len = 0
        
        for batch_idx, s_q in enumerate(query_entity_ids.tolist()):
            # 直接获取该实体的历史事件（预处理阶段已控制数量和过滤未来事件）
            events = subject_history.get(int(s_q), [])
            batch_candidates.append(events)
            # 跟踪最大长度，用于后续 padding
            max_len = max(max_len, len(events))
        
        # 初始化输出张量
        X_seq = torch.zeros(batch_size, topk, self.d_model, device=device)  # 事件嵌入序列
        dt_seq = torch.zeros(batch_size, topk, 1, device=device)           # 时间差
        pad_mask = torch.ones(batch_size, topk, dtype=torch.bool, device=device)  # True=填充位
        
        # 如果没有历史事件，直接返回
        if max_len == 0:
            return X_seq, dt_seq, pad_mask, query_entity_ids, query_rel_ids
        
        # ========================
        # 第二步：Padding 到批量张量
        # ========================
        r_ids = torch.zeros(batch_size, max_len, dtype=torch.long, device=device)  # 关系 ID
        o_ids = torch.zeros(batch_size, max_len, dtype=torch.long, device=device)  # 对象 ID
        dts = torch.zeros(batch_size, max_len, dtype=torch.float32, device=device) # 时间差
        valid_mask = torch.zeros(batch_size, max_len, dtype=torch.bool, device=device)  # 有效位标记
        
        for b in range(batch_size):
            events = batch_candidates[b]  # 获取第一个查询实体的历史事件
            if not events:
                continue
            
            # 将事件列表直接转换为张量（优化：减少 Python 循环开销）
            ev_tensor = torch.tensor(events, device=device)  # [N, 3]
            num_ev = ev_tensor.size(0)
            
            # 填充到批量张量
            r_ids[b, :num_ev] = ev_tensor[:, 0].long()          # 关系 ID
            o_ids[b, :num_ev] = ev_tensor[:, 1].long()          # 对象 ID
            dts[b, :num_ev] = time_idx - ev_tensor[:, 2].float()  # 时间差 = 当前时间 - 事件时间
            valid_mask[b, :num_ev] = True                        # 标记为有效
        
        # ========================
        # 第三步：计算相似度和时间衰减
        # ========================
        # 查询对象嵌入和关系嵌入
        flat_o_emb = embed_lookup(ent_embeds, o_ids.view(-1))
        flat_r_emb = embed_lookup(rel_embeds, r_ids.view(-1))
        
        # 重塑为批量格式
        o_emb = flat_o_emb.view(batch_size, max_len, self.d_model)
        r_emb = flat_r_emb.view(batch_size, max_len, self.d_model)
        
        # 查询关系的嵌入
        query_rel_emb = embed_lookup(rel_embeds, query_rel_ids)  # [B, d_model]
        
        # 时间衰减：exp(-λ * Δt)
        # λ 越大，历史事件衰减越快
        w_time = torch.exp(-lam_pos * dts)
        
        # 实体相似度：(o_emb · query_entity_emb)
        sim_ent = (o_emb * query_entity_emb.unsqueeze(1)).sum(dim=-1)
        
        # 关系相似度：(r_emb · query_rel_emb)
        # 核心创新：不仅考虑对象相似度，还考虑关系相似度
        sim_rel = (r_emb * query_rel_emb.unsqueeze(1)).sum(dim=-1)
        
        # 防止数值溢出：限制相似度范围
        sim_ent = torch.clamp(sim_ent, min=-50.0, max=50.0)
        sim_rel = torch.clamp(sim_rel, min=-50.0, max=50.0)
        
        # 综合得分 = 时间衰减 × (实体相似度 + 关系相似度)
        # detach() 分离梯度：选择过程不需要梯度
        w_sim = sim_ent + sim_rel
        scores = (w_time * w_sim).detach()
        # 填充位置设为负无穷，不会被选中
        scores = scores.masked_fill(~valid_mask, float('-inf'))
        
        # ========================
        # 第四步：选择 Top-K
        # ========================
        actual_k = min(max_len, topk)
        # 沿序列维度选择 top-k
        topk_scores, topk_indices = torch.topk(scores, actual_k, dim=1)
        
        # 根据索引收集对应的嵌入
        gather_idx_emb = topk_indices.unsqueeze(-1).expand(-1, -1, self.d_model)
        topk_o_emb = torch.gather(o_emb, 1, gather_idx_emb)      # Top-K 对象嵌入
        topk_r_emb = torch.gather(r_emb, 1, gather_idx_emb)       # Top-K 关系嵌入
        topk_dts = torch.gather(dts, 1, topk_indices)              # Top-K 时间差
        
        # 拼接对象和关系嵌入，然后投影到事件嵌入空间
        event_emb = self.event_proj(torch.cat([topk_o_emb, topk_r_emb], dim=-1))
        
        # ========================
        # 第五步：写入输出张量
        # ========================
        topk_valid = topk_scores > float('-inf')  # 有效位标记
        for b in range(batch_size):
            num_valid = topk_valid[b].sum().item()
            if num_valid > 0:
                X_seq[b, :num_valid] = event_emb[b, :num_valid]
                dt_seq[b, :num_valid, 0] = topk_dts[b, :num_valid]
                pad_mask[b, :num_valid] = False  # 有效位置设为 False
        
        return X_seq, dt_seq, pad_mask, query_entity_ids, query_rel_ids

    def forward(self, triples: Union[torch.Tensor, np.ndarray, Iterable[Tuple[int, int, int]]],
                time_idx: Union[int, torch.Tensor, np.ndarray], ent_embeds, rel_embeds,
                direction: str, split_name: Optional[str] = None,
                current_time_triples: Optional[torch.Tensor] = None,
                use_cached_f_ave: bool = True):
        """
        完整的前向传播：聚合历史事件并输出表示。
        
        整体流程：
        1. 准备三元组数据
        2. 构建历史事件序列（包含选择和嵌入）
        3. 添加位置和时间编码
        4. 通过 Transformer 编码
        5. 聚合历史表示
        
        参数:
            triples: 输入三元组 [batch_size, 3]
            time_idx: 时间步索引
            ent_embeds: 实体嵌入矩阵
            rel_embeds: 关系嵌入矩阵
            direction: 'forward' 或 'inverse'
            split_name: 数据划分名称
            current_time_triples: 当前时间步的所有三元组（用于计算 f_ave）
            use_cached_f_ave: 是否使用缓存的关系上下文
            
        返回:
            torch.Tensor: 聚合后的历史表示 [batch_size, d_model]
        """
        device = get_device(ent_embeds)
        split_name = split_name or self.split_name
        
        # 统一三元组格式
        triples_t = self._prepare_triples(triples, device)
        time_idx = int(time_idx)
        
        # 处理空三元组
        if triples_t.numel() == 0:
            return torch.zeros(0, self.d_model, device=device)
        
        # 构建历史事件序列
        X_seq, dt_seq, pad_mask, query_entity_ids, query_rel_ids = self._build_history_sequence(
            triples_t, time_idx, ent_embeds, rel_embeds, direction, split_name
        )
        
        batch_size, topk, _ = X_seq.shape
        # 如果 topk 为 0（没有历史事件），返回零向量
        if topk == 0:
            return torch.zeros(batch_size, self.d_model, device=device)
        
        # ========================
        # 位置编码
        # ========================
        pos_ids = torch.arange(topk, device=device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.pos_embedding(pos_ids)
        
        # 时间编码：将时间差映射到正弦/余弦空间
        # 公式：cos(dt * w_t + b_t)
        rel_time_emb = torch.cos(dt_seq * self.w_t + self.b_t)
        
        # 组合输入：事件嵌入 + 位置嵌入 + 时间嵌入
        X_input = X_seq + pos_emb + rel_time_emb
        
        # 非填充掩码
        non_pad_mask = (~pad_mask).unsqueeze(-1).float()
        
        # Transformer 编码
        X_hat = self.transformer(X_input, non_pad_mask=non_pad_mask)
        
        # 查询关系的嵌入
        r_q_emb = embed_lookup(rel_embeds, query_rel_ids)
        
        # 用于计算关系上下文的当前时间步三元组
        current_triples = current_time_triples if current_time_triples is not None else triples_t
        
        # ========================
        # 关系上下文 (f_ave)
        # ========================
        if use_cached_f_ave:
            # 尝试使用缓存
            f_ave = self.get_cached_relation_context(query_entity_ids, time_idx, split_name)
            if f_ave is None:
                # 缓存不存在，实时计算
                f_ave = batch_get_relation_context(current_triples, query_entity_ids, 
                                                   self.num_rels, rel_embeds, pool='mean')
        else:
            # 不使用缓存，直接计算
            f_ave = batch_get_relation_context(current_triples, query_entity_ids,
                                               self.num_rels, rel_embeds, pool='mean')

        # 注意力聚合
        # ========================
        # 拼接三个特征：编码后的历史、查询关系嵌入、关系上下文
        concat_feat = torch.cat(
            [X_hat, r_q_emb.unsqueeze(1).expand(-1, topk, -1), f_ave.unsqueeze(1).expand(-1, topk, -1)],
            dim=-1,
        )
        
        # 两层网络计算注意力权重
        e_k = self.W_a2(torch.tanh(self.W_a1(concat_feat)))
        
        # 应用掩码：填充位置的注意力设为极小值
        min_val = torch.finfo(e_k.dtype).min
        e_k = e_k.masked_fill(pad_mask.unsqueeze(-1), min_val)
        
        # Softmax 获取注意力权重
        beta_k = torch.softmax(e_k, dim=1)
        # 确保填充位置的权重为 0（而非极小值）
        beta_k = beta_k.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        
        # 归一化：处理全为填充的情况
        beta_norm = beta_k.sum(dim=1, keepdim=True).clamp_min(1e-9)
        beta_k = beta_k / beta_norm
        
        # 加权求和得到最终表示
        output = torch.sum(beta_k * X_hat, dim=1)
        
        # 处理无效 batch（全是 padding 的情况）
        valid_mask = (~pad_mask).any(dim=1, keepdim=True).float()
        return output * valid_mask
