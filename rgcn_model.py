"""
RGCN-GRU模型实现文件
包含关系图卷积网络(RGCN)和GRU的组合模型，用于处理时序图数据
"""

# ========== 导入部分（保留原样）==========
import os
import math
from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from dgl import function as dglfn


class SimpleDataManager:
    """
    简单图数据管理器

    负责管理时序图数据的加载和缓存，支持训练、验证和测试数据的分离管理。
    通过缓存机制提高数据访问效率，支持按时间片和实体ID获取图数据。
    """

    def __init__(self, dataset_name: str, data_root: str = "./data", train_test_split_idx: int = None):
        """
        初始化数据管理器

        Args:
            dataset_name (str): 数据集名称，用于构建数据路径
            data_root (str): 数据根目录路径，默认为"./data"
            train_test_split_idx (int, optional): 训练/测试数据分界点时间索引。
                                               如果为None，则自动检测数据文件范围来确定
        """
        # 保存数据集名称和根目录
        self.dataset_name = dataset_name
        self.data_root = data_root
        # 训练/测试分界点（时间索引）
        self.train_test_split_idx = train_test_split_idx

        # ========== 缓存相关属性 - 用于存储已加载的图数据以提高访问效率 ==========
        self.train_cache_t = None  # 训练数据当前缓存的时间索引
        self.train_cache = None    # 训练数据缓存内容 (subject_ids, graphs)
        self.test_cache_t = None   # 测试数据当前缓存的时间索引
        self.test_cache = None     # 测试数据缓存内容 (subject_ids, graphs)

        # 验证集缓存（新增）
        self.valid_cache_t = None
        self.valid_cache = None
        # 构建验证集数据目录路径
        self.valid_root_dir = os.path.join(data_root, dataset_name, 'graph_snapshots_valid')

        # Trimmed graph 缓存字典
        # 缓存键: (t_idx, split_name, subject_id, max_edges)
        # 缓存值: 裁剪后的图对象
        self._trimmed_cache: dict = {}
        # 最大缓存大小限制（设为50000，足以容纳单个时间片内所有的查询缓存）
        self._max_trimmed_cache_size = 50000

        # ========== 数据目录路径 ==========
        # 训练集图快照目录
        self.train_root_dir = os.path.join(data_root, dataset_name, 'graph_snapshots_train')
        # 测试集图快照目录
        self.test_root_dir = os.path.join(data_root, dataset_name, 'graph_snapshots_test')

        # 如果未指定分界点，自动检测
        if self.train_test_split_idx is None:
            self.train_test_split_idx = self._detect_split_idx()

        # 输出初始化信息
        print(f"DataManager initialized for {dataset_name}")
        print(f"  Train graphs: {self.train_root_dir}")
        print(f"  Test graphs: {self.test_root_dir}")
        print(f"  Train/Test split index: {self.train_test_split_idx}")

    def _detect_split_idx(self) -> int:
        """
        自动检测训练/测试数据分界点

        优先从原始训练数据中检测时间片数量作为分界点。
        如果原始数据不可用，则回退到检查已处理的快照文件。

        训练集时间索引范围: [0, split_idx)
        测试集时间索引范围: [split_idx, ∞)

        Returns:
            int: 训练集时间片数量（即分界点）
        """
        # 尝试从原始训练数据中检测分界点
        try:
            # 动态导入 utils 模块的函数，避免循环导入
            import sys
            import os
            utils_path = os.path.join(os.path.dirname(__file__), 'utils.py')
            if os.path.exists(utils_path):
                import importlib.util
                spec = importlib.util.spec_from_file_location("utils", utils_path)
                utils = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(utils)

                print("  Loading raw training data to detect split index...")
                # 加载原始训练数据
                train_data = utils.load_from_local(self.data_root, self.dataset_name, load_time=True)
                if train_data.train is not None and len(train_data.train) > 0:
                    # 按时间划分训练数据
                    train_snapshots = utils.split_by_time(train_data.train)
                    split_idx = len(train_snapshots)
                    print(f"  Detected {split_idx} time snapshots from raw training data")
                    return split_idx
                else:
                    print("  Warning: No training data found in raw data")
            else:
                print("  Warning: utils.py not found")
        except Exception as e:
            print(f"  Warning: Could not load raw training data: {e}")

        # 如果无法从原始数据获取，使用默认值
        print("  Using default split_idx = 334")
        return 334

    def _snap_path(self, t_idx: int, split_name: str = None) -> str:
        """
        获取图快照文件路径

        Args:
            t_idx (int): 时间索引
            split_name (str, optional): 数据分割名称 ('train', 'valid' 或 'test')。
                                       如果为None，则根据时间索引自动判断（向后兼容）

        Returns:
            str: 图快照文件的完整路径
        """
        # 根据 split_name 确定根目录
        if split_name == 'train':
            root_dir = self.train_root_dir
        elif split_name == 'valid':
            root_dir = self.valid_root_dir
        elif split_name == 'test':
            root_dir = self.test_root_dir
        else:
            # 默认根据时间索引判断（向后兼容）
            # 分界点即训练集时间片数量: [0, split_idx) 为训练集，[split_idx, ∞) 为测试集
            root_dir = self.train_root_dir if t_idx < self.train_test_split_idx else self.test_root_dir
        
        # 拼接完整文件路径
        return os.path.join(root_dir, f'graph_{t_idx}.bin')

    def _load_t(self, t_idx: int, split_name: str = None):
        """
        加载指定时间片的图数据到缓存中

        Args:
            t_idx (int): 时间索引
            split_name (str, optional): 数据分割名称 ('train', 'valid' 或 'test')
        """
        # 获取图快照文件路径
        path = self._snap_path(t_idx, split_name)

        # 使用 split_name 作为缓存键的一部分，确保不同 split 的数据不冲突
        cache_key = (t_idx, split_name)

        # ========== 如果文件不存在，创建空的缓存数据 ==========
        if not os.path.exists(path):
            empty_cache = (torch.empty(0, dtype=torch.long), [])  # (subject_ids, graphs)
            if split_name == 'train':
                self.train_cache_t, self.train_cache = t_idx, empty_cache
            elif split_name == 'valid':
                self.valid_cache_t, self.valid_cache = t_idx, empty_cache
            elif split_name == 'test':
                self.test_cache_t, self.test_cache = t_idx, empty_cache
            return

        try:
            # 使用 DGL 加载图数据和辅助信息
            graphs, aux = dgl.load_graphs(path)
            # 从辅助信息中获取主体 ID 列表
            subject_ids = aux.get('subject_ids', torch.empty(0, dtype=torch.long))
            cache_data = (subject_ids, graphs)

            # 根据 split_name 更新对应的缓存
            if split_name == 'train':
                self.train_cache_t, self.train_cache = t_idx, cache_data
            elif split_name == 'valid':
                self.valid_cache_t, self.valid_cache = t_idx, cache_data
            elif split_name == 'test':
                self.test_cache_t, self.test_cache = t_idx, cache_data

        except Exception as e:
            print(f"Error loading graphs from {path}: {e}")
            # 加载失败时也创建空的缓存，避免重复尝试加载
            empty_cache = (torch.empty(0, dtype=torch.long), [])
            if split_name == 'train':
                self.train_cache_t, self.train_cache = t_idx, empty_cache
            elif split_name == 'valid':
                self.valid_cache_t, self.valid_cache = t_idx, empty_cache
            elif split_name == 'test':
                self.test_cache_t, self.test_cache = t_idx, empty_cache

    def _get_trimmed_graph(self, g: dgl.DGLGraph, t_idx: int, split_name: str, subject_id: int, max_edges: int):
        """
        获取裁剪后的图，使用缓存避免重复裁剪。

        缓存键: (t_idx, split_name, subject_id, max_edges)

        Args:
            g: 原始图对象
            t_idx: 时间索引
            split_name: 数据分割名称
            subject_id: 主体实体ID
            max_edges: 最大边数限制

        Returns:
            裁剪后的图对象（如果有缓存则返回缓存版本）
        """
        # 无需裁剪的情况：直接清理 schema 并返回
        if g is None or max_edges is None or max_edges <= 0:
            g = self._normalize_graph_schema(g)
            return g

        # 构建缓存键
        cache_key = (int(t_idx), split_name, int(subject_id), int(max_edges))

        # 检查缓存
        if cache_key in self._trimmed_cache:
            # 需要复制图以避免共享状态问题
            return self._trimmed_cache[cache_key]

        # 原始图边数不超过 max_edges，无需裁剪
        if g.num_edges() <= max_edges:
            g = self._normalize_graph_schema(g)
            return g

        # 执行裁剪
        g = self._trim_graph_edges(g, max_edges)

        # 加入缓存（如果缓存未满）
        if len(self._trimmed_cache) < self._max_trimmed_cache_size:
            # 对图进行深拷贝以避免后续修改影响缓存
            g_copy = self._copy_graph_for_cache(g)
            self._trimmed_cache[cache_key] = g_copy

        return g

    def _copy_graph_for_cache(self, g: dgl.DGLGraph) -> dgl.DGLGraph:
        """
        复制图以用于缓存

        Args:
            g: 要复制的图对象

        Returns:
            复制后的图对象
        """
        if g is None:
            return None
        
        # 使用 DGL 的 clone 方法复制边端点
        g_copy = dgl.graph((
            g.edges()[0].clone(), 
            g.edges()[1].clone()
        ), num_nodes=g.num_nodes())
        
        # 复制节点数据
        for key in g.ndata:
            g_copy.ndata[key] = g.ndata[key].clone()
        
        # 复制边数据
        for key in g.edata:
            g_copy.edata[key] = g.edata[key].clone()
        
        return g_copy

    def _trim_graph_edges(self, g: dgl.DGLGraph, max_edges: int):
        """
        运行时裁剪图的边数，但保留全部节点。
        这里按边的原始顺序保留前 max_edges 条边。

        注意：
        dgl.edge_subgraph(...) 会自动附加 '_ID' 等内部字段，
        若不删除，会导致不同图的 edata schema 不一致，进而在 dgl.batch 时报错。

        Args:
            g: 原始图对象
            max_edges: 最大保留边数

        Returns:
            裁剪后的图对象
        """
        if g is None or max_edges is None:
            return g
        if max_edges <= 0:
            return g
        if g.num_edges() <= max_edges:
            return g

        # 创建要保留的边 ID 张量 [0, 1, 2, ..., max_edges-1]
        keep_eids = torch.arange(max_edges, dtype=torch.int64, device=g.device)

        # 裁剪边，保留原节点编号（relabel_nodes=False）
        trimmed = dgl.edge_subgraph(g, keep_eids, relabel_nodes=False)

        # 删除 DGL 自动附加的内部 ID 字段，确保所有图的 schema 一致
        if '_ID' in trimmed.edata:
            del trimmed.edata['_ID']
        if '_ID' in trimmed.ndata:
            del trimmed.ndata['_ID']

        return trimmed

    def _normalize_graph_schema(self, g: dgl.DGLGraph):
        """
        统一清理图的内部字段，确保所有图的 schema 一致。

        Args:
            g: 图对象

        Returns:
            清理后的图对象
        """
        if g is None:
            return g
        if '_ID' in g.edata:
            del g.edata['_ID']
        if '_ID' in g.ndata:
            del g.ndata['_ID']
        return g

    def get_graphs_for_subjects(
        self,
        t_idx: int,
        subj_ids: torch.Tensor,
        split_name: str = None,
        max_events_per_query: int = None,
    ) -> List[dgl.DGLGraph]:
        """
        获取指定时间片和主体的图数据，并在运行时按边数裁剪。

        Args:
            t_idx: 时间索引
            subj_ids: 主体实体 ID 列表
            split_name: 数据分割名称
            max_events_per_query: 每个查询实体的最大事件数

        Returns:
            图对象列表，与 subj_ids 一一对应
        """
        # 如果未指定 split_name，根据时间索引自动判断
        if split_name is None:
            split_name = 'train' if t_idx < self.train_test_split_idx else 'test'

        # 根据 split_name 加载对应的缓存数据
        if split_name == 'train':
            if self.train_cache_t != t_idx or self.train_cache is None:
                self._load_t(t_idx, split_name)
            subj_of_t, graphs_of_t = self.train_cache
        elif split_name == 'valid':
            if self.valid_cache_t != t_idx or self.valid_cache is None:
                self._load_t(t_idx, split_name)
            subj_of_t, graphs_of_t = self.valid_cache
        elif split_name == 'test':
            if self.test_cache_t != t_idx or self.test_cache is None:
                self._load_t(t_idx, split_name)
            subj_of_t, graphs_of_t = self.test_cache
        else:
            raise ValueError(f"Invalid split_name: {split_name}. Must be 'train', 'valid' or 'test'.")

        # 如果时间片为空，返回 None 列表
        if subj_of_t.numel() == 0:
            return [None for _ in range(subj_ids.shape[0])]

        # 构建主体 ID 到图索引的映射
        id2idx = {int(s.item()): i for i, s in enumerate(subj_of_t)}

        # 遍历每个查询主体，获取对应的图
        out = []
        for s in subj_ids.tolist():
            # 查找该主体对应的图的索引
            gi = id2idx.get(int(s), None)
            g = graphs_of_t[gi] if gi is not None else None
            # 获取裁剪后的图（如果有缓存则使用缓存）
            g = self._get_trimmed_graph(g, t_idx, split_name, s, max_events_per_query)
            out.append(g)

        return out

    def clear_cache(self):
        """
        清空所有缓存

        用于释放内存或在数据更新时强制重新加载数据
        """
        self.train_cache_t = None
        self.train_cache = None
        self.test_cache_t = None
        self.test_cache = None
        self.valid_cache_t = None
        self.valid_cache = None
        self._trimmed_cache.clear()


class BasicRGCNLayer(nn.Module):
    """
    关系感知注意力 RGCN 层
    """

    def __init__(
        self,
        h_dim: int,                 # 隐藏层维度
        num_rels: int,              # 关系数量
        bias: bool = True,          # 是否使用偏置
        use_attention: bool = True, # 是否使用注意力机制
        num_heads: int = 4,         # 注意力头数
        dropout: float = 0.1,       # Dropout 概率
        self_loop: bool = True,    # 是否添加自环
    ):
        super().__init__()
        
        # 保存配置参数
        self.h_dim = h_dim
        self.num_rels = num_rels
        self.use_attention = use_attention
        self.self_loop = self_loop

        # 关系嵌入由外部通过 set_relation_embedding() 设置
        self.rel_emb = None

        if use_attention:
            # ========== 注意力版本的参数 ==========
            
            # 自动调整 head 数，保证 h_dim 能被整除
            possible_heads = [8, 6, 5, 4, 3, 2, 1]
            for h in possible_heads:
                if h_dim % h == 0:
                    num_heads = h
                    break

            self.num_heads = num_heads
            self.head_dim = h_dim // num_heads  # 每个头的维度

            # 与公式一一对应的参数
            self.W_Q = nn.Linear(h_dim, h_dim, bias=False)   # Query 投影
            self.W_K = nn.Linear(h_dim, h_dim, bias=False)   # Key 投影
            self.W_1 = nn.Linear(h_dim, h_dim, bias=False)   # Message 投影

            # 关系分别用于 attention-query 和 message
            self.W_r_q = nn.Linear(h_dim, h_dim, bias=False)  # 关系 -> Query
            self.W_r_m = nn.Linear(h_dim, h_dim, bias=False)  # 关系 -> Message

            # 显式 self-loop 项（可选）
            self.W_self = nn.Linear(h_dim, h_dim, bias=bias) if self_loop else None

            # 激活函数和 Dropout
            self.activation = nn.ReLU()
            self.dropout = nn.Dropout(dropout)

        else:
            # ========== 非注意力版本的简化 RGCN 实现 ==========
            self.lin = nn.Linear(h_dim, h_dim, bias=False)
            self.W_self = nn.Linear(h_dim, h_dim, bias=bias) if self_loop else None
            self.activation = nn.ReLU()
            self.dropout = nn.Dropout(dropout)

    def forward(self, g: dgl.DGLGraph, h0: torch.Tensor) -> torch.Tensor:
        """
        前向传播：根据配置选择注意力版本或基础版本

        Args:
            g: 输入图
            h0: 节点初始特征 [num_nodes, h_dim]

        Returns:
            节点更新后的特征 [num_nodes, h_dim]
        """
        if self.use_attention:
            return self._attention_forward(g, h0)
        return self._basic_forward(g, h0)

    def _fetch_rel_vec(self, rel_ids: torch.Tensor) -> torch.Tensor:
        """
        统一获取关系嵌入

        Args:
            rel_ids: 关系 ID 张量

        Returns:
            关系嵌入张量
        """
        if self.rel_emb is None:
            raise ValueError("关系嵌入未设置！请先调用 set_relation_embedding()。")

        # 根据嵌入类型选择获取方式
        if isinstance(self.rel_emb, nn.Parameter):
            return self.rel_emb.index_select(0, rel_ids)
        elif isinstance(self.rel_emb, nn.Embedding):
            return self.rel_emb(rel_ids)
        else:
            return torch.index_select(self.rel_emb, 0, rel_ids)

    def _basic_forward(self, g: dgl.DGLGraph, h0: torch.Tensor) -> torch.Tensor:
        """
        简化版 RGCN（无注意力）：

        公式：h_o^{l+1} = sigma( (1/c_o) * sum (h_s W + r) + W_self h_o )

        Args:
            g: 输入图
            h0: 节点特征

        Returns:
            更新后的节点特征
        """
        # 确保图和输入在同一设备
        if h0.is_cuda and g.device.type != 'cuda':
            g = g.to(h0.device)

        with g.local_scope():
            # 节点特征线性变换
            src_msg = self.lin(h0)

            if g.num_edges() > 0:
                # 获取边类型并查询关系嵌入
                rel_ids = g.edata['type']
                rel_vec = self._fetch_rel_vec(rel_ids)
                
                # 保存到图的节点/边数据中
                g.ndata['src_msg'] = src_msg
                g.edata['rel_msg'] = rel_vec

                # 定义消息函数：src_msg + rel_msg
                def msg_func(edges):
                    return {'m': edges.src['src_msg'] + edges.data['rel_msg']}

                # 聚合消息到目标节点
                g.update_all(msg_func, dglfn.sum('m', 'agg'))
                agg = g.ndata['agg']
            else:
                # 无边时聚合结果为零
                agg = torch.zeros_like(h0)

            # Laplacian 归一化：(1/c_o) * sum
            if 'norm' in g.ndata:
                agg = agg * g.ndata['norm']

            out = agg
            
            # 添加自环
            if self.self_loop and self.W_self is not None:
                out = out + self.W_self(h0)

            # 激活和 Dropout
            out = self.activation(out)
            out = self.dropout(out)
            
            return out

    def _attention_forward(self, g: dgl.DGLGraph, h0: torch.Tensor) -> torch.Tensor:
        """
        关系感知注意力 RGCN
        Args:
            g: 输入图
            h0: 节点特征

        Returns:
            更新后的节点特征
        """
        if self.rel_emb is None:
            raise ValueError("关系嵌入未设置！请先调用 set_relation_embedding()。")

        # 确保设备一致
        if h0.is_cuda and g.device.type != 'cuda':
            g = g.to(h0.device)

        with g.local_scope():
            # ========== 节点投影到多头格式 ==========
            q = self.W_Q(h0).view(-1, self.num_heads, self.head_dim)   # Query
            k = self.W_K(h0).view(-1, self.num_heads, self.head_dim)   # Key
            src_msg = self.W_1(h0).view(-1, self.num_heads, self.head_dim)  # Message

            # 保存到节点数据
            g.ndata['q'] = q
            g.ndata['k'] = k
            g.ndata['src_msg'] = src_msg

            if g.num_edges() > 0:
                # ========== 获取边类型对应的关系嵌入 ==========
                rel_ids = g.edata['type']
                rel_vec = self._fetch_rel_vec(rel_ids)

                # 关系嵌入投影到多头格式
                rel_q = self.W_r_q(rel_vec).view(-1, self.num_heads, self.head_dim)  # 用于 Query
                rel_m = self.W_r_m(rel_vec).view(-1, self.num_heads, self.head_dim)  # 用于 Message

                g.edata['rel_q'] = rel_q
                g.edata['rel_m'] = rel_m

                # ========== 消息函数 ==========
                def msg_func(edges):
                    # q_{o,r} = h_o W_Q + r_q
                    q_or = edges.dst['q'] + edges.data['rel_q']
                    k_s = edges.src['k']

                    # 计算注意力分数：score = (q · k) / sqrt(d_k)
                    score = torch.sum(q_or * k_s, dim=-1) / math.sqrt(self.head_dim)

                    # 裁剪注意力分数，防止 FP16 下溢出导致 NaN
                    score = torch.clamp(score, min=-15.0, max=15.0)

                    # msg = h_s W_1 + r_m
                    msg = edges.src['src_msg'] + edges.data['rel_m']

                    return {
                        'score': score,   # [E, H] 注意力权重
                        'msg': msg        # [E, H, Dh] 消息向量
                    }

                # ========== 归约函数 ==========
                def reduce_func(nodes):
                    # 对邻居的消息进行加权求和
                    # alpha over neighbors: softmax
                    alpha = torch.softmax(nodes.mailbox['score'], dim=1)   # [B, N, H]

                    # 加权求和：sum alpha * msg
                    agg = torch.sum(alpha.unsqueeze(-1) * nodes.mailbox['msg'], dim=1)  # [B, H, Dh]

                    return {'agg': agg.reshape(-1, self.h_dim)}

                # 更新所有节点
                g.update_all(msg_func, reduce_func)
                agg = g.ndata['agg']
            else:
                agg = torch.zeros_like(h0)

            # ========== Laplacian 归一化 ==========
            # 只对邻域项做归一化：(1/c_o) * sum(...)
            if 'norm' in g.ndata:
                agg = agg * g.ndata['norm']

            out = agg
            
            # 添加自环
            if self.self_loop and self.W_self is not None:
                out = out + self.W_self(h0)

            # 激活和 Dropout
            out = self.activation(out)
            out = self.dropout(out)
            
            return out


class RelationConditionedStructureAdapter(nn.Module):
    """
    关系条件化的结构适配器

    接收节点表示 x 和关系嵌入 rel_cond，通过门控机制对结构表示进行关系相关的变换。

    """

    def __init__(self, dim: int, dropout: float = 0.1, bottleneck_ratio: float = 0.5):
        """
        Args:
            dim: 输入特征维度
            dropout: Dropout 概率
            bottleneck_ratio: 瓶颈层压缩比例
        """
        super().__init__()
        
        # 计算瓶颈层维度（通常比输入小）
        hidden_dim = max(1, int(dim * bottleneck_ratio))

        # 输入层归一化
        self.in_ln = nn.LayerNorm(dim * 2)

        # 降维投影：2d -> hidden_dim
        self.down = nn.Linear(dim * 2, hidden_dim)
        self.act = nn.GELU()         # 激活函数
        self.drop = nn.Dropout(dropout)
        # 升维投影：hidden_dim -> d
        self.up = nn.Linear(hidden_dim, dim)

        # 门控投影：2d -> d，输出 [0, 1] 范围的权重
        self.gate = nn.Linear(dim * 2, dim)

        # ========== 零初始化：确保训练初期 adapter 不干扰原始表示 ==========
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x: torch.Tensor, rel_cond: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 节点结构表示 [batch_size, dim]
            rel_cond: 关系条件向量 [batch_size, dim]

        Returns:
            适配后的表示 [batch_size, dim]
        """
        # 拼接节点表示和关系条件
        z = torch.cat([x, rel_cond], dim=-1)   # [B, 2d]
        z = self.in_ln(z)                       # LayerNorm

        # 计算残差变化量
        delta = self.down(z)
        delta = self.act(delta)
        delta = self.drop(delta)
        delta = self.up(delta)

        # 计算门控权重
        g = torch.sigmoid(self.gate(z))

        # 门控残差更新：原始 + 门控 * 变化
        out = x + g * delta
        return out


class RGCN_Clean(nn.Module):
    """
    RGCN 模型主类

    用于时序知识图谱推理的关系图卷积网络模型。

    核心功能：
    1. 管理时序图数据的加载
    2. 使用多层 RGCN 层编码历史图结构
    3. 关系条件化的结构适配
    """

    def __init__(
        self,
        num_ents: int,                           # 实体数量
        num_rels: int,                           # 关系类型数量
        h_dim: int,                              # 隐藏层维度
        dataset_name: str,                       # 数据集名称
        num_layers_rgcn: int = 2,                # RGCN 层数
        dropout: float = 0.1,                    # Dropout 概率
        self_loop: bool = True,                  # 是否添加自环
        device: Optional[torch.device] = None,  # 计算设备
        data_root: str = "./data",               # 数据根目录
        use_attention_rgcn: bool = True,         # 是否使用注意力
        rgcn_attention_heads: int = 4,           # 注意力头数
        train_test_split_idx: int = None,        # 训练/测试分界点
        max_events_per_query: int = 40,          # 每个查询最大事件数
    ):
        """
        初始化 RGCN 模型
        """
        super().__init__()

        # ========== 基本参数 ==========
        self.num_ents = num_ents
        self.h_dim = h_dim
        self.num_rels = num_rels
        # 确定设备（优先使用指定的，否则跟随实体嵌入的设备）
        self.device = device or torch.device('cpu')
        # 每个查询实体的最大事件数限制
        self.max_events_per_query = max_events_per_query

        # ========== 数据管理器 ==========
        self.data_mgr = SimpleDataManager(dataset_name, data_root, train_test_split_idx)
        
        # 实体嵌入和关系嵌入由外部设置（共享嵌入）
        self.ent_emb = None
        self.rel_emb = None

        # ========== RGCN 层堆叠 ==========
        self.use_attention_rgcn = use_attention_rgcn
        self.rgcn_layers = nn.ModuleList([
            BasicRGCNLayer(
                h_dim=h_dim,
                num_rels=num_rels,
                use_attention=use_attention_rgcn,
                num_heads=rgcn_attention_heads,
                dropout=dropout,
                self_loop=self_loop,
            )
            for _ in range(num_layers_rgcn)
        ])

        # ========== 关系条件化的结构适配器 ==========
        self.structure_adapter = RelationConditionedStructureAdapter(
            dim=h_dim,
            dropout=dropout,
            bottleneck_ratio=0.5
        )

    def set_entity_embedding(self, ent_emb):
        """
        设置实体嵌入（共享嵌入）

        Args:
            ent_emb: 实体嵌入张量或参数，通常从外部模型传入
        """
        self.ent_emb = ent_emb
        if ent_emb is not None:
            self.device = ent_emb.device

    def set_relation_embedding(self, rel_emb):
        """
        设置共享的关系嵌入

        Args:
            rel_emb: 关系嵌入张量或参数，维度应为 [2*num_rels, h_dim]
                     （包含正向和反向关系）
        """
        if rel_emb is None:
            raise ValueError("关系嵌入不能为None")

        # ========== 验证关系嵌入的维度 ==========
        if isinstance(rel_emb, (nn.Parameter, torch.Tensor)):
            expected_size = 2 * self.num_rels  # 考虑正向和反向关系
            actual_size = rel_emb.size(0)
            if actual_size != expected_size:
                raise ValueError(
                    f"关系嵌入大小不匹配！"
                    f"expected: {expected_size} (2 * num_rels), got: {actual_size}"
                )
            if rel_emb.size(1) != self.h_dim:
                raise ValueError(
                    f"关系嵌入维度不匹配！"
                    f"expected: {self.h_dim}, got: {rel_emb.size(1)}"
                )

        # 在 RGCN_Clean 自身也保存一份，供 relation-conditioned adapter 使用
        self.rel_emb = rel_emb

        # 将关系嵌入设置到所有 RGCN 层
        for layer in self.rgcn_layers:
            layer.rel_emb = rel_emb

    def _fetch_rel_vec(self, rel_ids: torch.Tensor) -> torch.Tensor:
        """
        从 RGCN_Clean 自身持有的共享关系嵌入中取出关系向量，
        供 relation-conditioned structure adapter 使用。

        Args:
            rel_ids: 关系 ID 张量

        Returns:
            关系嵌入向量
        """
        if self.rel_emb is None:
            raise ValueError("关系嵌入未设置！请先调用 set_relation_embedding()。")

        if isinstance(self.rel_emb, nn.Parameter):
            return self.rel_emb.index_select(0, rel_ids)
        elif isinstance(self.rel_emb, nn.Embedding):
            return self.rel_emb(rel_ids)
        else:
            return torch.index_select(self.rel_emb, 0, rel_ids)

    def _gather_subject_repr(self, g: dgl.DGLGraph, h: torch.Tensor, subj_id: int) -> torch.Tensor:
        """
        从图中提取指定主体实体的表示

        Args:
            g: 输入图
            h: 图中所有节点的特征 [num_nodes, h_dim]
            subj_id: 目标主体实体 ID

        Returns:
            主体实体的特征向量 [h_dim]
        """
        # 获取图中节点的全局 ID
        ids = g.ndata['id']
        # 找到目标主体节点的位置掩码
        mask = (ids == int(subj_id))
        
        if mask.any():
            # 找到目标节点的索引
            idx = torch.nonzero(mask, as_tuple=False)[0].item()
            return h[idx].to(self.device)
        
        # 如果没找到目标节点，返回图中所有节点的平均特征作为兜底
        return h.mean(dim=0).to(self.device)

    def forward(
        self,
        query_entity_ids: torch.Tensor,   # 查询实体 ID 列表
        rel_ids: torch.Tensor,              # 关系 ID 列表
        current_time_idx: int,              # 当前时间索引
        eval_mode: bool = False,             # 是否为评估模式
        split_name: str = 'train'           # 数据分割名称
    ) -> torch.Tensor:
        """
        RGCN 前向传播

        流程：
        1. 取出当前时间片每个查询实体对应的历史子图
        2. 使用共享实体嵌入初始化子图节点表示 h^{(0)}
        3. 经过多层 BasicRGCNLayer 逐层更新节点状态：
               h^{(0)} -> h^{(1)} -> ... -> h^{(L)}
        4. 从每个子图中取出查询实体对应的最终隐藏状态 h_{s_q}^{(L)}
        5. 使用关系条件化的结构适配器对表示进行变换后返回

        Args:
            query_entity_ids: 查询实体 ID 列表 [batch_size]
            rel_ids: 关系 ID 列表 [batch_size]
            current_time_idx: 当前时间索引
            eval_mode: 是否为评估模式
            split_name: 数据分割名称（'train', 'valid' 或 'test'）

        Returns:
            每个查询实体的最终表示 [batch_size, h_dim]
        """
        # 检查实体嵌入是否已设置
        if self.ent_emb is None:
            raise ValueError("Entity embedding not set. Call set_entity_embedding() first.")

        # 确定是否为训练模式
        is_training = not eval_mode

        # ========== 获取当前时间片每个查询实体的历史图数据 ==========
        graphs = self.data_mgr.get_graphs_for_subjects(
            int(current_time_idx),
            query_entity_ids.detach().cpu(),
            split_name=split_name,
            max_events_per_query=self.max_events_per_query,
        )
        
        batch_graphs = []  # 存储有效的图
        batch_owner = []   # 记录哪些查询实体有有效的图

        # 筛选出有效的图（非空且有节点）
        for i, (sid, g) in enumerate(zip(query_entity_ids.tolist(), graphs)):
            if g is None or g.num_nodes() == 0:
                batch_graphs.append(None)
            else:
                batch_graphs.append(g.to(self.device))
                batch_owner.append(i)

        B = query_entity_ids.shape[0]  # 批次大小
        outputs = [None] * B  # 存储每个查询实体的输出表示

        # ========== 如果有任何有效的图，进行 RGCN 处理 ==========
        if any(g is not None for g in batch_graphs):
            # 提取有效图的索引和图列表
            valid_pairs = [(i, g) for i, g in enumerate(batch_graphs) if g is not None]
            valid_idx = [i for i, _ in valid_pairs]  # 有效图对应的原始索引
            g_list = [g for _, g in valid_pairs]    # 有效的图列表

            # 将多个图批处理成一个大图以提高效率
            g_list = [g.to(self.device) for g in g_list]
            bg = dgl.batch(g_list)  # 批处理图
            bg = bg.to(self.device)

            # 获取批处理图中所有节点的全局 ID
            node_global_ids = bg.ndata['id'].to(self.device)

            # 使用全局实体嵌入初始化节点特征
            h0 = self.ent_emb[node_global_ids]
            h = h0

            # ========== 通过多层 RGCN 层更新节点表示 ==========
            for layer in self.rgcn_layers:
                h = layer(bg, h)

            # ========== 【提速优化】直接利用每张图的节点数在连续内存上切片 ==========
            # 获取每个子图的节点数量列表
            ns = bg.batch_num_nodes().tolist()
            # 获取合并图后的全局节点 ID 张量
            ids = bg.ndata['id']

            cursor = 0  # 当前处理位置
            for out_pos, n in zip(valid_idx, ns):
                # 切出当前子图的特征
                h_sg = h[cursor: cursor + n]
                # 切出当前子图的节点 ID
                ids_sg = ids[cursor: cursor + n]
                # 获取查询主体 ID
                s_id = int(query_entity_ids[out_pos].item())

                # 直接在张量上寻找目标实体
                mask = (ids_sg == s_id)
                if mask.any():
                    idx = torch.nonzero(mask, as_tuple=False)[0].item()
                    outputs[out_pos] = h_sg[idx]
                else:
                    # 如果没找到，使用平均特征
                    outputs[out_pos] = h_sg.mean(dim=0)

                cursor += n

        # ========== 静态嵌入兜底：为没有历史图信息的实体使用全局静态嵌入 ==========
        for i in range(B):
            if outputs[i] is None:
                sid = int(query_entity_ids[i].item())
                # 直接使用该实体的全局静态嵌入作为表示
                # self.ent_emb 是在 model.py 中传入的 shared_ent_emb，它是全局可学习的参数
                outputs[i] = self.ent_emb[sid]

        # 确保万无一失
        if any(o is None for o in outputs):
             raise ValueError("严重错误：静态嵌入兜底失败，请检查 self.ent_emb 是否已正确初始化。")

        # 将所有输出堆叠成张量
        outputs = [out.to(self.device) for out in outputs]
        X = torch.stack(outputs, dim=0).to(self.device)  # [B, h_dim]

        # ========== 关系条件化的结构适配 ==========
        rel_cond = self._fetch_rel_vec(rel_ids.to(self.device))
        X = self.structure_adapter(X, rel_cond)
        
        return X
