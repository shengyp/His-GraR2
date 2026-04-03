
from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import autocast_if_available, get_total_rank
from aggregator import HistoricalEmbeddingAggregator
from rgcn_model import RGCN_Clean

# ========== SafeBatchNorm1d：安全的批归一化层 ==========
class SafeBatchNorm1d(nn.BatchNorm1d):
    """
    安全的批归一化层

    在标准 BatchNorm1d 基础上增加了对小批量（batch_size < 2）的处理，
    避免训练时因批量过小导致的数值不稳定问题。
    """

    def forward(self, x):
        """
        前向传播

        Args:
            x (torch.Tensor): 输入张量

        Returns:
            torch.Tensor: 归一化后的张量
        """
        # 如果在训练模式且批量大小小于2，使用非训练模式的归一化
        # 原因：batch_size=1 时无法计算有意义的方差
        if self.training and x.dim() == 2 and x.size(0) < 2:
            return F.batch_norm(
                x, self.running_mean, self.running_var,
                self.weight, self.bias, training=False,
                momentum=self.momentum, eps=self.eps
            )
        # 否则使用标准的批归一化
        return super().forward(x)


# ========== ConvTransE：卷积 TransE 解码器 ==========

class ConvTransE(nn.Module):
    """
    卷积 TransE 解码器

    使用卷积神经网络对 TransE 模型进行增强，用于知识图谱的链接预测任务。
    通过 2D 卷积提取实体-关系对的特征，然后通过全连接层预测目标实体。

    架构流程：
    1. 输入变换：将实体和关系嵌入拼接为 2D 张量 [batch, 1, 2, d]
    2. 卷积层：两层 2D 卷积提取空间特征
    3. 全连接层：两层全连接进行预测
    4. 输出：与所有实体嵌入的点积相似度分数
    """

    def __init__(self, num_entities: int, embedding_dim: int, dropout: float = 0.2):
        """
        初始化 ConvTransE 解码器

        Args:
            num_entities (int): 实体数量
            embedding_dim (int): 嵌入维度
            dropout (float): Dropout 概率，默认0.2
        """
        super().__init__()
        self.num_entities = num_entities
        self.embedding_dim = embedding_dim

        # ========== 批归一化层 ==========
        # 使用较低的动量 (0.05) 以适应小批量训练的统计量
        self.bn0 = nn.BatchNorm2d(1, momentum=0.05, eps=1e-5)      # 输入归一化
        self.bn1 = nn.BatchNorm2d(32, momentum=0.05, eps=1e-5)     # 第一卷积层输出归一化
        self.bn2 = nn.BatchNorm2d(64, momentum=0.05, eps=1e-5)     # 第二卷积层输出归一化
        self.bn3 = SafeBatchNorm1d(embedding_dim, momentum=0.01, eps=1e-5)  # 最终输出归一化

        # ========== Dropout 层 ==========
        self.inp_drop = nn.Dropout(dropout)           # 输入 Dropout
        self.feature_map_drop = nn.Dropout2d(dropout) # 特征图 Dropout（2D dropout）
        self.hidden_drop = nn.Dropout(dropout * 1.5)  # 隐藏层 Dropout（更高概率）

        # ========== 卷积层 ==========
        # 3x3 卷积核，无填充 (padding=1 保持尺寸)
        # 输入通道 1 -> 输出通道 32
        self.conv1 = nn.Conv2d(1, 32, (3, 3), 1, 1, bias=True)
        # 输入通道 32 -> 输出通道 64
        self.conv2 = nn.Conv2d(32, 64, (3, 3), 1, 1, bias=True)

        # ========== 全连接层 ==========
        # 压缩特征：64*d -> 2*d
        self.fc1 = nn.Linear(64 * embedding_dim, 2 * embedding_dim)
        # 输出预测向量：2*d -> d
        self.fc2 = nn.Linear(2 * embedding_dim, embedding_dim)

        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """
        平衡稳定性和性能的权重初始化

        使用 Kaiming 正态分布初始化卷积层权重（适应 ReLU 激活），
        Xavier 均匀分布初始化全连接层权重。
        偏置项使用小范围均匀分布初始化。
        """
        # 卷积层权重初始化：Kaiming 正态分布，适合 ReLU 激活
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu', a=0.1)
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_out', nonlinearity='relu', a=0.1)

        # 全连接层权重初始化：Xavier 均匀分布
        nn.init.xavier_uniform_(self.fc1.weight, gain=0.3)
        nn.init.xavier_uniform_(self.fc2.weight, gain=0.3)

        # 偏置项初始化：小范围均匀分布 [-0.01, 0.01]
        if self.conv1.bias is not None:
            nn.init.uniform_(self.conv1.bias, -0.01, 0.01)
        if self.conv2.bias is not None:
            nn.init.uniform_(self.conv2.bias, -0.01, 0.01)
        if self.fc1.bias is not None:
            nn.init.uniform_(self.fc1.bias, -0.01, 0.01)
        if self.fc2.bias is not None:
            nn.init.uniform_(self.fc2.bias, -0.01, 0.01)

    def forward(self, e1_embedded, rel_embedded, ent_emb):
        """
        前向传播：通过卷积网络预测目标实体

        Args:
            e1_embedded (torch.Tensor): 查询实体嵌入 [batch_size, emb_dim]
            rel_embedded (torch.Tensor): 关系嵌入 [batch_size, emb_dim]
            ent_emb (torch.Tensor): 所有实体嵌入 [num_entities, emb_dim]

        Returns:
            torch.Tensor: 预测分数 [batch_size, num_entities]
        """
        # ========== 输入变换 ==========
        # 拼接查询实体和关系嵌入
        x = torch.cat([e1_embedded, rel_embedded], 1)         # [B, 2d]
        # 重塑为 2D 张量，添加通道维度
        x = x.view(-1, 1, 2, self.embedding_dim)              # [B, 1, 2, d]

        # ========== 第一卷积块 ==========
        x = self.bn0(x); x = self.inp_drop(x)                 # 输入归一化和 dropout
        x = self.conv1(x); x = self.bn1(x); x = F.relu(x)     # 卷积 + 归一化 + ReLU
        x = self.feature_map_drop(x)                          # 特征图 dropout

        # ========== 第二卷积块 ==========
        x = self.conv2(x); x = self.bn2(x); x = F.relu(x)     # 卷积 + 归一化 + ReLU
        x = self.feature_map_drop(x)                          # 特征图 dropout

        # ========== 特征聚合 ==========
        # 全局平均池化：沿空间维度聚合
        x = x.mean(dim=2)                                     # [B, 64, d]
        # 展平为向量
        x = x.view(x.size(0), 64 * self.embedding_dim)        # [B, 64*d]

        # ========== 全连接层 ==========
        x = self.fc1(x); x = F.relu(x); x = self.hidden_drop(x)  # 第一全连接层
        x = self.fc2(x); x = self.hidden_drop(x)                 # 第二全连接层
        x = self.bn3(x)                                       # 最终归一化

        # ========== 温度缩放和数值稳定性 ==========
        eps = 1e-8
        temperature = 0.8  # 温度参数，控制 softmax 的平滑度
        x_scaled = x / temperature

        # 扩大 clamp 范围以避免截断梯度
        x_scaled = torch.clamp(x_scaled, min=-20, max=20)

        # ========== 计算与所有实体的相似度 ==========
        # 强制使用 FP32 精度，防止超大矩阵点积溢出
        with torch.cuda.amp.autocast(enabled=False):
            # 转换为 FP32
            x_fp32 = x_scaled.float()
            ent_emb_fp32 = ent_emb.float()
            
            # 计算点积相似度：[batch, num_entities]
            scores = torch.mm(x_fp32, ent_emb_fp32.transpose(1, 0))

            # ========== 数值稳定性检查 ==========
            if torch.any(torch.isnan(scores)) or torch.any(torch.isinf(scores)):
                # 如果出现 NaN 或 Inf，使用归一化点积
                x_norm = torch.norm(x.float(), p=2, dim=-1, keepdim=True).clamp(min=eps)
                x_normalized = x.float() / x_norm
                ent_emb_norm = torch.norm(ent_emb_fp32, p=2, dim=-1, keepdim=True).clamp(min=eps)
                ent_emb_normalized = ent_emb_fp32 / ent_emb_norm
                # 乘以 5.0 恢复相似度 scale
                scores = torch.mm(x_normalized, ent_emb_normalized.transpose(1, 0)) * 5.0

        return scores


# ========== DualEncoderModel：双编码器主模型 ==========

class DualEncoderModel(nn.Module):
    """
    双编码器模型：Subject-centric 和 Object-centric 独立编码器

    时序知识图谱的完整模型，包含：
    1. 共享的历史嵌入聚合器 (HistoricalEmbeddingAggregator)
    2. 共享的 RGCN-GRU 图编码器
    3. Subject-centric 解码器（用于预测客体）
    4. Object-centric 解码器（用于预测主体）

    支持两种预测模式：
    - subject 预测: (s,r) → o (正向关系)
    - object 预测: (o,r) → s (逆向关系)

    采用参数共享策略大幅减少模型参数量。
    """

    def __init__(self, dataset_name, num_nodes, num_rels, embd_dim, hidden_dim,
                 n_head, num_hidden_layers, d_k, d_v, d_inner, dropout, self_loop,
                 skip_connect, entity_prediction, relation_prediction,
                 use_cuda, gpu, dataset_path, eval_bz,
                 enable_cache, cache_size, num_workers,
                 train_last_time_idx: int = 1, topk_history: int = 16,
                 time_decay_lambda: float = 0.005, rgcn_layers: int = 1,
                 rgcn_max_events_per_query: int = 40):
        """
        初始化双编码器模型
        """
        super().__init__()

        # ========== 基本参数 ==========
        self.num_nodes = num_nodes      # 实体数量
        self.num_rels = num_rels        # 关系数量
        self.embd_dim = embd_dim        # 嵌入维度
        self.eval_bz = eval_bz          # 评测批次大小
        self.train_last_time_idx = int(train_last_time_idx)  # 训练数据最后一个时间索引

        # ========== 共享实体嵌入 ==========
        # 所有编码器共享同一实体嵌入矩阵
        self.shared_ent_emb = nn.Parameter(torch.zeros(num_nodes, embd_dim))
        nn.init.xavier_uniform_(self.shared_ent_emb, gain=0.3)

        # ========== 共享关系嵌入 ==========
        # 包含正向和逆向关系：[num_rels, d] + [num_rels, d]
        self.shared_rel_emb = nn.Parameter(torch.zeros(num_rels * 2, embd_dim))

        # 分离初始化正向和逆向关系嵌入
        with torch.no_grad():
            nn.init.xavier_uniform_(self.shared_rel_emb[:num_rels], gain=0.3)      # 正向关系 [0:num_rels]
            nn.init.xavier_uniform_(self.shared_rel_emb[num_rels:], gain=0.3)     # 逆向关系 [num_rels:2*num_rels]

        # 输出关系嵌入初始化信息
        print("relation embeddings initialized:")
        print(f"   - Forward relations: [0:{num_rels}]")
        print(f"   - Inverse relations: [{num_rels}:{num_rels*2}]")
        print(f"   - Total relation embeddings: {num_rels * 2}")

        print("Initializing shared components...")

        # ========== 计算最大位置嵌入数量 ==========
        # 确保覆盖所有可能的时间索引
        max_embeddings = max(8192, train_last_time_idx * 2)

        # ========== 初始化共享的历史嵌入聚合器 ==========
        # 训练和测试使用同一个聚合器，通过全局时间索引无缝衔接
        self.shared_aggregator = HistoricalEmbeddingAggregator(
            dataset_path=dataset_path, 
            num_rels=num_rels, 
            d_model=embd_dim,
            n_head=n_head, 
            n_layers=num_hidden_layers, 
            d_k=d_k, 
            d_v=d_v, 
            d_inner=d_inner,
            dropout=dropout, 
            dataset_name=dataset_name, 
            topk_history=topk_history,
            time_decay_lambda=time_decay_lambda,
            max_position_embeddings=max_embeddings
        )

        # 训练和测试共享同一个聚合器实例
        self.shared_aggregator_test = self.shared_aggregator

        # ========== 初始化共享的 RGCN 编码器 ==========
        self.shared_rgcn = RGCN_Clean(
            num_ents=num_nodes,
            num_rels=num_rels,
            h_dim=embd_dim,
            dataset_name=dataset_name,
            num_layers_rgcn=rgcn_layers,
            dropout=dropout,
            self_loop=self_loop,
            # 数据根目录：从 dataset_path 提取
            data_root=dataset_path.replace(f'/{dataset_name}', '') if dataset_path else './data',
            use_attention_rgcn=True,
            rgcn_attention_heads=n_head,
            max_events_per_query=rgcn_max_events_per_query,
        )

        # 设置关系嵌入到 RGCN 模块
        self.shared_rgcn.set_relation_embedding(self.shared_rel_emb)

        # ========== 绑定编码器 ==========
        # Subject 和 Object 编码器都使用共享模块（参数共享）
        self.subject_aggregator = self.shared_aggregator
        self.object_aggregator = self.shared_aggregator
        self.subject_rgcn = self.shared_rgcn
        self.object_rgcn = self.shared_rgcn

        # ========== 门控融合层 ==========
        # 将历史聚合器和 RGCN 的输出进行融合
        self.fusion_gate = nn.Sequential(
            nn.Linear(embd_dim * 2, embd_dim),  # 拼接两个输出
            nn.Sigmoid()                          # 输出门控权重 [0, 1]
        )

        # ========== 层归一化 ==========
        # 用于稳定输入到解码器的分布
        self.output_ln = nn.LayerNorm(embd_dim)

        # 输出组件初始化信息
        print(f"   Shared aggregator: {type(self.shared_aggregator).__name__}")
        print(f"   Shared RGCN: {type(self.shared_rgcn).__name__}")
        print(f"   Fusion: Gated fusion with residual connection")
        print(f"   Parameter reduction: ~66% (3 modules -> 1 module each)")

        # ========== 解码器头 ==========
        # Subject 预测解码器：用于 (s,r) -> o
        self.subject_head = ConvTransE(num_nodes, embd_dim, dropout=dropout)
        # Object 预测解码器：用于 (o,r) -> s
        self.object_head = ConvTransE(num_nodes, embd_dim, dropout=dropout)

        # ========== 损失函数 ==========
        # 使用标签平滑的交叉熵损失，防止过拟合
        self.cross_entropy_loss = nn.CrossEntropyLoss(label_smoothing=0.1)

    def forward(self, triples: torch.Tensor, all_ans_list, agg_time_idx: int, rgcn_time_idx: int = None,
                mode_lk: str = None, prediction_type='subject', current_time_triples: torch.Tensor = None,
                split_name: str = None):
        """
        双编码器前向传播

        根据预测类型（subject 或 object）调用对应的编码器进行推理。

        Args:
            triples: 三元组数据 [batch_size, 3] (s, r, o)
            all_ans_list: 过滤答案列表，用于评测时的负采样过滤
            agg_time_idx: 历史聚合时间索引
            rgcn_time_idx: 图编码时间索引，默认等于 agg_time_idx
            mode_lk: 模式标识符，'Training' 或 'Test'
            prediction_type: 预测类型，'subject' 或 'object'
            current_time_triples: 当前时间步的三元组
            split_name: 数据划分名称

        Returns:
            训练模式：返回损失值
            测试模式：返回评测指标 (mrr_filter, mrr, ranks, ranks_f)
        """
        # 设置默认的 RGCN 时间索引
        if rgcn_time_idx is None:
            rgcn_time_idx = agg_time_idx

        # 自动判断模式
        if mode_lk is None:
            mode_lk = rgcn_time_idx if isinstance(rgcn_time_idx, str) else "Test"

        # 数据迁移到模型设备
        device = self.shared_ent_emb.device
        triples = triples.to(device).long()

        # ========== 根据模式设置时间索引 ==========
        if mode_lk == 'Training':
            # 训练模式：历史和图使用相同时间索引
            history_time_idx = int(agg_time_idx)
            graph_time_idx = int(agg_time_idx)
        else:
            # 测试模式：分别设置历史和图时间索引
            history_time_idx = int(agg_time_idx)
            graph_time_idx = int(rgcn_time_idx)

        # ========== 根据预测类型调用对应的前向方法 ==========
        if prediction_type == 'subject':
            # Subject 预测: (s,r) -> o（正向关系）
            return self._subject_centric_forward(
                triples, all_ans_list, history_time_idx, graph_time_idx, mode_lk, agg_time_idx,
                current_time_triples=current_time_triples, split_name=split_name
            )
        elif prediction_type == 'object':
            # Object 预测: (o,r) -> s（逆向关系）
            return self._object_centric_forward(
                triples, all_ans_list, history_time_idx, graph_time_idx, mode_lk, agg_time_idx,
                current_time_triples=current_time_triples, split_name=split_name
            )
        else:
            raise ValueError(f"Unsupported prediction_type: {prediction_type}. Use 'subject' or 'object'.")

    def _subject_centric_forward(self, triples, all_ans_list, history_time_idx, graph_time_idx,
                                 mode_lk, time_idx, current_time_triples=None, split_name=None):
        """
        Subject-centric 预测: (s,r) -> o - 使用正向关系

        Args:
            triples: 三元组数据 [batch_size, 3] (s, r, o)
            all_ans_list: 过滤答案列表
            history_time_idx: 历史时间索引
            graph_time_idx: 图时间索引
            mode_lk: 模式标识符
            time_idx: 时间索引

        Returns:
            训练模式：损失值
            测试模式：评测指标
        """
        # 设置实体嵌入到 RGCN 模块
        self.shared_rgcn.set_entity_embedding(self.shared_ent_emb)

        # 编码：融合历史聚合器和 RGCN 的输出
        fused = self._encode_subject_centric(
            triples, history_time_idx, graph_time_idx, (mode_lk != 'Training'), mode_lk,
            current_time_triples=current_time_triples, split_name=split_name
        )

        # 提取关系 ID 并获取关系嵌入
        r_ids = triples[:, 1].long()
        r_emb = self.shared_rel_emb[r_ids]  # 正向关系嵌入

        # 解码：预测目标实体
        score = self.subject_head(fused, r_emb, self.shared_ent_emb)

        # ========== 训练模式 ==========
        if mode_lk == 'Training':
            target = triples[:, 2].long()  # 真实客体标签
            loss = self.cross_entropy_loss(score, target)
            return loss

        # ========== 测试模式 ==========
        return self._evaluate_predictions(triples, score, all_ans_list, graph_time_idx, mode_lk, local_time_idx=history_time_idx)

    def _object_centric_forward(self, triples, all_ans_list, history_time_idx, graph_time_idx,
                                mode_lk, time_idx, current_time_triples=None, split_name=None):
        """
        Object-centric 预测: (o,r) -> s - 使用逆向关系

        Args:
            triples: 三元组数据 [batch_size, 3] (s, r, o)
            all_ans_list: 过滤答案列表
            history_time_idx: 历史时间索引
            graph_time_idx: 图时间索引
            mode_lk: 模式标识符
            time_idx: 时间索引

        Returns:
            训练模式：损失值
            测试模式：评测指标
        """
        # 设置实体嵌入到 RGCN 模块
        self.shared_rgcn.set_entity_embedding(self.shared_ent_emb)

        # 编码：融合历史聚合器和 RGCN 的输出
        fused = self._encode_object_centric(
            triples, history_time_idx, graph_time_idx, (mode_lk != 'Training'), mode_lk,
            current_time_triples=current_time_triples, split_name=split_name
        )

        # 提取关系 ID 并获取逆向关系嵌入
        # 注意：逆向关系的索引 = 原关系索引 + num_rels
        r_ids = triples[:, 1].long() + self.num_rels
        r_emb = self.shared_rel_emb[r_ids]  # 逆向关系嵌入

        # 解码：预测目标实体
        score = self.object_head(fused, r_emb, self.shared_ent_emb)

        # ========== 训练模式 ==========
        if mode_lk == 'Training':
            target = triples[:, 0].long()  # 真实主体标签
            loss = self.cross_entropy_loss(score, target)
            return loss

        # ========== 测试模式 ==========
        # 将 (o, r_inv, s) 转换为评测格式
        obj_triples_for_eval = torch.stack(
            [triples[:, 2], r_ids, triples[:, 0]], dim=1  # [o, r_inverse, s]
        )
        return self._evaluate_predictions(obj_triples_for_eval, score, all_ans_list, graph_time_idx, mode_lk, local_time_idx=history_time_idx)

    def _gated_fusion(self, agg_out, rgcn_out, static_emb):
        """
        通用门控融合函数
        将历史聚合器和 RGCN 的输出进行门控融合，并加入残差连接和归一化。

        Args:
            agg_out: 历史聚合器的输出 [batch_size, emb_dim]
            rgcn_out: RGCN 模块的输出 [batch_size, emb_dim]
            static_emb: 静态实体嵌入 [batch_size, emb_dim]

        Returns:
            融合后的表示 [batch_size, emb_dim]
        """
        # 门控融合
        concat = torch.cat([agg_out, rgcn_out], dim=-1)  # [B, 2d]
        g = self.fusion_gate(concat)  # 门控权重 [B, d]
        
        # 加权融合：g 控制历史聚合器的权重，(1-g) 控制 RGCN 的权重
        fused = g * agg_out + (1 - g) * rgcn_out

        # 残差连接（加上静态嵌入）
        fused = fused + static_emb

        # 层归一化
        fused = self.output_ln(fused)

        return fused

    def _encode_subject_centric(self, triples, history_time_idx, graph_time_idx, eval_mode,
                               mode_lk, current_time_triples=None, split_name=None):
        """
        Subject-centric 编码：基于 (s,r) 编码历史和图结构信息 - 使用正向关系

        Args:
            triples: 三元组数据 [batch_size, 3] (s, r, o)
            history_time_idx: 历史时间索引
            graph_time_idx: 图时间索引
            eval_mode: 是否为评测模式
            mode_lk: 模式标识符

        Returns:
            融合后的实体表示 [batch_size, emb_dim]
        """
        agg_module = self.shared_aggregator
        
        # 确定数据划分名称
        if split_name is None:
            split_name = 'train' if mode_lk == 'Training' else 'test'

        # 设置聚合器的 split_name，用于数据加载
        agg_module.split_name = split_name

        # 使用完整的共享关系嵌入（包含正向和逆向）
        full_rel_emb = self.shared_rel_emb

        # ========== 获取历史聚合器的输出 ==========
        agg_out = agg_module(
            triples=triples,
            time_idx=int(history_time_idx),
            ent_embeds=self.shared_ent_emb,
            rel_embeds=full_rel_emb,
            direction='forward',  # 正向关系
            split_name=split_name,
            current_time_triples=current_time_triples if current_time_triples is not None else triples,
        )

        # 确定查询实体和关系
        entity_ids = triples[:, 0].long()  # 查询主体实体
        r_ids = triples[:, 1].long()       # 正向关系

        # ========== 获取 RGCN 模块的输出 ==========
        rgcn_out = self.shared_rgcn(
            query_entity_ids=entity_ids,
            rel_ids=r_ids,
            current_time_idx=int(graph_time_idx),
            eval_mode=eval_mode,
            split_name=split_name
        )

        # ========== 门控融合 ==========
        s_ids = triples[:, 0].long()
        static_emb = self.shared_ent_emb[s_ids]  # 静态嵌入
        fused = self._gated_fusion(agg_out, rgcn_out, static_emb)

        return fused

    def _encode_object_centric(self, triples, history_time_idx, graph_time_idx, eval_mode,
                              mode_lk, current_time_triples=None, split_name=None):
        """
        Object-centric 编码：基于 (o,r) 编码历史和图结构信息 - 使用逆向关系

        Args:
            triples: 三元组数据 [batch_size, 3] (s, r, o)
            history_time_idx: 历史时间索引
            graph_time_idx: 图时间索引
            eval_mode: 是否为评测模式
            mode_lk: 模式标识符

        Returns:
            融合后的实体表示 [batch_size, emb_dim]
        """
        agg_module = self.shared_aggregator
        
        # 确定数据划分名称
        if split_name is None:
            split_name = 'train' if mode_lk == 'Training' else 'test'

        # 设置聚合器的 split_name
        agg_module.split_name = split_name

        # 使用完整的共享关系嵌入
        full_rel_emb = self.shared_rel_emb

        # ========== 获取历史聚合器的输出 ==========
        agg_out = agg_module(
            triples=triples,
            time_idx=int(history_time_idx),
            ent_embeds=self.shared_ent_emb,
            rel_embeds=full_rel_emb,
            direction='inverse',  # 逆向关系
            split_name=split_name,
            current_time_triples=current_time_triples if current_time_triples is not None else triples,
        )

        # 确定查询实体和关系
        entity_ids = triples[:, 2].long()  # 查询客体实体
        r_ids = triples[:, 1].long() + self.num_rels  # 逆向关系（偏移）

        # ========== 获取 RGCN 模块的输出 ==========
        rgcn_out = self.shared_rgcn(
            query_entity_ids=entity_ids,
            rel_ids=r_ids,
            current_time_idx=int(graph_time_idx),
            eval_mode=eval_mode,
            split_name=split_name
        )

        # ========== 门控融合 ==========
        o_ids = triples[:, 2].long()
        static_emb = self.shared_ent_emb[o_ids]  # 静态嵌入
        fused = self._gated_fusion(agg_out, rgcn_out, static_emb)

        return fused

    def _evaluate_predictions(self, triples, score, all_ans_list, global_time_idx, mode_lk, local_time_idx=None):
        """
        统一的评测逻辑

        支持全局过滤和按时间片的在线过滤两种模式。

        Args:
            triples: 三元组数据
            score: 预测分数 [batch, num_entities]
            all_ans_list: 过滤答案（字典或列表）
            global_time_idx: 全局时间索引
            mode_lk: 模式标识符
            local_time_idx: 局部时间索引

        Returns:
            (0.0, mrr_filter, mrr, ranks, ranks_f)
        """
        rel_predict = 0  # 实体预测模式

        # 使用局部时间索引（如果提供）
        eval_time_idx = local_time_idx if local_time_idx is not None else global_time_idx

        # 无过滤评测
        if all_ans_list is None:
            all_mrr_filter, all_mrr, ranks_f, ranks = get_total_rank(
                triples, score, None, self.eval_bz, rel_predict,
                None, None, self.num_rels
            )
            return 0.0, all_mrr_filter, all_mrr, ranks, ranks_f

        # ========== 根据 all_ans_list 类型选择过滤模式 ==========
        if isinstance(all_ans_list, dict):
            # 字典类型：全局过滤模式 (Global Filtering)
            # all_ans_list 是从训练开始到当前时间的所有答案
            all_mrr_filter, all_mrr, ranks_f, ranks = get_total_rank(
                triples, score, all_ans_list, self.eval_bz, rel_predict,
                None, eval_time_idx, self.num_rels
            )
        else:
            # 列表类型：时间在线过滤模式 (Online Filtering)
            # all_ans_list 是当前时间片的答案列表
            all_mrr_filter, all_mrr, ranks_f, ranks = get_total_rank(
                triples, score, None, self.eval_bz, rel_predict,
                all_ans_list, eval_time_idx, self.num_rels
            )
            
        return 0.0, all_mrr_filter, all_mrr, ranks, ranks_f


# 别名定义，保持向后兼容
Model = DualEncoderModel
