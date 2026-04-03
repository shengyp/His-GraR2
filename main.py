
import csv
import datetime
import argparse
import os
import numpy as np
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# 检查混合精度训练支持
try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    print("[WARNING] torch.cuda.amp 不可用，将禁用混合精度训练")
    AMP_AVAILABLE = False

from model import Model
import utils




# ========== set_random_seed：设置随机种子 ==========

def set_random_seed(seed):
    """
    设置所有随机种子以确保实验可重复性

    Args:
        seed: 随机种子值。如果为负数，则使用时间戳作为种子

    Returns:
        实际使用的种子值
    """
    import random
    import time
    
    # 如果传入负数，使用时间戳作为种子
    if seed < 0:
        actual_seed = int(time.time() * 1000) % (2**32)
        seed = actual_seed
    
    # 设置 Python random 模块的种子
    random.seed(seed)
    
    # 设置 NumPy 的种子
    np.random.seed(seed)
    
    # 设置 PyTorch 的种子
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 设置所有 GPU 的种子
    
    # 设置 cuDNN 的确定性模式（会降低性能但保证可重复性）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    return seed


# ========== test：完整测试函数 ==========

@torch.no_grad()
@torch.inference_mode()
def test(model, test_list, num_rels, num_nodes, use_cuda, all_ans_list, model_path, args, scheduler_info=None, global_start_idx=0):
    """
    完整的测试函数

    对测试数据集进行完整评测，计算 MRR 和 Hits@K 指标。
    支持全局过滤和时间在线过滤。

    Args:
        model: 训练好的模型
        test_list: 测试数据时间快照列表
        num_rels: 关系数量
        num_nodes: 节点数量
        use_cuda: 是否使用 CUDA
        all_ans_list: 过滤答案列表
        model_path: 模型文件路径
        args: 命令行参数
        scheduler_info: 调度器信息（可选）
        global_start_idx: 全局时间起始索引

    Returns:
        tuple: (mrr_filter, hit_values) 过滤后的 MRR 和 Hits@K 指标
    """
    # 初始化评测结果收集列表
    ranks_raw, ranks_filter = [], []           # 原始排名和过滤后排名（subject 预测）
    ranks_raw_inv, ranks_filter_inv = [], []   # 原始排名和过滤后排名（object 预测）

    # ========== 加载模型权重（如果指定了模型路径）==========
    if model_path is not None and os.path.exists(model_path):
        print(f"Loading model from: {model_path}")
        # 根据是否使用 CUDA 确定映射设备
        map_loc = torch.device(args.gpu) if use_cuda else torch.device('cpu')
        checkpoint = torch.load(model_path, map_location=map_loc)
        print(f"Model epoch in file: {checkpoint.get('epoch', -1)}")
        model.load_state_dict(checkpoint['state_dict'])

        # 提示用户当前使用的是最佳模型
        if '_best_hit1_' in model_path:
            print(f"[BEST] 正在使用最佳模型进行完整测试集评估 (所有时间片, 所有数据)")
            print(f"   注意: 完整评估结果可能与训练时的快速评估结果不同")

    # 设置模型为评测模式
    model.eval()

    # ========== 遍历所有测试时间快照 ==========
    for time_idx, test_snap in enumerate(tqdm(test_list, desc="Test Evaluation")):
        # 计算全局时间索引（测试集起始索引 + 局部索引）
        global_time_idx = global_start_idx + time_idx

        # 每 50 个时间片清理一次 GPU 缓存
        if time_idx % 50 == 0 and use_cuda:
            torch.cuda.empty_cache()

        # 每个测试时间片结束后清理 aggregator 缓存，防止状态过期
        if hasattr(model.shared_aggregator, 'clear_current_timestep_cache'):
            model.shared_aggregator.clear_current_timestep_cache()
        if hasattr(model.shared_aggregator_test, 'clear_current_timestep_cache'):
            model.shared_aggregator_test.clear_current_timestep_cache()

        # 清理 RGCN 裁剪子图缓存，防止内存溢出或状态冻结
        if hasattr(model.shared_rgcn, 'data_mgr') and hasattr(model.shared_rgcn.data_mgr, '_trimmed_cache'):
            model.shared_rgcn.data_mgr._trimmed_cache.clear()

        # 预计算当前时间片的 relation context（f_ave）
        test_triples_tensor = torch.as_tensor(test_snap[:, :3], dtype=torch.long, device=model.shared_ent_emb.device)
        if hasattr(model.shared_aggregator, 'preload_relation_context'):
            model.shared_aggregator.preload_relation_context(
                global_time_idx, test_triples_tensor, model.shared_rel_emb, split_name='test'
            )

        # 复制测试三元组数据
        test_triples = test_snap.copy()

        def run_dual_encoder_batches(triples_np, prediction_type):
            """
            双编码器批次评测函数

            将测试数据分批次进行评测，支持 subject 和 object 预测。

            Args:
                triples_np: 测试三元组数据 [N, 3]
                prediction_type: 预测类型 ('subject' 或 'object')

            Returns:
                tuple: (avg_loss, mrr_filter, mrr_raw, ranks_raw, ranks_filter)
            """
            # 将数据移至模型设备
            dev = model.shared_ent_emb.device
            triples = torch.as_tensor(triples_np, dtype=torch.long, device=dev)

            # 处理空数据情况
            if triples.numel() == 0:
                return (0.0, 0.0, 0.0, [], [])

            # 计算评测批次大小
            bz = min(args.eval_bz, triples.size(0))
            outs = []  # 存储各批次的输出结果

            # 分批次进行评测
            for s in range(0, triples.size(0), bz):
                b = triples[s:s+bz]  # 当前小批次

                # 使用全局时间索引进行评测
                agg_time_idx = global_time_idx
                rgcn_time_idx = global_time_idx
                out = model(
                    b, all_ans_list, agg_time_idx, rgcn_time_idx, "Test",
                    prediction_type=prediction_type, current_time_triples=triples, split_name='test'
                )
                outs.append(out)

            # 计算平均指标
            loss_avg = sum([o[0] for o in outs]) / len(outs)  # 平均损失
            mrr_f = sum([o[1] for o in outs]) / len(outs)     # 过滤 MRR
            mrr = sum([o[2] for o in outs]) / len(outs)       # 原始 MRR

            # 收集所有排名数据
            r_all, rf_all = [], []
            for o in outs:
                r_all.extend(o[3])   # 原始排名
                rf_all.extend(o[4])  # 过滤后排名

            return (loss_avg, mrr_f, mrr, r_all, rf_all)

        # 分别进行 subject 预测和 object 预测的评测
        f_res = run_dual_encoder_batches(test_triples, 'subject')  # subject 预测结果
        i_res = run_dual_encoder_batches(test_triples, 'object')   # object 预测结果

        # 收集排名数据用于最终统计
        ranks_raw.append(f_res[3])           # subject 预测原始排名
        ranks_filter.append(f_res[4])        # subject 预测过滤后排名
        ranks_raw_inv.append(i_res[3])       # object 预测原始排名
        ranks_filter_inv.append(i_res[4])    # object 预测过滤后排名

    # ========== 计算最终评测指标 ==========
    # subject 预测的过滤指标
    mrr_filter, hit_filter = utils.stat_ranks(ranks_filter, "filter")
    # object 预测的过滤指标
    mrr_filter_inv, hit_filter_inv = utils.stat_ranks(ranks_filter_inv, "filter_inv")

    # 计算双向预测的平均指标
    all_mrr_filter = (mrr_filter + mrr_filter_inv) / 2  # 平均过滤 MRR
    all_hit_filter = [(hit_filter[i] + hit_filter_inv[i]) / 2 for i in range(len(hit_filter))]  # 平均 Hits@K

    # ========== 保存结果到 CSV ==========
    import csv as _csv, time, shutil

    # 创建结果目录
    os.makedirs('./result', exist_ok=True)
    filename = './result/' + args.dataset + ".csv"

    # 定义 CSV 文件的字段名
    fieldnames = [
        # 实验基本信息
        'dataset', 'datetime', 'seed', 'lr', 'batch_size', 'n_epochs', 'n_head',
        # 模型架构参数
        'embd_dim','hidden_dim','n_layers','rgcn_layers','rgcn_max_events_per_query','topk_history','dropout','grad_norm','weight_decay','d_k','d_v','d_inner',
        # 训练策略参数
        'use_lr_scheduler', 'use_amp', 'best_epoch', 'final_lr',
        # 评测指标
        'filter_MRR', 'filter_H@1', 'filter_H@3', 'filter_H@10',
        'filter_inv_MRR', 'filter_inv_H@1', 'filter_inv_H@3', 'filter_inv_H@10',
    ]

    def _ensure_csv_with_header(path, header):
        """
        确保 CSV 文件存在且表头正确

        如果文件不存在，创建新文件。
        如果表头不匹配，备份旧文件并创建新文件。
        """
        if not os.path.isfile(path):
            # 文件不存在，创建新文件
            with open(path, 'w', newline='') as f:
                _csv.DictWriter(f, fieldnames=header).writeheader()
            return

        # 检查现有文件的表头
        try:
            with open(path, 'r', newline='') as f:
                reader = _csv.reader(f)
                first = next(reader, None)
        except Exception:
            first = None

        # 如果表头不匹配，备份并重建
        if first is None or list(first) != header:
            bak = path + f".bak-{time.strftime('%Y%m%d-%H%M%S')}"
            shutil.move(path, bak)
            with open(path, 'w', newline='') as f:
                _csv.DictWriter(f, fieldnames=header).writeheader()
            print(f"[CSV] 发现旧表头，已备份为: {bak}，并用新表头重建 {path}")

    _ensure_csv_with_header(filename, fieldnames)

    # 写入结果行
    with open(filename, 'a', newline='') as f:
        writer = _csv.DictWriter(f, fieldnames=fieldnames)
        
        use_scheduler = scheduler_info is not None and scheduler_info.get('used', False)
        best_epoch = scheduler_info.get('best_epoch', args.n_epochs) if scheduler_info else args.n_epochs
        final_lr = scheduler_info.get('final_lr', args.lr) if scheduler_info else args.lr
        
        row = {
            # 实验基本信息
            'dataset': args.dataset,
            'datetime': datetime.datetime.now(),
            'seed': args.seed,
            'lr': args.lr,
            'batch_size': args.batch_size,
            'n_epochs': args.n_epochs,
            'n_head': args.n_head,
            # 模型架构参数
            'embd_dim': args.embd_dim,
            'hidden_dim': args.hidden_dim,
            'n_layers': args.n_layers,
            'rgcn_layers': args.rgcn_layers,
            'rgcn_max_events_per_query': args.rgcn_max_events_per_query,
            'topk_history': args.topk_history,
            'dropout': args.dropout,
            'grad_norm': args.grad_norm,
            'weight_decay': args.weight_decay,
            'd_k': args.d_k,
            'd_v': args.d_v,
            'd_inner': args.d_inner,
            # 训练策略参数
            'use_lr_scheduler': use_scheduler,
            'use_amp': args.use_amp,
            'best_epoch': best_epoch,
            'final_lr': round(final_lr, 6),
            # 评测指标
            'filter_MRR': round(float(mrr_filter), 4),
            'filter_H@1': round(hit_filter[0], 4),
            'filter_H@3': round(hit_filter[1], 4),
            'filter_H@10': round(hit_filter[2], 4),
            'filter_inv_MRR': round(float(mrr_filter_inv), 4),
            'filter_inv_H@1': round(hit_filter_inv[0], 4),
            'filter_inv_H@3': round(hit_filter_inv[1], 4),
            'filter_inv_H@10': round(hit_filter_inv[2], 4),
        }
        writer.writerow(row)

    return all_mrr_filter, all_hit_filter, mrr_filter, hit_filter, mrr_filter_inv, hit_filter_inv


# ========== quick_eval_for_scheduler：快速评估函数 ==========

@torch.no_grad()
def quick_eval_for_scheduler(model, test_list_subset, num_rels, num_nodes, use_cuda, all_ans_list, args, global_start_idx=0):
    """
    快速评估函数，用于学习率调度器

    在训练过程中快速评估少量测试数据，用于学习率调度器的决策。
    只评估前几个时间快照的一部分数据，以节省时间。

    Args:
        model: 要评估的模型
        test_list_subset: 测试数据子集
        num_rels: 关系数量
        num_nodes: 节点数量
        use_cuda: 是否使用 CUDA
        all_ans_list: 过滤答案列表
        args: 命令行参数
        global_start_idx: 全局时间起始索引

    Returns:
        float: Hits@1 指标，用于学习率调度
    """
    # 设置模型为评测模式
    model.eval()
    ranks_filter = []  # 收集过滤后的排名

    # 只评估前 5 个时间快照以节省时间
    eval_subset = test_list_subset[:min(5, len(test_list_subset))]

    # 遍历评估子集
    for time_idx, test_snap in enumerate(eval_subset):
        if test_snap.shape[0] == 0:
            continue  # 跳过空的时间快照

        # 计算全局时间索引
        global_time_idx = time_idx + global_start_idx

        # 清理 aggregator 缓存
        if hasattr(model.shared_aggregator, 'clear_current_timestep_cache'):
            model.shared_aggregator.clear_current_timestep_cache()
        if hasattr(model.shared_aggregator_test, 'clear_current_timestep_cache'):
            model.shared_aggregator_test.clear_current_timestep_cache()

        # 清理 RGCN 缓存
        if hasattr(model.shared_rgcn, 'data_mgr') and hasattr(model.shared_rgcn.data_mgr, '_trimmed_cache'):
            model.shared_rgcn.data_mgr._trimmed_cache.clear()

        # 准备测试数据
        test_triples = test_snap.copy()
        dev = model.shared_ent_emb.device
        triples = torch.as_tensor(test_triples, dtype=torch.long, device=dev)

        if triples.numel() == 0:
            continue

        # 使用更小的批次大小进行快速评估
        bz = min(args.eval_bz // 4, triples.size(0))
        # 只评估前 3 个批次以进一步节省时间
        for s in range(0, min(triples.size(0), bz * 3), bz):
            b = triples[s:s+bz]
            try:
                # 只进行 subject 预测的快速评估
                out = model(
                    b, all_ans_list, global_time_idx, global_time_idx, "Test",
                    prediction_type='subject', current_time_triples=triples, split_name='valid'
                )
                if len(out) >= 5:
                    ranks_filter.extend(out[4])  # 收集过滤后的排名
            except Exception:
                continue  # 跳过异常情况

    # 计算最终的 Hits@1 指标用于学习率调度
    if ranks_filter:
        mrr_filter, hit_filter = utils.stat_ranks([ranks_filter], "filter")
        return hit_filter[0]  # 返回 Hits@1 作为调度依据
    else:
        return 0.0  # 无有效结果时返回 0


# ========== run_experiment：运行完整实验 ==========

def run_experiment(args):
    """
    运行完整的时序知识图谱实验

    包括数据加载、模型初始化、训练、验证和测试的完整流程。

    Args:
        args: 命令行参数命名空间，包含所有实验配置
    """
    # ========== 设置随机种子 ==========
    actual_seed = set_random_seed(args.seed)
    args.seed = actual_seed

    # ========== 创建实验目录 ==========
    now = datetime.datetime.now()
    dt_string = now.strftime("%d-%m-%Y-%H-%M-%S") + "-simple-fusion-" + args.dataset
    save_dir = getattr(args, 'save_dir', './saved_models')
    main_dirName = os.path.join(save_dir, dt_string)
    os.makedirs(main_dirName, exist_ok=True)
    model_path = os.path.join(main_dirName, 'models')
    os.makedirs(model_path, exist_ok=True)

    # ========== 检查 CUDA 可用性 ==========
    use_cuda = (args.gpu >= 0 and torch.cuda.is_available())

    # ========== 构建数据集路径 ==========
    dataset_path = f'./data/{args.dataset}'
    train_file = f'{dataset_path}/train.txt'
    test_file = f'{dataset_path}/test.txt'
    stat_file = f'{dataset_path}/stat.txt'

    # 加载时序数据集（包含时间戳）
    data = utils.load_data(args.dataset, load_time=True)

    # ========== 检查数据预处理是否完整 ==========
    train_graph_dir = f'./data/{args.dataset}/graph_snapshots_train'
    test_graph_dir = f'./data/{args.dataset}/graph_snapshots_test'
    train_agg_dir = f'./data/{args.dataset}/his_dict_snap_train'
    test_agg_dir = f'./data/{args.dataset}/his_dict_snap_test'

    if not os.path.exists(train_graph_dir) or not os.path.exists(test_graph_dir) or \
       not os.path.exists(train_agg_dir) or not os.path.exists(test_agg_dir):
        print("数据预处理不完整！请按顺序运行：")
        print(f"1. python rgcn_get_history.py --dataset {args.dataset}")
        print(f"2. python agg_get_history.py --datasets {args.dataset}")
        exit(1)

    # ========== 按时间分割数据 ==========
    train_list = utils.split_by_time(data.train)
    # 加载验证集
    valid_list = utils.split_by_time(data.valid) if hasattr(data, 'valid') and data.valid else []
    test_list = utils.split_by_time(data.test)
    num_nodes, num_rels = data.num_nodes, data.num_rels

    # 计算全局索引
    valid_start_idx = len(train_list)
    test_start_idx = valid_start_idx + len(valid_list)
    print(f"Global Index: Train [0~{valid_start_idx-1}], Valid [{valid_start_idx}~{test_start_idx-1}], Test [{test_start_idx}~...]")

    # ========== 构建全局过滤字典 ==========
    # 用于测试时的全局过滤
    all_data_triples = []
    if data.train is not None:
        all_data_triples.extend(data.train)
    if hasattr(data, 'valid') and data.valid is not None:
        all_data_triples.extend(data.valid)
    if data.test is not None:
        all_data_triples.extend(data.test)

    # 构建字典：{head: {rel: set(tail)}}
    global_all_ans = utils.load_all_answers_for_filter(all_data_triples, data.num_rels, rel_p=False)

    # 计算测试集起始全局索引
    test_start_idx = len(train_list)
    print(f"Global Time Index Alignment: Train ends at {test_start_idx-1}, Test starts at {test_start_idx}")

    # 计算训练数据的最后一个时间索引
    train_last_time_idx = max(1, len(train_list) - 1)

    # ========== 生成模型文件名 ==========
    model_name = now.strftime("%d-%m-%Y-%H-%M-%S") + "-" + args.dataset
    model_state_file = os.path.join(main_dirName, 'models', model_name + ".pt")

    # ========== 初始化模型 ==========
    model = Model(
        dataset_name=args.dataset, 
        num_nodes=num_nodes, 
        num_rels=num_rels,
        embd_dim=args.embd_dim, 
        hidden_dim=args.hidden_dim,
        n_head=args.n_head, 
        num_hidden_layers=args.n_layers,
        d_k=args.d_k, 
        d_v=args.d_v, 
        d_inner=args.d_inner,
        dropout=args.dropout, 
        self_loop=args.self_loop, 
        skip_connect=args.skip_connect,
        entity_prediction=args.entity_prediction, 
        relation_prediction=args.relation_prediction,
        use_cuda=use_cuda, 
        gpu=args.gpu, 
        dataset_path=f'./data/{args.dataset}',
        eval_bz=args.eval_bz,
        enable_cache=args.enable_cache, 
        cache_size=args.cache_size, 
        num_workers=args.num_workers,
        train_last_time_idx=train_last_time_idx,
        topk_history=args.topk_history,
        time_decay_lambda=args.time_decay_lambda,
        rgcn_layers=args.rgcn_layers,
        rgcn_max_events_per_query=args.rgcn_max_events_per_query,
    )

    # 将模型移至 GPU
    if use_cuda:
        torch.cuda.set_device(args.gpu)
        model.cuda()

    # ========== 初始化优化器 ==========
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,                  # 学习率
        weight_decay=args.weight_decay,  # L2 正则化
        eps=1e-8,                    # 数值稳定性参数
        betas=(0.9, 0.999)          # Adam 的 beta 参数
    )

    # ========== 初始化混合精度训练的梯度缩放器 ==========
    scaler = None
    use_amp = args.use_amp and AMP_AVAILABLE and use_cuda
    if use_amp:
        scaler = GradScaler()

    # ========== 初始化学习率调度器 ==========
    scheduler = None
    if args.use_lr_scheduler:
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='max',                            # 监控指标越大越好
            factor=args.lr_scheduler_factor,       # 学习率衰减因子
            patience=args.lr_scheduler_patience,   # 耐心值
            verbose=True,                           # 启用详细输出
            min_lr=args.lr_scheduler_min_lr        # 最小学习率
        )

    # ========== 测试模式 ==========
    if args.test and os.path.exists(model_state_file):
        return test(model, test_list, num_rels, num_nodes, use_cuda, global_all_ans, model_state_file, args, global_start_idx=test_start_idx)
    elif args.test and not os.path.exists(model_state_file):
        print(f"Model file {model_state_file} not found, switching to training...")

    # ========== 训练循环 ==========
    best_hit1 = 0.0       # 最佳 Hits@1
    best_epoch = 0        # 最佳 epoch
    best_results = None    # 最佳结果

    for epoch in range(args.n_epochs):
        model.train()  # 设置为训练模式
        losses = []    # 存储每个时间步的损失
        current_lr = optimizer.param_groups[0]['lr']  # 当前学习率

        # ========== 遍历所有训练时间步 ==========
        for t_idx in tqdm(range(len(train_list)), desc=f"Epoch {epoch+1}"):
            if t_idx == 0:
                continue  # 跳过时间索引 0（通常没有历史信息）

            # 每 50 个时间步清理缓存
            if t_idx % 50 == 0:
                if use_cuda:
                    torch.cuda.empty_cache()
                if hasattr(model.shared_aggregator, 'clear_cache'):
                    model.shared_aggregator.clear_cache()
                if hasattr(model.shared_aggregator_test, 'clear_cache'):
                    model.shared_aggregator_test.clear_cache()

            # 预计算当前时间片的 relation context
            snap_for_preload = train_list[t_idx]
            if snap_for_preload.shape[1] > 3:
                snap_for_preload = snap_for_preload[:, :3]
            snap_tensor = torch.as_tensor(snap_for_preload, dtype=torch.long, device=model.shared_ent_emb.device)

            if hasattr(model.shared_aggregator, 'preload_relation_context'):
                model.shared_aggregator.preload_relation_context(
                    t_idx, snap_tensor, model.shared_rel_emb, split_name='train'
                )

            # 获取当前时间步的三元组数据
            snap = train_list[t_idx]
            if snap.shape[1] > 3:
                snap = snap[:, :3]  # 只保留三元组

            triples_np = snap

            def train_dual_encoder(triples_np, prediction_type):
                """
                双编码器训练函数 - 支持混合精度训练

                Args:
                    triples_np: 时间快照的三元组数据
                    prediction_type: 预测类型，'subject' 或 'object'
                """
                # 将数据移至模型设备
                dev = model.shared_ent_emb.device
                triples = torch.as_tensor(triples_np, dtype=torch.long, device=dev)
                if triples.numel() == 0:
                    return

                bz = min(args.batch_size, triples.size(0))
                step_losses = []  # 存储每个小批次的损失

                # 分批次处理数据
                for s in range(0, triples.size(0), bz):
                    b = triples[s:s+bz]
                    optimizer.zero_grad(set_to_none=True)  # 高效的梯度清零

                    # ========== 混合精度训练分支 ==========
                    if use_amp:
                        with autocast():
                            loss = model(
                                b, None, t_idx, t_idx, 'Training',
                                prediction_type=prediction_type, current_time_triples=triples, split_name='train'
                            )

                        # 缩放损失并反向传播
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        # 标准精度训练
                        loss = model(
                            b, None, t_idx, t_idx, 'Training',
                            prediction_type=prediction_type, current_time_triples=triples, split_name='train'
                        )

                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
                        optimizer.step()
                    
                    step_losses.append(loss.item())

                # 计算当前时间步的平均损失
                if step_losses:
                    losses.append(sum(step_losses) / len(step_losses))

            # 训练 subject 预测：(s,r) -> o
            train_dual_encoder(triples_np, 'subject')
            # 训练 object 预测：(o,r) -> s
            train_dual_encoder(triples_np, 'object')

            # 清理当前时间步的缓存
            if hasattr(model.shared_aggregator, 'clear_current_timestep_cache'):
                model.shared_aggregator.clear_current_timestep_cache()
            if hasattr(model.shared_aggregator_test, 'clear_current_timestep_cache'):
                model.shared_aggregator_test.clear_current_timestep_cache()

            # 清理 RGCN 缓存
            if hasattr(model.shared_rgcn, 'data_mgr') and hasattr(model.shared_rgcn.data_mgr, '_trimmed_cache'):
                model.shared_rgcn.data_mgr._trimmed_cache.clear()

        # 计算本轮的平均损失
        avg_loss = (np.mean(losses) if losses else 0.0)

        # 检测异常 loss 分布
        if losses:
            max_loss = np.max(losses)
            min_loss = np.min(losses)
            std_loss = np.std(losses)

            if avg_loss > 100 or std_loss > 50:
                print(f"[WARNING] 检测到异常 loss 分布，可能即将出现 NaN")
        
        # ========== 学习率调度 ==========
        if scheduler is not None and (epoch + 1) % args.lr_scheduler_eval_freq == 0:
            # 优先使用验证集做调度评估
            if len(valid_list) > 0:
                hit1 = quick_eval_for_scheduler(model, valid_list, num_rels, num_nodes, use_cuda, global_all_ans, args, global_start_idx=valid_start_idx)
            else:
                hit1 = quick_eval_for_scheduler(model, test_list, num_rels, num_nodes, use_cuda, global_all_ans, args, global_start_idx=test_start_idx)
            
            print(f"Epoch {epoch+1:04d} | Loss: {avg_loss:.4f} | Hit@1: {hit1:.4f} | LR: {current_lr:.6f}")

            # 根据评估结果调整学习率
            scheduler.step(hit1)
            new_lr = optimizer.param_groups[0]['lr']
            if new_lr != current_lr:
                print(f"Learning rate adjusted: {current_lr:.6f} -> {new_lr:.6f}")

            # 保存最佳模型
            if hit1 > best_hit1:
                best_hit1 = hit1
                best_epoch = epoch + 1
                best_model_path = model_state_file.replace('.pt', f'_best_hit1_{hit1:.4f}.pt')
                torch.save({
                    'state_dict': model.state_dict(),
                    'epoch': epoch + 1,
                    'best_hit1': hit1,
                    'args': args
                }, best_model_path)

                best_results = {
                    'epoch': epoch + 1,
                    'hit1': hit1,
                    'loss': avg_loss,
                    'lr': current_lr
                }
        else:
            print(f"Epoch {epoch:04d} | Loss: {avg_loss:.4f} | LR: {current_lr:.6f}")

        # 清理 GPU 缓存
        if use_cuda:
            torch.cuda.empty_cache()

    # ========== 保存最终训练模型 ==========
    torch.save({
        'state_dict': model.state_dict(),
        'epoch': args.n_epochs - 1,
        'best_mrr': None,
        'args': args
    }, model_state_file)

    # 准备调度器信息
    scheduler_info = None
    if scheduler is not None:
        scheduler_info = {
            'used': True,
            'best_epoch': best_epoch,
            'final_lr': optimizer.param_groups[0]['lr']
        }

    # 确定最终测试使用的模型路径
    final_model_path = model_state_file
    if scheduler is not None and best_results is not None:
        best_model_path = model_state_file.replace('.pt', f'_best_hit1_{best_hit1:.4f}.pt')
        if os.path.exists(best_model_path):
            final_model_path = best_model_path

    # 进行最终的完整测试集评估
    final = test(model, test_list, num_rels, num_nodes, use_cuda, global_all_ans, final_model_path, args, scheduler_info, global_start_idx=test_start_idx)

    # 打印最终结果
    mrr, hits, mrr_f, hit_f, mrr_f_inv, hit_f_inv = final
    print("\n" + "="*60)
    print("训练完成！最终测试结果：")
    print("="*60)
    print(f"  [正向预测] MRR: {mrr_f:.4f}, Hit@1: {hit_f[0]:.4f}, Hit@3: {hit_f[1]:.4f}, Hit@10: {hit_f[2]:.4f}")
    print(f"  [逆向预测] MRR: {mrr_f_inv:.4f}, Hit@1: {hit_f_inv[0]:.4f}, Hit@3: {hit_f_inv[1]:.4f}, Hit@10: {hit_f_inv[2]:.4f}")
    print("="*60 + "\n")

    return final


# ========== 主程序入口 ==========

if __name__ == '__main__':
    # ========== 命令行参数定义 ==========
    parser = argparse.ArgumentParser(description='Unified Temporal KG Reasoning ')

    # 基础实验参数
    parser.add_argument("--gpu", type=int, default=0, help='GPU 设备 ID')
    parser.add_argument("-d", "--dataset", type=str, default="ICEWS14", help='数据集名称')
    parser.add_argument("--test", action='store_true', default=False, help='仅运行测试模式')
    parser.add_argument("--save-dir", type=str, default="./saved_models", help='模型保存目录')

    # 随机种子参数
    parser.add_argument("--seed", type=int, default=42,
                       help='随机种子，默认 42 确保可重复性。如需随机初始化，使用 --seed -1')

    # 评测参数
    parser.add_argument("--eval-bz", type=int, default=2000, help='评测批次大小')

    # ========== 模型架构参数 ==========
    parser.add_argument("--embd-dim", type=int, default=280, help='嵌入维度')
    parser.add_argument("--dropout", type=float, default=0.2, help='Dropout 概率')
    parser.add_argument("--skip-connect", action='store_true', default=False, help='是否使用跳跃连接')
    parser.add_argument("--hidden-dim", type=int, default=280, help='隐藏层维度')
    parser.add_argument("--n-head", type=int, default=5, help='注意力头数量')
    parser.add_argument("--n-layers", type=int, default=3, help='Transformer 层数')
    parser.add_argument("--rgcn-layers", type=int, default=2, help='RGCN 图卷积层数')
    parser.add_argument("--rgcn-max-events-per-query", type=int, default=40,
                       help='RGCN 运行时每个查询实体最多保留的历史事件数')
    parser.add_argument("--d-k", type=int, default=56, help='注意力 Key 维度')
    parser.add_argument("--d-v", type=int, default=56, help='注意力 Value 维度')
    parser.add_argument("--d-inner", type=int, default=1024, help='前馈网络内部维度')
    parser.add_argument("--no-self-loop", action='store_false', dest='self_loop', default=True,
                       help='禁用自环（默认启用自环）')
    parser.add_argument("--relation-prediction", action='store_true', default=False, help='是否进行关系预测')
    parser.add_argument("--entity-prediction", action='store_true', default=True, help='是否进行实体预测')

    # ========== 训练优化参数 ==========
    parser.add_argument("--n-epochs", type=int, default=500, help='训练轮数')
    parser.add_argument("--lr", type=float, default=0.001, help='学习率')
    parser.add_argument("--grad-norm", type=float, default=0.6, help='梯度裁剪阈值')
    parser.add_argument("--weight-decay", type=float, default=1e-4,
                       help='Adam 优化器的 weight decay (L2 正则化强度)')
    parser.add_argument("--batch-size", type=int, default=1024, help='训练批次大小')
    parser.add_argument("--enable-cache", action='store_true', default=True, help='是否启用缓存')
    parser.add_argument("--cache-size", type=int, default=18000, help='缓存大小')
    parser.add_argument("--num-workers", type=int, default=4, help='数据加载工作线程数')

    # ========== 历史聚合和时间衰减参数 ==========
    parser.add_argument("--topk-history", type=int, default=32,
                       help='动态打分后保留的 TopK 关键历史事件数量')
    parser.add_argument("--time-decay-lambda", type=float, default=0.005,
                       help='时间衰减参数 lambda')

    # ========== 学习率调度器参数 ==========
    parser.add_argument("--use-lr-scheduler", action='store_true', default=False,
                       help='是否启用学习率调度器 (ReduceLROnPlateau)')
    parser.add_argument("--lr-scheduler-factor", type=float, default=0.5,
                       help='学习率衰减因子')
    parser.add_argument("--lr-scheduler-patience", type=int, default=3,
                       help='学习率调度器耐心值')
    parser.add_argument("--lr-scheduler-min-lr", type=float, default=1e-6,
                       help='学习率调度器最小学习率')
    parser.add_argument("--lr-scheduler-eval-freq", type=int, default=5,
                       help='学习率调度器评估频率')

    # ========== 混合精度训练参数 ==========
    parser.add_argument("--use-amp", action='store_true', default=False,
                       help='是否启用自动混合精度训练 (AMP)')

    # ========== 解析参数并运行实验 ==========
    args = parser.parse_args()

    print(f"Dataset: {args.dataset}, Seed: {args.seed}")
    final_result = run_experiment(args)

    # 打印最终结果
    if final_result is not None:
        mrr, hits, mrr_f, hit_f, mrr_f_inv, hit_f_inv = final_result
        print("\n" + "="*60)
        print("最终测试结果：")
        print("="*60)
        print(f"  [正向预测] MRR: {mrr_f:.4f}, Hit@1: {hit_f[0]:.4f}, Hit@3: {hit_f[1]:.4f}, Hit@10: {hit_f[2]:.4f}")
        print(f"  [逆向预测] MRR: {mrr_f_inv:.4f}, Hit@1: {hit_f_inv[0]:.4f}, Hit@3: {hit_f_inv[1]:.4f}, Hit@10: {hit_f_inv[2]:.4f}")
        print("="*60 + "\n")
