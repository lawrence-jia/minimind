# =====================================================================================
# MiniMind 有监督微调 (SFT, Supervised Fine-Tuning) 主脚本
# =====================================================================================
# 【核心目的】
#   在预训练权重的基础上继续训练，让模型:
#     1) 学会对话格式 (user / assistant / system / tool)
#     2) 学会指令跟随，能对提问做出稳定回答
#     3) 继续吸收领域知识 (SFT 数据量足够大时相当于 mid-training)
#     4) 内建 Tool Calling / <think> 思考能力 (已并入主线 SFT 数据)
#
# 【损失函数】
#   仍是交叉熵损失，但相比 Pretrain 多了一层 loss mask:
#     - user / system / tool 部分 → mask 掉，不计算梯度
#     - assistant 部分            → 参与 loss
#   这样才能让模型只学 "怎么回答"，而不是学 "怎么提问"。
#   (mask 的实现在 dataset/lm_dataset.py 的 SFTDataset 中，把非 assistant token 的 label 设为 -100)
#
# 【与 Pretrain 的关键差异】
#   1) 数据集: SFTDataset (对话数据) 替代 PretrainDataset (纯文本)
#   2) from_weight='pretrain' → 基于预训练权重继续训练 (而不是从随机初始化)
#   3) 学习率更小 (1e-5 vs 5e-4)：保护预训练知识、只做微调而非大改
#   4) 梯度累积步数=1 (Pretrain 是 8)：SFT 数据更精细，无需大 batch
#   5) max_seq_len=768 (Pretrain 是 340)：对话数据通常更长
#
# 【运行方式】
#   单卡:  python train_full_sft.py
#   多卡:  torchrun --nproc_per_node 4 train_full_sft.py
#   续训:  python train_full_sft.py --from_resume 1
#
# 【产出】
#   out/full_sft_768.pth  (768 = hidden_size)
#   checkpoints/full_sft_768_resume.pth (含 optimizer 等，用于续训)
# =====================================================================================

import os
import sys

# 让脚本可以以项目根为基准做绝对导入 (from model.xxx / from dataset.xxx)
__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import time
import warnings
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_minimind import MiniMindConfig
from dataset.lm_dataset import SFTDataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler

warnings.filterwarnings('ignore')


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    """
    单个 epoch 的 SFT 训练循环。逻辑与 train_pretrain.py 中的 train_epoch 完全一致，
    差异全部下沉到 dataset 层 (SFTDataset 会自动构造 loss mask)。

    每一步 (step) 的完整流程:
        1) 前向 + 计算 loss (labels 中 user/system 部分为 -100 → CE 自动忽略)
        2) 反向 (scaler.scale + backward, 兼容 fp16/bf16)
        3) 每 accumulation_steps 步做一次 optimizer.step
        4) 定期打印日志 + 上报 wandb
        5) 定期保存 checkpoint (仅主进程)
    """
    start_time = time.time()
    last_step = start_step
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        # ---- 数据搬到 GPU ----
        # labels 中的 -100 位置会被 F.cross_entropy 自动忽略，
        # 这就是 SFT 只对 assistant 部分计算 loss 的核心机制
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        last_step = step

        # ---- 余弦退火动态调整学习率 ----
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # ---- 前向 + loss (autocast 自动混合精度) ----
        with autocast_ctx:
            res = model(input_ids, labels=labels)
            # res.loss     : 主 CE 损失 (仅在 assistant token 上计算)
            # res.aux_loss : MoE 路由负载均衡损失 (非 MoE 时为 0)
            loss = res.loss + res.aux_loss
            loss = loss / args.accumulation_steps  # 梯度累积: 缩放 loss

        # ---- 反向 (fp16 场景 scaler 自动放大 loss 防下溢) ----
        scaler.scale(loss).backward()

        # ---- 累积够步数才 optimizer.step ----
        if step % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        # ---- 打印日志 ----
        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps  # 还原真实 loss
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})

        # ---- 保存 checkpoint (仅主进程) ----
        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            # (1) 干净权重 (仅 state_dict，供 init_model 直接加载)
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)  # 剥离 torch.compile 包装
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            # (2) 完整续训检查点 (含 optimizer 等; 注意此处未传 scaler)
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, 
                         epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints', scaler=scaler)
            model.train()
            del state_dict

        del input_ids, labels, res, loss

    # ---- 处理最后一批不足 accumulation_steps 的残余梯度 ----
    if last_step > start_step and last_step % args.accumulation_steps != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)


if __name__ == "__main__":
    # =====================================================================
    # 命令行参数解析 (与 train_pretrain.py 相似，注意默认值差异)
    # =====================================================================
    parser = argparse.ArgumentParser(description="MiniMind Full SFT")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='full_sft', type=str, help="保存权重的前缀名 (full_sft 表示全参微调)")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size (SFT 比 Pretrain 小)")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="初始学习率 (SFT 用 1e-5，保护预训练知识)")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=8, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数 (SFT 数据精细，无需累积)")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=1000, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度 (需与 pretrain 保持一致)")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=768, type=int, help="最大截断长度 (对话数据比纯文本长)")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument("--data_path", type=str, default="../dataset/sft_t2t_mini.jsonl", help="SFT 训练数据 (对话 jsonl)")
    parser.add_argument('--from_weight', default='pretrain', type=str, help="基于哪个权重训练 (默认基于 pretrain 权重继续训练)")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Full-SFT", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    # init_distributed_mode: 若走 torchrun 启动则建立 NCCL 通信，否则 no-op
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. 配置目录、模型参数、检查ckp ==========
    # MiniMindConfig 是 transformers 风格的模型配置对象
    # 若 from_resume=1，尝试读回上次的续训检查点 (可能为 None)
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None
    
    # ========== 3. 设置混合精度 ==========
    # bfloat16: 数值范围与 fp32 一致，精度略低，无需 GradScaler
    # float16 : 需要 GradScaler 防止梯度下溢
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. 配置 wandb / swanlab ==========
    # 只在主进程创建 wandb run；续训时通过 wandb_id 接回同一条曲线
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"MiniMind-Full-SFT-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. 定义模型、数据、优化器 ==========
    # 【与 Pretrain 的关键差异】
    # - init_model(..., from_weight='pretrain')  → 加载 out/pretrain_768.pth 作为起点
    # - SFTDataset 替代 PretrainDataset          → 内部会构造 loss mask (只在 assistant 上算 loss)
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    # ========== 6. 从 checkpoint 恢复训练状态 ==========
    # 恢复顺序: 模型权重 -> 优化器状态 -> AMP scaler -> 已训 epoch/step 数
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
    
    # ========== 7. 编译加速 & DDP 包装 ==========
    # torch.compile: PyTorch 2.0+ 的图编译优化，能显著加速
    # DDP: 多卡之间自动 all-reduce 同步梯度
    if args.use_compile == 1:
        model = torch.compile(model)
        Logger('torch.compile enabled')
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # ========== 8. 开始训练循环 ==========
    # 每个 epoch 用不同随机种子 shuffle 数据
    # 若 start_step > 0 是续训，SkipBatchSampler 会跳过已训过的 batch
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)
    
    # ========== 9. 清理分布式进程 ==========
    # barrier 保证所有 rank 同步; destroy_process_group 释放 NCCL 资源
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()