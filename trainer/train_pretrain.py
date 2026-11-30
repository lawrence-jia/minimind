# =====================================================================================
# MiniMind 预训练 (Pretrain) 主脚本
# =====================================================================================
# 【核心目的】
#   从随机初始化开始训练一个 causal LM，让模型学会 "词语接龙" 能力：
#     给定 x_1..x_t，预测 x_{t+1}。
#   本质上就是让模型阅读海量文本，把语言规律 / 世界知识内化到参数里。
#
# 【损失函数】
#   标准交叉熵损失 (Cross-Entropy)，对每个位置的 next-token 预测求平均：
#       L = -(1/T) * sum_t  log p(x_{t+1} | x_1..x_t)
#   若开启 MoE，还会加上路由的负载均衡辅助损失 aux_loss。
#
# 【与 SFT 的区别】
#   - Pretrain : 数据为纯文本，所有 token 都参与 loss。
#   - SFT      : 数据为对话，只有 assistant 部分的 token 参与 loss (user/system 被 mask)。
#
# 【工程关键点】
#   1. 混合精度 (bfloat16/float16)   -> 显存减半、速度翻倍
#   2. 梯度累积 (accumulation_steps) -> 变相扩大 batch size
#   3. 梯度裁剪 (grad_clip)          -> 稳定训练、防梯度爆炸
#   4. 余弦退火学习率 (get_lr)       -> 前期大 lr 探索、后期小 lr 精修
#   5. DDP 分布式训练 (torchrun)
#   6. 断点续训 (from_resume=1)      -> 支持跨卡数恢复、wandb 曲线接续
#   7. torch.compile 加速 (可选)
#
# 【运行方式】
#   单卡:  python train_pretrain.py
#   多卡:  torchrun --nproc_per_node 4 train_pretrain.py
#   续训:  python train_pretrain.py --from_resume 1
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
from dataset.lm_dataset import PretrainDataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler

warnings.filterwarnings('ignore')


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    """
    单个 epoch 的训练循环。

    每一步 (step) 的完整流程：
        1) 前向 + 计算 loss (含 MoE 的 aux_loss)
        2) 反向传播 (scaler.scale -> backward，兼容 fp16/bf16)
        3) 每 accumulation_steps 步做一次 optimizer.step，之间只累积梯度
        4) 定期打印日志 + 上报 wandb
        5) 定期保存 checkpoint (仅主进程执行)

    参数:
        epoch:      当前 epoch 编号 (0-based)
        loader:     DataLoader
        iters:      本 epoch 的总 step 数 (用于余弦退火 lr 调度)
        start_step: 断点续训时的起始 step
        wandb:      swanlab / wandb 的 run 对象
    """
    start_time = time.time()
    last_step = start_step
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        # ---- 数据搬到 GPU ----
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        last_step = step

        # ---- 余弦退火动态调整学习率 (跨 epoch 的全局 step 视角) ----
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # ---- 前向 + loss (autocast 自动切换混合精度) ----
        with autocast_ctx:
            res = model(input_ids, labels=labels)
            # res.loss     : 主 CE 损失 (next-token prediction)
            # res.aux_loss : MoE 路由负载均衡损失 (非 MoE 时为 0)
            loss = res.loss + res.aux_loss
            # 梯度累积: 缩放 loss，防止 N 次累加后梯度过大
            loss = loss / args.accumulation_steps

        # ---- 反向传播 (fp16 场景 scaler 会放大 loss 防下溢) ----
        scaler.scale(loss).backward()

        # ---- 累积够 accumulation_steps 步才做一次真正的参数更新 ----
        if step % args.accumulation_steps == 0:
            # 先 unscale 恢复真实梯度 -> 裁剪 -> step，防梯度爆炸
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            scaler.step(optimizer)
            scaler.update()

            # set_to_none=True 比 zero_grad() 更快且更省内存
            optimizer.zero_grad(set_to_none=True)

        # ---- 打印训练日志 ----
        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            # 还原为未除 accumulation_steps 前的 loss，方便与常规 loss 对齐
            current_loss = loss.item() * args.accumulation_steps
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            # 预估本 epoch 剩余时间 (分钟)
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})

        # ---- 保存 checkpoint (只在主进程执行，避免多卡写盘冲突) ----
        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            # (1) 保存 "干净权重" (仅 state_dict，供 init_model 直接加载)
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)  # 剥离 torch.compile 包装
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            # (2) 保存 "完整续训检查点" (含 optimizer / scaler / step / wandb_id)
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')
            model.train()
            del state_dict

        # ---- 主动删除大张量，帮 GPU 及时释放显存 ----
        del input_ids, labels, res, loss

    # ---- 处理 epoch 末尾不足 accumulation_steps 的残余梯度 ----
    # 若 epoch 结尾恰好卡在累积中途，需要再手动 step 一次，避免丢失最后一批梯度
    if last_step > start_step and last_step % args.accumulation_steps != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)


if __name__ == "__main__":
    # =====================================================================
    # 命令行参数解析
    # =====================================================================
    parser = argparse.ArgumentParser(description="MiniMind Pretraining")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='pretrain', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="初始学习率（Pretrain 用较大 lr）")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型（bfloat16 / float16）")
    parser.add_argument("--num_workers", type=int, default=8, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=8, help="梯度累积步数（等效放大 batch）")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值（防梯度爆炸）")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=1000, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=340, type=int, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument("--data_path", type=str, default="../dataset/pretrain_t2t_mini.jsonl", help="预训练数据路径")
    parser.add_argument('--from_weight', default='none', type=str, help="基于哪个权重训练，为none则从头开始")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Pretrain", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    # init_distributed_mode: 若通过 torchrun 启动则建立 NCCL 通信；否则 no-op
    # 每个进程用 42+rank 作为种子，既保证跨进程差异化又可复现
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))

    # ========== 2. 配置目录、模型参数、检查ckp ==========
    # MiniMindConfig 是 transformers 风格的模型配置对象
    # 若 from_resume=1，尝试读回上次的续训检查点 (若不存在则为 None)
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None

    # ========== 3. 设置混合精度 ==========
    # bfloat16: 数值范围与 fp32 一致、精度略低，无需 GradScaler
    # float16 : 精度更高但数值范围小，需要 GradScaler 防止梯度下溢
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

    # ========== 4. 配置 wandb / swanlab ==========
    # 只在主进程创建 wandb run；续训时通过 wandb_id 接回同一条曲线
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb   # 用 swanlab 作 wandb 替代，接口一致
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"MiniMind-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. 定义模型、数据、优化器 ==========
    # from_weight='none' 表示从随机初始化开始训练 (预训练场景)
    # PretrainDataset: 把 jsonl 里的纯文本编码成 (input_ids, labels) 二元组
    # DistributedSampler: DDP 场景下保证不同 rank 拿到不同数据分片
    # GradScaler 只在 fp16 下启用；bfloat16 无需缩放
    # AdamW: 带 weight decay 的 Adam，是 LLM 预训练的标配优化器
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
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
    # DDP: 多卡之间自动 all-reduce 同步梯度，接口透明
    if args.use_compile == 1:
        model = torch.compile(model)
        Logger('torch.compile enabled')
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])

    # ========== 8. 开始训练循环 ==========
    # 每个 epoch 用不同随机种子 shuffle 数据
    # 若 start_step > 0 说明是续训，SkipBatchSampler 会跳过已训过的 batch
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)   # DDP 每 epoch 重新 shuffle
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
    # barrier 保证所有 rank 同步到达; destroy_process_group 释放 NCCL 资源
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()