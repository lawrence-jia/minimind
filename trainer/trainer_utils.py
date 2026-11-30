"""
训练工具函数集合
==================
本文件是所有训练脚本 (train_pretrain / train_full_sft / train_lora / train_dpo /
train_ppo / train_grpo / train_distillation / train_agent 等) 共享的底层工具，主要包含:
    1. 模型/分词器的初始化               (init_model)
    2. 分布式训练 (DDP) 环境的初始化      (init_distributed_mode)
    3. 学习率的余弦退火调度               (get_lr)
    4. 断点续训检查点的保存/加载          (lm_checkpoint)
    5. 支持"跳过前若干 batch"的采样器     (SkipBatchSampler)
    6. Reward Model 简易封装 (供 RL 使用)  (LMForRewardModel)
    7. 只在主进程打印日志的辅助函数        (Logger / is_main_process)
    8. 复现性用的随机种子设置             (setup_seed)
    9. 模型参数量统计 (支持 MoE)         (get_model_params)
"""
import os
import sys
# 让当前脚本无论是被 `python trainer/xxx.py` 还是 `python -m trainer.xxx` 启动，
# 都能以 "项目根" 为基准做绝对导入 (例如 `from model.model_minimind import ...`)。
__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import random
import math
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from model.model_minimind import MiniMindForCausalLM


def get_model_params(model, config):
    """
    统计并打印模型参数量。对 MoE 会同时打印 “总参数量” 与 “激活参数量”：
      - total  : 模型全部参数 (含所有 expert)
      - active : 单次前向真正参与计算的参数 ≈ 基础参数 + top-k 激活的 expert 参数

    对非 MoE 的 dense 模型 (active == total)，只打印总参数量。
    """
    # 全部参数量 (单位: M = 百万)
    total = sum(p.numel() for p in model.parameters()) / 1e6

    # MoE 相关超参: 路由专家数 / 每 token 激活的专家数 / 共享专家数
    n_routed = getattr(config, 'n_routed_experts', getattr(config, 'num_experts', 0))
    n_active = getattr(config, 'num_experts_per_tok', 0)
    n_shared = getattr(config, 'n_shared_experts', 0)

    # 用第 0 个 expert / shared_expert 的参数量作为单专家参数量的代表 (所有专家结构相同)
    expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.experts.0.' in n) / 1e6
    shared_expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.shared_experts.0.' in n) / 1e6

    # 基础参数 = 总参数 - 所有 routed expert - 所有 shared expert
    base = total - (expert * n_routed) - (shared_expert * n_shared)
    # 激活参数 = 基础参数 + n_active 个 routed expert + n_shared 个 shared expert
    active = base + (expert * n_active) + (shared_expert * n_shared)

    if active < total: Logger(f'Model Params: {total:.2f}M-A{active:.2f}M')
    else: Logger(f'Model Params: {total:.2f}M')


def is_main_process():
    """判断是否为主进程 (rank==0)。非 DDP 场景恒为 True。"""
    return not dist.is_initialized() or dist.get_rank() == 0


def Logger(content):
    """只在主进程打印，避免多卡训练时日志重复。"""
    if is_main_process():
        print(content)


def get_lr(current_step, total_steps, lr):
    """
    余弦退火 (Cosine) 学习率调度，同时把最低值限制在 0.1 * lr。

    公式:   lr(t) = lr * ( 0.1 + 0.45 * (1 + cos(π * t / T)) )
      - t=0     : 系数 1.00   ⇒ lr(0)  = lr
      - t=T/2   : 系数 0.55   ⇒ lr     = 0.55·lr
      - t=T     : 系数 0.10   ⇒ lr     = 0.10·lr   (下界)
    """
    return lr*(0.1 + 0.45*(1 + math.cos(math.pi * current_step / total_steps)))


def init_distributed_mode():
    """
    初始化 DDP (分布式) 训练环境。
    - 通过 `torchrun` 启动时会自动注入 RANK / LOCAL_RANK / WORLD_SIZE 环境变量
    - 未走 DDP 启动 (RANK == -1) 则直接返回 0，脚本按单进程模式运行
    - NCCL 是 NVIDIA GPU 之间的高性能通信后端

    返回: 当前进程使用的本机 GPU 编号 local_rank
    """
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # 非DDP模式

    dist.init_process_group(backend="nccl")   # 建立进程组
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)         # 把当前进程绑定到指定 GPU
    return local_rank


def setup_seed(seed: int):
    """
    统一固定 python / numpy / torch (CPU + CUDA) 的随机种子，
    并关闭 cudnn benchmark 以获得可复现结果 (会略微牺牲速度)。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def lm_checkpoint(lm_config, weight='full_sft', model=None, optimizer=None, epoch=0, step=0, wandb=None, save_dir='../checkpoints', **kwargs):
    """
    统一的 "检查点保存 / 加载" 接口。根据 model 是否为 None 切换行为：
      - model 非 None → 保存模式：写入 (a) 干净权重  (b) 完整续训检查点
      - model 为 None → 加载模式：从 *_resume.pth 里读回训练状态

    产出的两类文件:
        权重文件      {save_dir}/{weight}_{hidden_size}[_moe].pth        （仅 state_dict）
        续训检查点    {save_dir}/{weight}_{hidden_size}[_moe]_resume.pth （含 optimizer/step 等）

    参数:
        lm_config:  MiniMindConfig, 用于确定 hidden_size / MoE
        weight:     权重前缀（'pretrain'/'full_sft'/'dpo'/'ppo_actor' ...）
        model:      当前训练模型（可能被 DDP / torch.compile 包裹）
        optimizer:  优化器
        epoch/step: 当前进度
        wandb:      swanlab / wandb 的 run 对象，用于续训接回同一条曲线
        **kwargs:   额外对象（scaler / critic 等），若含 state_dict 则自动 dump
    """
    os.makedirs(save_dir, exist_ok=True)
    moe_path = '_moe' if lm_config.use_moe else ''
    # 干净权重：可被 init_model 直接加载
    ckp_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}.pth'
    # 完整续训检查点：包含 optimizer / step / wandb_id
    resume_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}_resume.pth'

    if model is not None:
        # ========== 保存模式 ==========
        # 1) 剥离 DDP / torch.compile 的包装，取到最底层的原始 model
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        raw_model = getattr(raw_model, '_orig_mod', raw_model)  # torch.compile 会挂上 _orig_mod
        # 2) 提取 state_dict，转 half + cpu 大幅缩小磁盘占用
        state_dict = raw_model.state_dict()
        state_dict = {k: v.half().cpu() for k, v in state_dict.items()}
        # 3) 先写 .tmp 再 rename，避免写入中断导致文件损坏
        ckp_tmp = ckp_path + '.tmp'
        torch.save(state_dict, ckp_tmp)
        os.replace(ckp_tmp, ckp_path)
        # 4) 记录 wandb/swanlab run_id，续训时能接回同一条曲线
        wandb_id = None
        if wandb:
            if hasattr(wandb, 'get_run'):
                run = wandb.get_run()
                wandb_id = getattr(run, 'id', None) if run else None
            else:
                wandb_id = getattr(wandb, 'id', None)

        # 5) 组装完整续训包
        resume_data = {
            'model': state_dict,
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'step': step,
            'world_size': dist.get_world_size() if dist.is_initialized() else 1,  # 跨卡数续训时用它换算 step
            'wandb_id': wandb_id
        }
        # 6) 允许挂载额外对象 (scaler / critic / ref_model 等)
        for key, value in kwargs.items():
            if value is not None:
                if hasattr(value, 'state_dict'):
                    # 是 nn.Module / GradScaler 等，剥壳后取 state_dict
                    raw_value = value.module if isinstance(value, DistributedDataParallel) else value
                    raw_value = getattr(raw_value, '_orig_mod', raw_value)
                    resume_data[key] = raw_value.state_dict()
                else:
                    # 普通标量 / dict 直接保存
                    resume_data[key] = value

        # 7) 同样用 .tmp → rename 保证原子性
        resume_tmp = resume_path + '.tmp'
        torch.save(resume_data, resume_tmp)
        os.replace(resume_tmp, resume_path)
        del state_dict, resume_data
        torch.cuda.empty_cache()
    else:
        # ========== 加载模式 ==========
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location='cpu')
            # 跨卡数续训时的 step 修正：
            # 原 8 卡训练，现在改 4 卡 → 每个 epoch 的 step 数会翻倍，
            # 按 saved_ws / current_ws 的比例把 step 缩放到新坐标系
            saved_ws = ckp_data.get('world_size', 1)
            current_ws = dist.get_world_size() if dist.is_initialized() else 1
            if saved_ws != current_ws:
                ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
                Logger(f'GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}')
            return ckp_data
        return None


def init_model(lm_config, from_weight='pretrain', tokenizer_path='../model', save_dir='../out', device='cuda'):
    """
    构建 (model, tokenizer) 二元组，是所有训练脚本的统一入口。

    工作流程：
      1) 从 tokenizer_path（默认 ../model，含 tokenizer.json / tokenizer_config.json）加载分词器
      2) 用 lm_config 构造一个全新的 MiniMindForCausalLM（权重随机初始化）
      3) 若 from_weight != 'none'，则从 out/{from_weight}_{hidden_size}[_moe].pth 加载权重
         - from_weight='pretrain'  → 基于预训练权重继续 SFT
         - from_weight='full_sft'  → 基于 SFT 权重继续 RL / LoRA / KD
         - from_weight='none'      → 从随机初始化开始（预训练阶段）
      4) strict=False：允许 pth 里存在但当前模型没有的 key（如 LoRA/Critic 额外层）

    返回:
        model     : 已加载权重、并 .to(device) 的模型
        tokenizer : transformers 风格分词器
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = MiniMindForCausalLM(lm_config)

    if from_weight!= 'none':
        moe_suffix = '_moe' if lm_config.use_moe else ''
        weight_path = f'{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        weights = torch.load(weight_path, map_location=device)
        model.load_state_dict(weights, strict=False)

    get_model_params(model, lm_config)
    Logger(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    return model.to(device), tokenizer


class SkipBatchSampler(Sampler):
    """
    带 "跳过前 N 个 batch" 能力的自定义采样器，主要用于断点续训：
    续训时若已知上次训到 step=1234，就用 skip_batches=1234 直接跳过前 1234 个 batch，
    从第 1235 个 batch 开始继续训练，避免重复消费数据。

    使用上与普通 batch_sampler 一致，每次 yield 一个 index 列表（长度 == batch_size）。
    """
    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler                # 底层 index 来源 (DistributedSampler 或 list)
        self.batch_size = batch_size
        self.skip_batches = skip_batches      # 需要跳过的 batch 数

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                # 攒够 batch_size 才判断：前 skip_batches 个直接丢弃
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        # 处理最后一个不满 batch_size 的 tail batch（且必须已经跳过完毕）
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        # 总 batch 数 - 跳过数 = 真正会 yield 的 batch 数
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)


class LMForRewardModel:
    """
    Reward Model 的轻量封装 (RLHF / RLAIF 训练时使用)。

    项目默认使用 `InternLM2-1.8B-Reward` 作为奖励模型：
      - 输入 : (messages 对话历史, response 候选回答)
      - 输出 : 一个连续实数 score，越高代表回答质量越好
      - 分数被 clip 到 [-3, 3]，避免极端值影响 advantage 归一化

    注意: 此模型只做前向推理、不参与梯度更新，因此 .eval() + torch.no_grad()。
    """
    def __init__(self, model_path, device="cuda", dtype=torch.float16):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=True)
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def get_score(self, messages, response):
        """
        对 (对话历史 + 候选回答) 做打分。
        实现: 把历史多轮消息拼成一段文本 → 作为 user 输入; response → 作为 assistant 输入;
              交给 InternLM2 的 `get_score` 方法返回连续分数。
        """
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
        last_query = messages[-1]['content'] if messages else ""
        message_context = f"{history_text}\n以上是对话历史。我的新问题是：\n{last_query}" if history_text else last_query
        eval_messages = [
            {"role": "user", "content": message_context},
            {"role": "assistant", "content": response}
        ]
        score = self.model.get_score(self.tokenizer, eval_messages)
        # clip 到 [-3, 3]，避免极端奖励撑爆 advantage 归一化
        return max(min(score, 3.0), -3.0)