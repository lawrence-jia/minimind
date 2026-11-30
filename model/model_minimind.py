# 导入 math、PyTorch 主库 torch 以及 functional 子模块 F（提供 softmax、cross_entropy 等无状态函数）
import math, torch, torch.nn.functional as F
# 从 torch 导入 nn 子模块，用于构建网络层（Linear、Embedding、Module 等）
from torch import nn
# 从 HuggingFace transformers 导入激活函数注册表：可用字符串（如 'silu'）取到对应的激活函数对象
from transformers.activations import ACT2FN
# 导入 HF 三个基类：预训练模型基类、生成 Mixin（提供 .generate 等能力）、配置基类
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
# 导入 MoE 版本的因果 LM 输出容器：比普通版多了 aux_loss 字段（专家负载均衡损失）
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Config
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
# MiniMind 的配置类，继承 HF PretrainedConfig；决定网络形状与超参，会被序列化到 config.json
class MiniMindConfig(PretrainedConfig):
    # 模型类型标识；HF 用它区分不同架构，注册到 AutoConfig/AutoModel 时也靠它匹配
    model_type = "minimind"
    # 构造函数：三个最常改的显式参数 + kwargs 兜底其余字段，便于从任意 dict 恢复配置
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        # 先让父类消费通用字段（如 pad_token_id、torch_dtype、architectures 等）
        super().__init__(**kwargs)
        # 隐藏维度：词向量与残差流的宽度；决定整体参数量的核心尺度之一
        self.hidden_size = hidden_size
        # Transformer 块的堆叠层数；越深容量越大，训练成本也越高
        self.num_hidden_layers = num_hidden_layers
        # 是否启用 MoE FFN；True 时 Block 里的 mlp 会替换为 MOEFeedForward
        self.use_moe = use_moe
        # dropout 概率；训练时对 attention 权重与残差路径生效
        self.dropout = kwargs.get("dropout", 0.0)
        # 词表大小；必须与 tokenizer 一致，MiniMind 使用自训的 6400 词表
        self.vocab_size = kwargs.get("vocab_size", 6400)
        # 起始 token id（BOS）
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        # 结束 token id（EOS）；generate 循环里作为停止信号
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        # 是否启用 PyTorch 的 Flash Attention（scaled_dot_product_attention），加速训练
        self.flash_attn = kwargs.get("flash_attn", True)
        # Query 头数；多头注意力的头数量
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        # KV 头数；小于 Q 头数即启用 GQA（Grouped-Query Attention）以节省显存/带宽
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        # 每个 head 的维度；默认按 hidden_size 平均分（768/8=96）
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        # FFN 激活函数名；silu 配 gate/up 双投影即经典 SwiGLU
        self.hidden_act = kwargs.get("hidden_act", 'silu')
        # FFN 中间维度：hidden*π/64 向上取整对齐 64，兼顾扩展比例与 GPU 步长
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
        # 支持的最大位置长度；决定 RoPE 预计算表长度上限
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        # RMSNorm 的数值稳定 epsilon
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        # RoPE 基频 θ；越大越利于外推到更长上下文
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        # 是否绑定 lm_head 与 embedding 权重（tie weights），显著省参数
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
        # 推理时是否启用 YaRN 位置缩放策略（长上下文外推）
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)
        # 若启用 YaRN，则填入其参数；否则置 None，precompute_freqs_cis 走标准 RoPE 分支
        self.rope_scaling = {
            "beta_fast": 32,                              # 高频段边界：完全保留原频率的通道数
            "beta_slow": 1,                               # 低频段边界：完全走 1/factor 缩放的通道
            "factor": 16,                                 # 位置缩放倍数（例如 2048*16=32768）
            "original_max_position_embeddings": 2048,     # 训练阶段实际见过的最大位置
            "attention_factor": 1.0,                      # 对 cos/sin 幅值的额外缩放（温度补偿）
            "type": "yarn"                                # 缩放类型标识
        } if self.inference_rope_scaling else None
        ### MoE specific configs (ignored if use_moe = False)
        # 专家总数
        self.num_experts = kwargs.get("num_experts", 4)
        # 每个 token 路由到几个专家（top-k）；1 即硬门控
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        # 每个专家 FFN 的中间维度；默认与稠密 FFN 相同
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        # 是否把 top-k 权重归一化（使选中专家上的权重和为 1）
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        # 负载均衡辅助损失系数；越大越强调专家使用均衡
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
# RMSNorm：LLaMA 家族常用的归一化层；相较 LayerNorm 省去减均值，计算更快、效果相近
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        # 调用父类构造，注册参数容器
        super().__init__()
        # 保存 epsilon，用于数值稳定
        self.eps = eps
        # 每维一个可学习缩放因子，初始化为 1（等价于恒等映射）
        self.weight = nn.Parameter(torch.ones(dim))

    # 归一化核心：x * rsqrt(mean(x^2) + eps)，对最后一维做 RMS 归一化
    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    # 前向：升到 fp32 归一化保数值稳定，再乘可学习缩放，最后 cast 回原 dtype（如 bf16）
    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)

# 预计算 RoPE 的 cos/sin 表；一次算好整个模型共享，避免每步重复三角函数
def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    # 基础频率 θ_i = 1/base^(2i/dim)，只需 dim/2 个（每对通道一个频率）；attn_factor 默认为 1
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None: # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp
        # 解包 YaRN 参数：训练最大长度、缩放倍数 s、快/慢通道边界、attention 温度补偿系数
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        # 只有当推理长度 > 训练长度时才需要缩放
        if end / orig_max > 1.0:
            # 由波长阈值反解通道下标：解出满足波长要求的维度序号
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            # 低维界 low：完全保留原频率；高维界 high：完全缩放；中间线性过渡
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            # 生成 0/1 之间的线性 ramp：γ=0 保留高频，γ=1 缩放低频
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            # 按 (1-γ) + γ/s 混合，得到 YaRN 调整后的频率
            freqs = freqs * (1 - ramp + ramp / factor)
    # 位置索引 t = 0..end-1
    t = torch.arange(end, device=freqs.device)
    # 外积得到 [seq_len, dim/2] 的角度矩阵
    freqs = torch.outer(t, freqs).float()
    # cat 复制成 [seq_len, dim]，与 rotate_half 实现相匹配；attn_factor 做整体幅值补偿（YaRN 温度）
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    # 返回 cos/sin 两张查找表，供每一层的 Attention 使用
    return freqs_cos, freqs_sin

# 对 Q/K 施加 RoPE 旋转位置编码；unsqueeze_dim=1 是为了广播到 [B, H, T, D]
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    # rotate_half：把向量后半段取反挪到前面，实现 (x1,x2) -> (-x2,x1) 的复数乘法虚部
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    # 旋转公式：q' = q*cos + rotate_half(q)*sin，等价于在复平面上乘以 e^{iθ}
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed

# GQA 用：把 KV 头复制 n_rep 份，凑成和 Q 头数一样多，方便做 scaled_dot_product_attention
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    # 输入形状：[B, T, n_kv, D]
    bs, slen, num_key_value_heads, head_dim = x.shape
    # n_rep=1 即非 GQA，直接返回
    if n_rep == 1: return x
    # 插入新维度并 expand（不复制内存），再 reshape 展平：[B, T, n_kv*n_rep, D]
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))

# 注意力模块：GQA + RoPE + QK-Norm + KV Cache + 可选 Flash Attention
class Attention(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        # 若未设置 kv 头数，则退化为标准 MHA（kv 头数 = Q 头数）
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        # 本地 Q 头数
        self.n_local_heads = config.num_attention_heads
        # 本地 KV 头数
        self.n_local_kv_heads = self.num_key_value_heads
        # 每组共享 KV 的 Q 头数量（Q/KV 头数之比）
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        # 每个 head 的维度
        self.head_dim = config.head_dim
        # 因果注意力（下三角掩码）：语言模型只允许看历史
        self.is_causal = True
        # Q/K/V 投影；LLaMA 家族惯例不使用 bias
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        # 输出投影：把多头 concat 后的向量映射回 hidden_size
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        # QK-Norm：分别对 Q/K 做 RMSNorm，缓解注意力数值 scale 漂移（Qwen2 类做法）
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        # 训练时的两个 dropout：attention 权重 + 残差路径
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        # 记住 dropout 比例，供 SDPA 使用
        self.dropout = config.dropout
        # 是否可用 Flash Attention：PyTorch 提供 SDPA 且配置里允许
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        # x: [B, T, C]；取出 batch 与序列长度
        bsz, seq_len, _ = x.shape
        # 分别做 Q/K/V 线性投影
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        # reshape 为多头：[B, T, H, D]
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        # 先对 Q/K 做 RMSNorm，再打 RoPE
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        # 从外部拿到当前段落的 cos/sin
        cos, sin = position_embeddings
        # 施加 RoPE 旋转位置编码
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        # KV Cache：把历史 KV 拼在前面，实现增量解码
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        # 返回新的 KV Cache（供下一步复用）
        past_kv = (xk, xv) if use_cache else None
        # 转到 SDPA 期望的 [B, H, T, D]；同时把 KV 头复制到 Q 头数
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))
        # 若可用 SDPA 且当前分支不受因果 KV Cache 限制，则调 Flash Attention 一步到位
        if self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:
            # 手写 attention 分支：适用于生成阶段（seq_len=1）或带 padding mask 的情形
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            # 因果掩码：只对新增段落 [-seq_len:] 施加上三角 -inf（KV 缓存的历史列全部可见）
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
            # padding mask：把 mask=0 的位置加上很大的负数（softmax 后接近 0）
            if attention_mask is not None: scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
            # softmax（fp32 保精度）+ dropout + 加权求和
            output = self.attn_dropout(F.softmax(scores.float(), dim=-1).type_as(xq)) @ xv
        # 换回 [B, T, H*D] 并展平多头
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        # 输出投影 + 残差 dropout
        output = self.resid_dropout(self.o_proj(output))
        # 返回结果与新缓存
        return output, past_kv

# SwiGLU FFN：down( silu(gate(x)) * up(x) )，比普通 GELU-MLP 表达力更强，LLaMA 系列标配
class FeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig, intermediate_size: int = None):
        super().__init__()
        # 允许 MoE 场景传入更小的 intermediate_size；否则用配置默认值
        intermediate_size = intermediate_size or config.intermediate_size
        # gate 与 up 两个并行投影：一个作为门控、一个作为通道信号
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        # 门控激活函数（默认 silu）
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        # SwiGLU：门控相乘后再降维回到 hidden_size
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

# MoE FFN：Top-k 路由 + 多专家 SwiGLU + 负载均衡辅助损失
class MOEFeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        # 保存配置以便前向读取
        self.config = config
        # 路由器：把 token 表示投影到专家数维度，之后 softmax 得到路由概率
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        # 若干个 FFN 专家（每个都是一个 SwiGLU）
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])
        # 激活函数（此处未直接使用，保留以便扩展）
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        # x: [B, T, C]，先展平成 [B*T, C]，便于按 token 路由
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)
        # 路由概率
        scores = F.softmax(self.gate(x_flat), dim=-1)
        # 取每个 token 的 top-k 专家与对应权重
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        # 可选：把 top-k 权重归一化，使被选中专家的权重和为 1
        if self.config.norm_topk_prob: topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        # 输出容器：与展平后的 x 同形
        y = torch.zeros_like(x_flat)
        # 遍历每个专家，把路由到它的 token 收集起来计算
        for i, expert in enumerate(self.experts):
            # 该专家是否被某个 token 选中（top-k 中是否含 i）
            mask = (topk_idx == i)
            if mask.any():
                # 找到需要经过此专家的 token 下标
                token_idx = mask.any(dim=-1).nonzero().flatten()
                # 取到这些 token 对应的路由权重
                weight = topk_weight[mask].view(-1, 1)
                # 计算专家输出并按路由权重累加回全局输出
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:
                # 兜底：本 step 未被激活的专家加一个 0 贡献，避免 DDP 报未使用参数
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
        # 训练时计算负载均衡辅助损失：鼓励每个专家被选中的比例接近其平均路由概率
        if self.training and self.config.router_aux_loss_coef > 0:
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            # 推理时 aux_loss=0（保留字段，方便上层统一聚合）
            self.aux_loss = scores.new_zeros(1).squeeze()
        # 还原形状 [B, T, C]
        return y.view(batch_size, seq_len, hidden_dim)

# 单个 Transformer 块：Pre-Norm + 自注意力 + Pre-Norm + FFN(或 MoE)，两次残差
class MiniMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: MiniMindConfig):
        super().__init__()
        # 自注意力子层
        self.self_attn = Attention(config)
        # 注意力前的 RMSNorm（Pre-Norm 结构，训练更稳定）
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # FFN 前的 RMSNorm
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # 视配置选择稠密 FFN 或 MoE FFN
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        # 保存残差
        residual = hidden_states
        # 注意力：Pre-Norm → self_attn，返回结果与新 KV Cache
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        # 残差相加（第一处 residual）
        hidden_states += residual
        # FFN：Pre-Norm → mlp，直接与主干残差相加（第二处 residual）
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        # 返回本层输出与本层 KV Cache
        return hidden_states, present_key_value

# 主干模型：embedding → N 层 MiniMindBlock → 末端 RMSNorm；管理 RoPE buffer 与 MoE aux_loss 聚合
class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        # 保存配置
        self.config = config
        # 抽出常用超参
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        # token embedding（若开启 tie_word_embeddings，会与 lm_head 共享权重）
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        # embedding 后的 dropout
        self.dropout = nn.Dropout(config.dropout)
        # N 层 Transformer Block
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])
        # 末端 RMSNorm（LLaMA 结构：输出投影前统一归一化）
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # 预计算 RoPE cos/sin 表并注册为非持久化 buffer（不进 state_dict，节省存盘体积）
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
        # 输入 shape：[B, T]
        batch_size, seq_length = input_ids.shape
        # 兼容 HF 新版 DynamicCache（有 layers 属性），此处不使用，重置为 None
        if hasattr(past_key_values, 'layers'): past_key_values = None
        # 规范化 past_key_values 为 list[None]，与层数对齐
        past_key_values = past_key_values or [None] * len(self.layers)
        # 当前 batch 的历史长度：用于确定 RoPE 起始位置
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        # embedding + dropout（得到 [B, T, C]）
        hidden_states = self.dropout(self.embed_tokens(input_ids))
        # Recompute RoPE buffers lost during meta-device init (transformers>=5.x)
        # 兜底：如果 buffer 因 meta 初始化被清零，则在设备上重新算一遍
        if self.freqs_cos[0, 0] == 0:
            freqs_cos, freqs_sin = precompute_freqs_cis(dim=self.config.head_dim, end=self.config.max_position_embeddings, rope_base=self.config.rope_theta, rope_scaling=self.config.rope_scaling)
            self.freqs_cos, self.freqs_sin = freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device)
        # 取当前 [start_pos, start_pos+T) 的 RoPE cos/sin
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])
        # 收集每层的新 KV Cache
        presents = []
        # 逐层前向，把上一层输出与对应缓存传入下一层
        for layer, past_key_value in zip(self.layers, past_key_values):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)
        # 末端 RMSNorm
        hidden_states = self.norm(hidden_states)
        # 聚合所有 MoE 层的 aux_loss（若无 MoE 层则为 0）
        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)], hidden_states.new_zeros(1).squeeze())
        # 返回三元组：主表征、KV Cache 列表、辅助损失
        return hidden_states, presents, aux_loss

# 顶层因果 LM：继承 HF PreTrainedModel + GenerationMixin，即可 from_pretrained / save_pretrained / generate
class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    # 告诉 HF：这个模型使用的 Config 类
    config_class = MiniMindConfig
    # 声明权重绑定关系：lm_head.weight 与 model.embed_tokens.weight 是同一份
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    def __init__(self, config: MiniMindConfig = None):
        # 允许在没配置时用默认配置构建
        self.config = config or MiniMindConfig()
        # 调用父类构造（会做 init_weights 等前置工作）
        super().__init__(self.config)
        # 主干模型
        self.model = MiniMindModel(self.config)
        # 语言建模头（logits 投影），无 bias
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        # 若开启 tie weights，则让 embedding 与 lm_head 共享同一份权重张量
        if self.config.tie_word_embeddings: self.model.embed_tokens.weight = self.lm_head.weight
        # HF 惯例：初始化权重、绑权重、注册钩子
        self.post_init()

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        # 走主干得到隐状态、KV Cache、MoE 辅助损失
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        # logits_to_keep：只对最后若干个 token 计算 logits（generate 场景省显存）
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        # 训练损失：只有 labels 存在时才计算
        loss = None
        if labels is not None:
            # 因果 LM 的标签是 shift by one：预测第 t+1 个 token
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
            # ignore_index=-100 用于忽略 pad 位置
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        # 用 HF 的 MoeCausalLMOutputWithPast 打包返回，兼容 Trainer/pipeline 使用
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)
    
    # https://github.com/jingyaogong/minimind/discussions/611
    # 自定义 generate：更轻量、可控的采样循环，不依赖 HF 的 GenerationConfig
    @torch.inference_mode()
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs):
        # 兼容 kwargs 里传入 input_ids；num_return_sequences 通过 repeat 复制样本实现
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        # 同步复制 attention_mask
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        # 可从 kwargs 传入已有 KV Cache（例如接续对话）
        past_key_values = kwargs.pop("past_key_values", None)
        # 每个样本是否已经生成到 EOS 的标记
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        # streamer：边生成边把 token 送出（如逐字打印）
        if streamer: streamer.put(input_ids.cpu())
        # 主循环：最多生成 max_new_tokens 个新 token
        for _ in range(max_new_tokens):
            # 用 KV Cache 时只喂本步新增部分；否则每次喂完整序列
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
            # 每生成一步就把 attention_mask 长度扩 1
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            # 取最后一步 logits 并做温度缩放
            logits = outputs.logits[:, -1, :] / temperature
            # 重复惩罚：对已经出现过的 token 的 logit 做压制
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i]); score = logits[i, seen]; logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            # top-k 截断：只保留 top-k 个候选，其他置 -inf
            if top_k > 0: 
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
            # top-p (nucleus) 截断：累计概率超过 top_p 的尾部候选置 -inf
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                # 保留第一个越过阈值的 token，其余全部裁掉
                mask[..., 1:], mask[..., 0] = mask[..., :-1].clone(), 0
                logits[mask.scatter(1, sorted_indices, mask)] = -float('inf')
            # 采样或贪心：do_sample=True 用 multinomial 抽样，False 用 argmax
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
            # 已结束的样本继续填 EOS，避免影响 batch 中其他未结束样本
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)
            # 把新 token 追加到序列末尾
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            # 更新 KV Cache（若启用）
            past_key_values = outputs.past_key_values if use_cache else None
            # 向 streamer 推送新 token
            if streamer: streamer.put(next_token.cpu())
            # 若所有样本都到达 EOS 则提前退出
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all(): break
        # 通知 streamer 结束
        if streamer: streamer.end()
        # 需要 return_kv 时同时返回 KV Cache，便于接续下一轮对话
        if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
        # 默认只返回生成的 token id
        return input_ids
