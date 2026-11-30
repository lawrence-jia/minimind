# =====================================================================================
# MiniMind 分词器 (Tokenizer) 训练脚本
# =====================================================================================
# 【核心目的】
#   从零训练一个 Byte-Level BPE 分词器，产出可直接被 HuggingFace `AutoTokenizer` 加载的
#   tokenizer.json / tokenizer_config.json。
#
# 【何时会用】
#   - MiniMind 项目自带训练好的分词器 (放在 ./model/ 下)，正常情况下无需重训。
#   - 本脚本主要作为教学示例：展示 BPE 训练、特殊 token 设计、chat_template 组装、
#     压缩率评估等分词器工程的完整链路。
#
# 【核心概念】
#   1) BPE (Byte-Pair Encoding):
#      经典子词分词算法。从字符 (或字节) 出发，反复把出现频率最高的相邻对合并成新 token，
#      直到达到目标词表大小 (vocab_size)。
#   2) Byte-Level:
#      在 BPE 之前先把文本转成 UTF-8 字节流，然后以 256 个字节为初始字母表。
#      好处：任何 unicode 字符都能被表示，永远不会 OOV (out-of-vocabulary)。
#   3) 特殊 token 分两类：
#      - special_tokens_list      : "真·特殊 token"，编解码时永远不参与拆分 (如 <|im_start|>)
#      - additional_tokens_list   : 逻辑上的功能标记 (如 <think>/<tool_call>)，但作为普通 token 参与 BPE
#      - buffer_tokens            : 占位 token，预留 ID 位置便于未来扩展 (<|buffer1|>...<|bufferN|>)
#   4) chat_template:
#      Jinja2 模板字符串，将多轮对话消息 → 拼装为模型输入格式。
#      MiniMind 的 template 中原生支持 <tool_call>、<tool_response>、<think> 等标签。
#
# 【产出目录结构】 (TOKENIZER_DIR)
#     ├── tokenizer.json          BPE 主文件 (vocab + merges + 特殊 token)
#     ├── tokenizer_config.json   HuggingFace 上层配置 (bos/eos/pad/chat_template 等)
#     ├── vocab.json              原始词表
#     └── merges.txt              BPE 合并规则
# =====================================================================================

# 注：不建议再重复训练tokenizer（"词典"），MiniMind已自带，此脚本仅供学习和参考。基于不同词典训练的模型将导致输出完全不统一，降低社区的模型复用性
# Note: It is not recommended to re-train the tokenizer. MiniMind already includes one. This script is for learning and reference only. Training models with different tokenizers will lead to inconsistent outputs and reduce model reusability in the community.
import os
import json
from tokenizers import decoders, models, pre_tokenizers, trainers, Tokenizer

# --------- 全局配置：训练数据、输出目录、词表规模、预留特殊 token 数 ---------
DATA_PATH = '../dataset/sft_t2t_mini.jsonl'   # 训练语料（sft mini 数据，快速演示用）
TOKENIZER_DIR = '../model_learn_tokenizer/'   # 输出目录 (不覆盖官方 ./model/)
VOCAB_SIZE = 6400                             # 目标词表大小 (含 256 字节 + 特殊 token)
SPECIAL_TOKENS_NUM = 36                       # 预留的特殊 token 总数 (差额自动用 buffer 补齐)

def get_texts(data_path):
    """
    语料生成器：从 SFT 数据集 (.jsonl) 中逐行抽取文本，作为 BPE 训练的输入语料。

    工作流程：
        1. 按行读取 jsonl 文件（每行一个 JSON 对象）。
        2. 解析出 conversations 列表里每条消息的 content 字段（user / assistant 的对话文本）。
        3. 将同一条样本的多轮内容用换行拼成一段纯文本，通过 yield 逐条产出。
        4. 只取前 10000 行做演示（教学用途，正式训练应移除此上限并用 pretrain 数据）。

    参数:
        data_path (str): jsonl 语料路径，本项目指向 sft_t2t_mini.jsonl。

    产出:
        str: 一条被拼接好的纯文本样本，供 tokenizer.train_from_iterator 消费。

    备注:
        - 使用 generator（yield）而非一次性 load，避免大文件占满内存。
        - errors='ignore' 与 try/except 用于跳过坏行，保证训练不中断。
        - 这里"把对话拼成文本"只是为了给 BPE 提供字符流，并不关心对话结构。
    """
    with open(data_path, 'r', encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            if i >= 10000: break # 选10000行测试
            try:
                data = json.loads(line)
                contents = [item.get('content') for item in data.get('conversations', []) if item.get('content')]
                if contents:
                    yield "\n".join(contents)
            except json.JSONDecodeError:
                continue

def train_tokenizer(data_path, tokenizer_dir, vocab_size, special_tokens_num=SPECIAL_TOKENS_NUM):
    """
    训练一个 Byte-Level BPE 分词器，并保存为 HuggingFace 兼容格式。

    整体流程：
        1) 初始化空的 BPE Tokenizer；
        2) 挂载 ByteLevel 预分词器（保证 256 个字节全部可表示，杜绝 OOV）；
        3) 组装特殊 token 列表（对话/多模态/工具/思考/预留 buffer 共 special_tokens_num 个）；
        4) 用 BpeTrainer 从语料迭代器中训练，达到目标 vocab_size 后停止合并；
        5) 挂载 ByteLevel 解码器（负责把字节 token 还原成人类可读文本）；
        6) 保存 tokenizer.json，并根据规则改写 added_tokens 的 special 字段；
        7) 生成 HuggingFace 上层需要的 tokenizer_config.json（含 bos/eos/pad、chat_template 等）。

    参数:
        data_path (str): 训练语料文件路径。
        tokenizer_dir (str): 输出目录，会写入 tokenizer.json / tokenizer_config.json / vocab.json / merges.txt。
        vocab_size (int): 目标词表大小（含特殊 token 与字节 token）。
        special_tokens_num (int): 预留的特殊 token 总数（默认 36），不够会自动用 <|bufferN|> 补齐。

    输出:
        无返回值。产物写入 tokenizer_dir，供 AutoTokenizer.from_pretrained 直接加载。

    关键概念说明:
        - special_tokens_list: "真·特殊 token"，编码/解码时不会被拆分，会被 HF 特殊对待。
        - additional_tokens_list: 逻辑上是标记（如 <think>），但在词表里作为普通 token 存在，
          训练时可能参与 BPE 合并规则（这里最后又通过修改 JSON 把 special 置为 False）。
        - buffer_tokens: 占位 token，为未来扩展预留 ID 位置，避免以后加新功能重训分词器。
        - initial_alphabet=ByteLevel.alphabet(): 把 256 个字节全部预置进词表，保证零 OOV。
    """
    tokenizer = Tokenizer(models.BPE())
    # ByteLevel 预分词器: 先按字节切开, 保证 256 个字节都可表示 → 永远不会 OOV
    # add_prefix_space=False 表示不给每个词自动加前导空格 (中文场景更合适)
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    # ---- 真·特殊 token：编解码永远不会被切分 ----
    # 包含: 对话结构标签 (im_start/im_end), 多模态占位 (image_pad/audio_pad),
    #       视觉/语音区间标记 (vision_start/vision_end), TTS 相关等
    special_tokens_list = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", 
        "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", 
        "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", 
        "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>"
    ]

    # ---- 功能性标签：逻辑上是标记，但作为普通 token 参与 BPE 合并 ----
    # 这些是 MiniMind chat_template 里会用到的关键标签
    #   <tool_call>/<tool_response>    : 工具调用相关
    #   <think>/</think>               : 思考链 (Chain-of-Thought) 标签
    additional_tokens_list = [
        "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
        "<think>", "</think>"
    ]
    # 剩余的名额自动用 <|bufferN|> 占位, 为未来扩展预留 ID 位置
    # 好处: 以后加新功能可以直接替换 buffer token, 而不必重训整个分词器
    num_buffer = special_tokens_num - len(special_tokens_list + additional_tokens_list)
    buffer_tokens = [f"<|buffer{i}|>" for i in range(1, num_buffer + 1)] # 预留一定数量的token位置
    all_special_tokens = special_tokens_list + additional_tokens_list + buffer_tokens

    # ---- BPE 训练器 ----
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,                             # 目标词表大小
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),   # 把 256 个字节全预置进词表
        special_tokens=all_special_tokens                  # 特殊 token 会被分配到最前面的 ID
    )
    texts = get_texts(data_path)                           # 语料生成器
    tokenizer.train_from_iterator(texts, trainer=trainer)  # 开始训练 BPE 合并规则
    tokenizer.decoder = decoders.ByteLevel()               # 解码器: 把字节还原为人类可读文本
    tokenizer.add_special_tokens(special_tokens_list)      # 注册"真·特殊 token"

    # ---- 保存 tokenizer.json + vocab.json + merges.txt ----
    os.makedirs(tokenizer_dir, exist_ok=True)
    tokenizer.save(os.path.join(tokenizer_dir, "tokenizer.json"))
    tokenizer.model.save(tokenizer_dir)

    # 手动改写 tokenizer.json 里的 added_tokens.special 字段:
    # 让 additional_tokens_list (如 <think>) 的 special=False, 使其像普通 token 一样参与训练
    tokenizer_json_path = os.path.join(tokenizer_dir, "tokenizer.json")
    with open(tokenizer_json_path, 'r', encoding='utf-8') as f:
        tokenizer_data = json.load(f)
    for token_info in tokenizer_data.get('added_tokens', []):
        if token_info['content'] not in special_tokens_list:
            token_info['special'] = False
    with open(tokenizer_json_path, 'w', encoding='utf-8') as f:
        json.dump(tokenizer_data, f, ensure_ascii=False, indent=2)

    # ---- 组装 HuggingFace 上层需要的 added_tokens_decoder ----
    # 用于告诉上层 tokenizer: 每个 ID 对应哪个特殊 token / 是否 special / 是否 lstrip 等
    added_tokens_decoder = {}
    for i, token in enumerate(all_special_tokens):
        idx = tokenizer.token_to_id(token)
        added_tokens_decoder[str(idx)] = {
            "content": token,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": True if token in special_tokens_list else False
        }

    config = {
        "add_bos_token": False,
        "add_eos_token": False,
        "add_prefix_space": False,
        "added_tokens_decoder": added_tokens_decoder,
        "additional_special_tokens": [t for t in special_tokens_list if t not in ["<|endoftext|>"]],
        "bos_token": "<|im_start|>",
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|im_end|>",
        "legacy": True,
        "model_max_length": 131072,
        "pad_token": "<|endoftext|>",
        "sp_model_kwargs": {},
        "spaces_between_special_tokens": False,
        "unk_token": "<|endoftext|>",
        "image_token": "<|image_pad|>",
        "audio_token": "<|audio_pad|>",
        "video_token": "<|video_pad|>",
        "vision_bos_token": "<|vision_start|>",
        "vision_eos_token": "<|vision_end|>",
        "audio_bos_token": "<|audio_start|>",
        "audio_eos_token": "<|audio_end|>",
        "chat_template": "{%- if tools %}\n    {{- '<|im_start|>system\\n' }}\n    {%- if messages[0].role == 'system' %}\n        {{- messages[0].content + '\\n\\n' }}\n    {%- endif %}\n    {{- \"# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\" }}\n    {%- for tool in tools %}\n        {{- \"\\n\" }}\n        {{- tool | tojson }}\n    {%- endfor %}\n    {{- \"\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n</tool_call><|im_end|>\\n\" }}\n{%- else %}\n    {%- if messages[0].role == 'system' %}\n        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\n    {%- endif %}\n{%- endif %}\n{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n{%- for message in messages[::-1] %}\n    {%- set index = (messages|length - 1) - loop.index0 %}\n    {%- if ns.multi_step_tool and message.role == \"user\" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}\n        {%- set ns.multi_step_tool = false %}\n        {%- set ns.last_query_index = index %}\n    {%- endif %}\n{%- endfor %}\n{%- for message in messages %}\n    {%- if message.content is string %}\n        {%- set content = message.content %}\n    {%- else %}\n        {%- set content = '' %}\n    {%- endif %}\n    {%- if (message.role == \"user\") or (message.role == \"system\" and not loop.first) %}\n        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}\n    {%- elif message.role == \"assistant\" %}\n        {%- set reasoning_content = '' %}\n        {%- if message.reasoning_content is string %}\n            {%- set reasoning_content = message.reasoning_content %}\n        {%- else %}\n            {%- if '</think>' in content %}\n                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}\n                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}\n            {%- endif %}\n        {%- endif %}\n        {%- if true %}\n            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}\n        {%- endif %}\n        {%- if message.tool_calls %}\n            {%- for tool_call in message.tool_calls %}\n                {%- if (loop.first and content) or (not loop.first) %}\n                    {{- '\\n' }}\n                {%- endif %}\n                {%- if tool_call.function %}\n                    {%- set tool_call = tool_call.function %}\n                {%- endif %}\n                {{- '<tool_call>\\n{\"name\": \"' }}\n                {{- tool_call.name }}\n                {{- '\", \"arguments\": ' }}\n                {%- if tool_call.arguments is string %}\n                    {{- tool_call.arguments }}\n                {%- else %}\n                    {{- tool_call.arguments | tojson }}\n                {%- endif %}\n                {{- '}\\n</tool_call>' }}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}\n        {%- if loop.first or (messages[loop.index0 - 1].role != \"tool\") %}\n            {{- '<|im_start|>user' }}\n        {%- endif %}\n        {{- '\\n<tool_response>\\n' }}\n        {{- content }}\n        {{- '\\n</tool_response>' }}\n        {%- if loop.last or (messages[loop.index0 + 1].role != \"tool\") %}\n            {{- '<|im_end|>\\n' }}\n        {%- endif %}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if open_thinking is defined and open_thinking is true %}\n        {{- '<think>\\n' }}\n    {%- else %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- endif %}\n{%- endif %}",
        "tokenizer_class": "PreTrainedTokenizerFast"
    }

    with open(os.path.join(tokenizer_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=4)
    print("Tokenizer training completed.")

def eval_tokenizer(tokenizer_dir):
    """
    评测刚训练好的分词器质量，主要看四个指标：

        1) Chat 模板渲染是否正确：调用 apply_chat_template 把多轮对话拼成模型输入格式。
        2) 编解码往返一致性：encode -> decode 后能否还原原始字符串（decoder 一致性）。
        3) 压缩率 (Chars/Tokens)：字符数 / token 数，数值越大越好，反映词表贴合语料的程度。
           - 用中文、英文、混合三种样本对比，能看出词表在不同语言上的效率差异。
        4) 流式解码测试：模拟推理时"逐 token 输出"的场景，用字节缓冲避免半个 UTF-8 字符导致乱码（\ufffd）。

    参数:
        tokenizer_dir (str): 训练脚本刚写出去的目录，含 tokenizer.json + tokenizer_config.json。

    输出:
        无返回值。所有结果直接 print 到控制台，便于人工判断分词器是否可用。

    读代码要点:
        - `\ufffd` 是 UTF-8 解码失败时的替代字符（"�"），出现意味着当前字节流还不完整，需要继续累积。
        - 压缩率对小词表尤其重要：MiniMind 词表只有 6400，中文压缩率通常 1.5~2.0，英文能到 3.0+。
    """
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    messages = [
        {"role": "system", "content": "你是一个优秀的聊天机器人，总是给我正确的回应！"},
        {"role": "user", "content": '你来自哪里？'},
        {"role": "assistant", "content": '我来自月球'},
        {"role": "user", "content": '你到底来自哪里？'},
        {"role": "assistant", "content": '我来自地球'}
    ]
    new_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False
    )
    print('-'*100)
    print(new_prompt)
    print('-'*100)
    print('tokenizer词表长度：', len(tokenizer))
    model_inputs = tokenizer(new_prompt)
    print('encoder长度：', len(model_inputs['input_ids']))
    response = tokenizer.decode(model_inputs['input_ids'], skip_special_tokens=False)
    print('decoder一致性：', response == new_prompt, "\n")
    print('-'*100)
    print('压缩率测试（Chars/Tokens）：')
    test_texts = [
        # 中文样本 (约200字)
        "人工智能是计算机科学的一个分支，它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器，该领域的研究包括机器人、语言识别、图像识别、自然语言处理和专家系统等。人工智能从诞生以来，理论和技术日益成熟，应用领域也不断扩大，可以设想，未来人工智能带来的科技产品，将会是人类智慧的“容器”。人工智能可以对人的意识、思维的信息过程的模拟。人工智能不是人的智能，但能像人那样思考、也可能超过人的智能。",
        "星际航行是指在星系内甚至星系间的空间中进行的航行。由于宇宙空间极其广阔，传统的化学火箭动力在恒星间航行时显得力不从心。科学家们提出了多种方案，包括离子推进器、核热火箭、甚至是利用反物质作为能源的设想。此外，曲率驱动和虫洞旅行等科幻概念也在理论物理研究中被反复探讨。尽管目前人类的足迹仅限于月球，但随着核聚变技术和材料科学的突破，前往火星乃至更遥远的太阳系边缘将成为可能。",
        # 英文样本 (约200词/字符)
        "Large language models (LLMs) are a type of artificial intelligence (AI) trained on vast amounts of text data to understand and generate human-like language. These models use deep learning techniques, specifically transformers, to process and predict the next word in a sequence. LLMs like GPT-4, Llama, and Claude have demonstrated remarkable capabilities in coding, translation, and creative writing. However, they also face challenges such as hallucinations, where the model generates factually incorrect information, and the need for significant computational resources.",
        "The development of sustainable energy is crucial for the future of our planet. As climate change continues to impact global weather patterns, transitioning from fossil fuels to renewable sources like solar, wind, and hydroelectric power has become an urgent priority. Innovations in battery storage technology and smart grid management are essential to ensure a reliable energy supply. International cooperation and policy frameworks are also necessary to drive the global shift towards a greener economy and reduce carbon emissions.",
        # 混合样本
        "Python 是一种高级编程语言，以其简洁的语法和强大的生态系统而闻名。It is widely used in data science, machine learning, and web development. 开发者可以利用 NumPy, Pandas, and PyTorch 等库快速构建复杂的应用。学习 Python 的过程非常愉快，因为它的代码读起来就像英语一样。Whether you are a beginner or an expert, Python offers something for everyone.",
    ]
    
    total_compression = 0
    for i, text in enumerate(test_texts):
        encoded = tokenizer.encode(text)
        token_count = len(encoded)
        char_count = len(text)
        compression_ratio = char_count / token_count
        total_compression += compression_ratio
        print(f"样本 {i+1} | 字符数: {char_count:4} | Tokens: {token_count:3} | 压缩率: {compression_ratio:.2f}")
    
    print(f"平均压缩率: {total_compression / len(test_texts):.2f}")
    print('-'*100)
    print('流式解码（字节缓冲）测试：')
    input_ids = model_inputs['input_ids']
    token_cache = []
    for tid in input_ids:
        token_cache.append(tid)
        current_decode = tokenizer.decode(token_cache)
        if current_decode and '\ufffd' not in current_decode:
            display_ids = token_cache[0] if len(token_cache) == 1 else token_cache
            raw_tokens = [tokenizer.convert_ids_to_tokens(int(t)) for t in (token_cache if isinstance(token_cache, list) else [token_cache])]
            print(f'Token ID: {str(display_ids):15} -> Raw: {str(raw_tokens):20} -> Decode Str: {current_decode}')
            token_cache = []

if __name__ == '__main__':
    train_tokenizer(DATA_PATH, TOKENIZER_DIR, VOCAB_SIZE)
    eval_tokenizer(TOKENIZER_DIR)
