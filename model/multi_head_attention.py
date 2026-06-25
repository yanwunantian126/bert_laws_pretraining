import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout_rate=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.d_k = embed_dim // num_heads
        self.dropout_rate = dropout_rate
        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)
        # self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.out = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.LayerNorm = nn.LayerNorm(embed_dim, eps=1e-12)
        self._init_weights()

    def forward(self, x, padding_mask=None):
        """
        定义前向传播逻辑
        :param x: 输入张量，形状为 (batch_size, seq_len, embed_dim)
        :param padding_mask: 可选的填充掩码张量，形状为 (batch_size, seq_len)，0表示正常，1表示掩码
        :return: 输出张量，形状为 (batch_size, seq_len, embed_dim)
        """
        batch_size, seq_len = x.size(0), x.size(1)

        query = self.W_q(x)
        key = self.W_k(x)
        value = self.W_v(x)

        query_heads = query.view(batch_size, seq_len, self.num_heads, self.d_k)   # (batch_size, seq_len, num_heads, d_k)
        key_heads = key.view(batch_size, seq_len, self.num_heads, self.d_k)
        value_heads = value.view(batch_size, seq_len, self.num_heads, self.d_k)

        query_heads = query_heads.transpose(1, 2)    # (batch_size, num_heads, seq_len, d_k)
        key_heads = key_heads.transpose(1, 2)    # (batch_size, num_heads, seq_len, d_k)
        value_heads = value_heads.transpose(1, 2)    # (batch_size, num_heads, seq_len, d_k)

        # 计算注意力权重
        attention_scores = torch.matmul(query_heads, key_heads.transpose(-2, -1)) / (self.d_k ** 0.5)

        if padding_mask is not None:
            # 将 (batch_size, seq_len) 扩展为 (batch_size, 1, 1, seq_len) 以匹配注意力分数矩阵
            # 注意：这里假设 padding_mask 中 1 代表需要被 Mask 掉的 Padding 位置
            mask = padding_mask.unsqueeze(1).unsqueeze(2) 
            attention_scores = attention_scores.masked_fill(mask == 1, float('-inf'))
            # torch.masked_fill_(attention_scores, padding_mask.unsqueeze(-1), float('-inf'))

        """
        对 `attention_probs`（注意力概率/权重）进行 Dropout 的核心好处在于**防止模型过拟合**并**提升泛化能力**。具体来说，这种机制在以下几个关键维度上为模型带来了显著收益：

        ### 1. 打破“共适应（Co-adaptation）”现象
        在深层网络中，某些神经元可能会形成固定的依赖关系，总是协同激活来捕捉特定的模式。
        对注意力概率应用 Dropout，可以随机丢弃部分神经元输出，打破这种固定的依赖关系，迫使每个神经元独立学习有用的特征，从而增强模型参数的冗余性和鲁棒性。

        ### 2. 削弱对特定注意力模式的过度依赖
        注意力机制的本质是计算上下文中词与词之间的关联。如果不加 Dropout，模型在训练时极易“死记硬背”特定的注意力路径（例如，永远只关注相邻的几个词或特定的高频词）。
        通过对注意力权重矩阵进行随机失活，模型被迫不能依赖固定的特征组合进行决策，从而削弱了对个别注意力头或特定位置关系的依赖，增强了非线性变换的鲁棒性。

        ### 3. 实现“隐式模型集成（Implicit Ensemble）”
        每次前向传播时，Dropout 随机丢弃不同的神经元，这相当于在每一个 mini-batch 上训练了一个不同的“稀疏子网络”。
        最终的模型可以被看作是这些海量子网络的集成（类似于 Bagging 或投票机制）。这种集成效果显著降低了模型的方差，提高了整体预测的稳定性。

        ### 4. 小样本场景下的“救命稻草”
        当面对专业领域任务（如医疗文本分类、法律问答）时，标注数据往往极为有限。此时，即使是一个中等规模的 Transformer 模型也极易记住训练数据中的噪声。
        合理配置 Attention Dropout（例如保持 0.1 的比率）成为关键的正则化调节器，能有效抑制噪声信号的放大，防止在小数据集上过拟合。

        ### 💡 工程实践中的权衡
        尽管好处众多，但在实际的工程实践中，Attention Dropout 并非一成不变：
        * **常规配置**：在 BERT 等经典模型中，Attention 层的 Dropout 通常默认设置为 **0.1**。
        * **大规模预训练**：在像 GPT-3 这样的超大规模模型中，由于数据量极其庞大，且模型需要建模长距离依赖，有时会**完全关闭**注意力权重计算的 Dropout（设为 0.0），
        以避免破坏注意力聚焦模式或在长文本中丢失关键位置关联。
        * **敏感性**：实验表明，注意力输出层对 Dropout 比例相对稳健，但 QKV 投影层对高 Dropout 非常敏感（如超过 0.3 会显著降低收敛速度）。

        """
        attention_weights = self.dropout(torch.softmax(attention_scores, dim=-1))    # (batch_size, num_heads, seq_len, seq_len)

        # 计算注意力输出
        attention_output = torch.matmul(attention_weights, value_heads)

        # 合并头
        attention_output = attention_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)

        # 输出层
        output = self.out(attention_output)

        # 【关键3】残差连接 + Dropout + LayerNorm
        # BERT 原始架构 (Post-LN): 先相加，再归一化
        output = x + self.dropout(output)   # x被layernorm处理了，没有直接传递给下一层。所以一般使用pre-layer norm
        output = self.LayerNorm(output)

        return output

    def _init_weights(self) -> None:
        # 对 Q, K, V 的权重矩阵应用截断正态初始化
        nn.init.trunc_normal_(self.W_q.weight, mean=0.0, std=0.02, a=-2.0, b=2.0)
        nn.init.trunc_normal_(self.W_k.weight, mean=0.0, std=0.02, a=-2.0, b=2.0)
        nn.init.trunc_normal_(self.W_v.weight, mean=0.0, std=0.02, a=-2.0, b=2.0)
        nn.init.trunc_normal_(self.out.weight, mean=0.0, std=0.02, a=-2.0, b=2.0)

        # 2. 所有的偏置项 (Biases) 统一初始化为全 0
        nn.init.zeros_(self.W_q.bias)
        nn.init.zeros_(self.W_k.bias)
        nn.init.zeros_(self.W_v.bias)
        nn.init.zeros_(self.out.bias)

