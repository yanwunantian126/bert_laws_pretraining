import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn as nn
from torch.nn.init import normal_


class BertEmbedding(nn.Module):
    def __init__(self, max_len=200, embed_dim=768, vocab_size=21128, dropout_rate=0.1):
        """
        初始化网络层和参数
        :param input_dim: 输入特征的维度
        :param hidden_dim: 隐藏层的维度
        :param output_dim: 输出特征的维度
        :param dropout_rate: Dropout 概率
        """
        # 必须调用父类的初始化方法
        super(BertEmbedding, self).__init__()
        
        # self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        # self.position_embedding = nn.Embedding(max_len, embed_dim)
        # self.segment_embedding = nn.Embedding(2, embed_dim)
        self.token_embedding = nn.Parameter(torch.empty(vocab_size, embed_dim))
        self.position_embedding = nn.Parameter(torch.empty(max_len, embed_dim))
        self.segment_embedding = nn.Parameter(torch.empty(2, embed_dim))

        # BERT 标配的 LayerNorm 和 Dropout
        self.LayerNorm = nn.LayerNorm(embed_dim, eps=1e-12)
        self.dropout = nn.Dropout(p=dropout_rate)

        self._init_weights()
        

    def forward(self, x, segment_labels):
        """
        定义前向传播逻辑
        :param x: 输入张量，形状为 (batch_size, seq_len)，包含 token 的 ID
        :param segment_labels: 句子片段标签，形状为 (batch_size, seq_len)，值为 0 或 1
        :return: 输出张量，形状为 (batch_size, seq_len, embed_dim)
        """

        token_embeddings = self.token_embedding[x]# (batch_size, seq_len, embed_dim)

        idx = torch.arange(x.size(1), dtype=torch.long, device=x.device)
        position_embeddings = self.position_embedding[idx]    # (seq_len, embed_dim)
        # 广播机制会自动将 shape 扩展为 (batch_size, seq_len, embed_dim)
        # 在 PyTorch 中，当两个形状不同的张量进行加减运算时，会自动触发广播机制。
        # PyTorch 会从右向左对齐维度，发现 position_embeds 缺少了最左侧的 Batch 维度，
        # 于是会自动在内存中将其复制（扩展） 32 次，使其在逻辑上变成 (32, 50, 768)，然后完美地进行逐元素相加。

        segment_embeddings = self.segment_embedding[segment_labels]

        embeddings = self.dropout(self.LayerNorm(token_embeddings + position_embeddings + segment_embeddings))
        return embeddings

    def _init_weights(self):
        normal_(self.token_embedding, mean=0.0, std=0.02)
        normal_(self.position_embedding, mean=0.0, std=0.02)
        normal_(self.segment_embedding, mean=0.0, std=0.02)

if __name__ == '__main__':
    embedding = BertEmbedding()
    print(embedding)

    x = torch.randint(0, 21128, (32, 25))
    segment_labels = torch.zeros((32, 25), dtype=torch.long)

    embeddings = embedding(x, segment_labels)