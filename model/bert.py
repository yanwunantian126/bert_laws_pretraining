import torch.nn as nn
from .multi_head_attention import MultiHeadAttention
from .embedding import BertEmbedding

class MLMHead(nn.Module):
    def __init__(self, embed_dim, vocab_size):
        super().__init__()
        self.mlm_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, vocab_size)
        )

        self.criterion = nn.CrossEntropyLoss(ignore_index=0)

    def forward(self, x, labels=None):
        # labels: (batch_size, seq_len)
        x = self.mlm_head(x)    # (batch_size, seq_len, vocab_size)
        if labels is None:
            return x, None
        else:
            # Flatten for CrossEntropyLoss
            batch_size, seq_len, vocab_size = x.size()
            x_flat = x.view(-1, vocab_size)  # (batch_size * seq_len, vocab_size)
            labels_flat = labels.view(-1)     # (batch_size * seq_len,)
            loss = self.criterion(x_flat, labels_flat)
            # loss = self.criterion(x, labels)
            return x, loss

class NSPHead(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.nsp_head = nn.Linear(embed_dim, 2)

        # self.criterion = nn.BCEWithLogitsLoss(reduction="mean", pos_weight=1.0)
        # self.criterion = nn.BCEWithLogitsLoss(reduction="mean")    # 对每个样本的损失取平均值
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x, labels=None):
        x = self.nsp_head(x[:, 0, :])
        if labels is None:
            return x, None
        else:
            loss = self.criterion(x, labels)
            return x, loss

class Bert(nn.Module):
    def __init__(self, num_layers=12, embed_dim=512, num_heads=8, max_len=200, vocab_size=21128, dropout_rate=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate

        self.encode_layers = nn.ModuleList([
            MultiHeadAttention(embed_dim, num_heads, dropout_rate)
            for _ in range(num_layers)
        ])

        self.embedding = BertEmbedding(max_len, embed_dim, vocab_size, dropout_rate)

        self.mlm_head = MLMHead(embed_dim, vocab_size)
        self.nsp_head = NSPHead(embed_dim)

    def forward(self, x, segment_labels=None, mask_labels=None, is_nexts=None, padding_mask=None):
        x = self.embedding(x, segment_labels)
        for layer in self.encode_layers:
            x = layer(x, padding_mask=padding_mask)
        mlm_output, mlm_loss = self.mlm_head(x, mask_labels)
        nsp_output, nsp_loss = self.nsp_head(x, is_nexts)
        loss = mlm_loss + nsp_loss
        return mlm_output, nsp_output, loss, mlm_loss, nsp_loss
