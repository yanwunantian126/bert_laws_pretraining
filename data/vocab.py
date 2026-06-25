import os

# 词典工具类
# 用于加载词典，将词转换为索引，将索引转换为词等操作

# [UNK]
# [CLS]
# [SEP]
# [MASK]
# <S>
# <T>
class Vocab:
    def __init__(self, vocab_path: str):
        self.vocab_path = vocab_path
        self.w2i = {}
        self.i2w = []
        with open(self.vocab_path, "r", encoding="utf-8") as f:
            for i, word in enumerate(f.readlines()):
                s = word.strip("\n")
                self.w2i[s] = i
                self.i2w.append(s)

        self.unk_idx = self.w2i["[UNK]"]

    def get_idx(self, token):
        return self.w2i.get(token, self.unk_idx)

    def get_word(self, idx):
        return self.i2w[idx]

    def __len__(self):
        return len(self.i2w)

vocab_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "bert_base_chinese", "vocab.txt")
vocab = Vocab(vocab_path)