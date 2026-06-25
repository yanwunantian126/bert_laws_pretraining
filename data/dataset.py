import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import random
from torch.utils.data import Dataset, DataLoader

import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from data.data_paths import train_txt_path, val_txt_path, test_txt_path
from transformers import BertTokenizerFast
from data.vocab import vocab

from transformers import BertTokenizerFast #, BertModel

data_type_to_path = {
    "train": train_txt_path,
    "val": val_txt_path,
    "test": test_txt_path,
}

def load_data(data_type: str):
    data_path = data_type_to_path[data_type]
    print(f"loading data from {data_path}")
    with open(data_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    return list(lines)

def get_tokenizer():
    folder_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "bert_base_chinese")
    tokenizer = BertTokenizerFast.from_pretrained(pretrained_model_name_or_path=str(folder_path), local_files_only=True)
    return tokenizer

class LawDataset(Dataset):
    def __init__(self, data_type: str, max_len=200, pad_idx=0, 
                 masked_rate=0.15, masked_token_rate=0.8, masked_token_unchanged_rate=0.5):
        """
        初始化数据集
        :param data_type: 输入数据类型（如train、val、test等）
        :param max_len: 可选的最大长度参数
        """
        self.data_type = data_type
        self.max_len = max_len

        self.lines = load_data(data_type)

        self.PAD_IDX = pad_idx
        self.SEP_IDX = vocab.get_idx("[SEP]")
        self.CLS_IDX = vocab.get_idx("[CLS]")
        self.MASK_IDX = vocab.get_idx("[MASK]")

        self.sep_tensor = torch.tensor([self.SEP_IDX])

        self.tokenizer = get_tokenizer()

        self.masked_rate = masked_rate
        self.masked_token_rate = masked_token_rate
        self.masked_token_unchanged_rate = masked_token_unchanged_rate

        print(f"{self.data_type} dataset, {len(self.lines)} Samples")

    def __len__(self):
        """
        返回数据集的总样本数
        DataLoader 依赖此方法来确定迭代次数和批次划分
        """
        return len(self.lines)

    def __getitem__(self, idx):
        """
        根据索引获取单个样本
        :param idx: 样本索引
        :return: (样本数据, 标签) 的元组
        """
        # 1. 获取单个样本和标签
        sample = self.lines[idx]
        t1, t2 = sample.split("。")[:2]

        if random.random() > 0.5:
            # 正样本，每一行已经包含两个句子，is_next为1
            is_next = 1
        else:
            # 负样本，需要随机选择一个句子作为下一个句子
            random_next_idx = random.randint(0, len(self.lines) - 1)
            next_sample = self.lines[random_next_idx]
            next_t1, next_t2 = next_sample.split("。")[:2]
            is_next = 0 if t2 != next_t2 else 1
            t2 = next_t2

        t1 = t1[:self.max_len]
        t2 = t2[:self.max_len]

        # 分词
        t1_ids = self.tokenizer(t1, return_tensors="pt")["input_ids"][0]        # 第一个元素为[CLS]，最后一个为[SEP]
        t2_ids = self.tokenizer(t2, return_tensors="pt")["input_ids"][0][1:]    # 去掉cls_token
        # print(t1_ids)
        # print(t2_ids)

        ids = torch.cat([t1_ids, t2_ids], dim=0)[:self.max_len]
        segment_label = torch.cat([torch.zeros_like(t1_ids), torch.ones_like(t2_ids)], dim=0)[:self.max_len]
        masked_inputs, masked_labels = self.mask_sample(ids)
        return masked_inputs, masked_labels, segment_label, torch.tensor(is_next, dtype=torch.long)

    def get_mask_positions(self, token_idxs):
        # [cls]和[sep]不能被mask
        can_mask = (token_idxs != self.CLS_IDX) & (token_idxs != self.SEP_IDX)
        return torch.nonzero(can_mask).squeeze().tolist()    # 返回可以被mask的位置


    def mask_sample(self, token_idxs):
        # print("")
        # print(token_idxs)
        # print(f"token length: {token_idxs.size()}")
        # 先获取可以被mask的位置
        candidate_mask_positions = self.get_mask_positions(token_idxs)
        random.shuffle(candidate_mask_positions)

        pos_to_label = {}
        for pos in candidate_mask_positions:
            if random.random() < self.masked_rate:              # 0.15的概率mask该token
                # print("")
                # print(f"mask pos: {pos}, token: {token_idxs[pos]}")
                pos_to_label[pos] = token_idxs[pos].item()
                # print(f"pos to label: {pos_to_label}")
                if random.random() < self.masked_token_rate:    # 0.8的概率mask该token
                    token_idxs[pos] = self.MASK_IDX
                elif random.random() < self.masked_token_unchanged_rate:
                    # 0.1的概率随机选择一个token
                    token_idxs[pos] = random.randint(0, self.tokenizer.vocab_size - 1)
                else:    # 0.1的概率保持token不变
                    pass

        # labels = [self.PAD_IDX] * len(token_idxs)
        labels = torch.full((len(token_idxs),), self.PAD_IDX, dtype=torch.long)
        for pos, label in pos_to_label.items():
            labels[pos] = label

        return token_idxs, labels # torch.tensor(labels, dtype=torch.long)



def collate_fn(batch):
    """
    批量处理函数，用于将样本打包为张量
    :param batch: 包含样本数据的元组列表
    :return: 打包后的张量元组
    """
    def get_padded_sample(data, max_len):
        t = torch.zeros((len(data), max_len), dtype=data[0].dtype)
        for i, sample in enumerate(data):
            t[i, :len(sample)] = sample
        return t
    masked_inputs, masked_labels, segment_labels, is_nexts = zip(*batch)
    max_len = max(len(sample) for sample in masked_inputs)
    # print(max_len)
    # print(masked_inputs)
    masked_inputs = get_padded_sample(masked_inputs, max_len)
    masked_labels = get_padded_sample(masked_labels, max_len)
    segment_labels = get_padded_sample(segment_labels, max_len)
    # masked_inputs = torch.stack(masked_inputs, dim=0)
    # masked_labels = torch.stack(masked_labels, dim=0)
    # segment_labels = torch.stack(segment_labels, dim=0)
    is_nexts = torch.stack(is_nexts, dim=0)

    padding_mask = masked_inputs == 0
    return masked_inputs, masked_labels, segment_labels, is_nexts, padding_mask

def get_dataloader(data_type: str, batch_size: int, shuffle: bool = True):
    """
    获取数据加载器
    :param data_type: 输入数据类型（如train、val、test等）
    :param batch_size: 每个批次的样本数
    :param shuffle: 是否随机打乱数据
    :return: 数据加载器对象
    """
    dataset = LawDataset(data_type)
    dataloader = DataLoader(dataset, 
                                 batch_size=batch_size, 
                                 num_workers=2,
                                 shuffle=shuffle, 
                                 collate_fn=collate_fn,
                                 pin_memory=True,
                                 persistent_workers=True,  # 保持worker进程存活（PyTorch 1.7+）
                                 prefetch_factor=2)        # 预取2个batch)
    return dataloader

def test_sample():
    dataset = LawDataset("val")
    tokenizer = get_tokenizer()
    print("101: ", tokenizer.decode([101]))
    print("102: ", tokenizer.decode([102]))
    print("103: ", tokenizer.decode([103]))

    for i in range(5):
        print("")
        idx = random.randint(0, len(dataset) - 1)
        masked_inputs, masked_labels, segment_labels, is_next = dataset[idx]

        decoded = tokenizer.decode(masked_inputs) #.tolist())
        print("masked:", decoded)
        decoded_labels = tokenizer.decode(masked_labels) #.tolist())
        print("labels:", decoded_labels)

        orig_sentence = ""
        for i, (input_idx, label) in enumerate(zip(masked_inputs, masked_labels)):
            if label != dataset.PAD_IDX:
                true_char = tokenizer.decode([label]) #[0]
                orig_sentence += f" [{true_char}] "
            else:
                orig_sentence += tokenizer.decode([input_idx]) #[0]
        print("orig_sentence")
        print(orig_sentence)

if __name__ == "__main__":
    test_sample()
    import sys
    sys.exit(0)

    dataloader = get_dataloader("val", batch_size=16)
    for batch in dataloader:
        print(batch)
        print(batch[0].shape)
        break