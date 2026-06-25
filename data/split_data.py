import os
import random
import json
from data.data_paths import cleaned_json_path, train_txt_path, val_txt_path, test_txt_path

"""
将数据划分成训练集、测试集、验证集，并保存到split文件夹
每个文件的每一行都是一个样本，包含两句话，第一句是法律条文，第二句是法律标题
"""



def split(data):
    # 将所有的法律条文混合到一起，拆分为训练集、验证集、测试集

    all_sentences = []
    for law in data:
        title, sentences = law["title"], law["sentences"]
        sentences = [s for s in sentences if len(s) >= 20]          # 去除过短的句子
        # 每一条数据为：一条法律条文 + 该法律的标题。可以在nsp任务中判断它们是否匹配
        new_sentences = [s + title + "。" for s in sentences]
        all_sentences.extend(new_sentences)

    random.shuffle(all_sentences)
    # 训练集、验证集、测试集样本数量比例为8:1:1
    num_train = int(len(all_sentences) * 0.8)
    num_val = int(len(all_sentences) * 0.1)
    num_test = len(all_sentences) - num_train - num_val
    train_sentences = all_sentences[:num_train]
    val_sentences = all_sentences[num_train:num_train+num_val]
    test_sentences = all_sentences[num_train+num_val:]

    with open(train_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(train_sentences))
    with open(val_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(val_sentences))
    with open(test_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(test_sentences))

def split_by_law(data):
    # 打乱法律顺序
    random.shuffle(data)
    # 按法律来拆分
    num_train = int(len(data) * 0.8)
    num_val = int(len(data) * 0.1)
    num_test = len(data) - num_train - num_val
    train_laws = data[:num_train]
    val_laws = data[num_train:num_train+num_val]
    test_laws = data[num_train+num_val:]
    for laws, txt_path in zip([train_laws, val_laws, test_laws], [train_txt_path, val_txt_path, test_txt_path]):
        all_sentences = []
        for law in laws:
            title, sentences = law["title"], law["sentences"]
            sentences = [s for s in sentences if len(s) >= 20]          # 去除过短的句子
            # 每一条数据为：一条法律条文 + 该法律的标题。可以在nsp任务中判断它们是否匹配
            new_sentences = [s + title + "。" for s in sentences]
            all_sentences.extend(new_sentences)

        random.shuffle(all_sentences)
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(all_sentences))

if __name__ == "__main__":
    with open(cleaned_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if train_txt_path.find("split_by_law") != -1:
        split_by_law(data)
    else:
        split(data)