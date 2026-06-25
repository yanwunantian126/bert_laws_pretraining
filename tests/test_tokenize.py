import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from transformers import BertTokenizerFast, BertModel

folder_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "bert_base_chinese")
tokenizer = BertTokenizerFast.from_pretrained(pretrained_model_name_or_path=str(folder_path), local_files_only=True)
inputs = tokenizer("你好，世界！北京欢迎你", return_tensors="pt")
print(inputs)
print(inputs["input_ids"].size())    # torch.Size([1, 13])

# 拼接两个句子。却掉第二个句子的cls_token
ids = torch.cat([inputs["input_ids"], inputs["input_ids"][:, 1:]], dim=1)
print(ids)
print(ids.size())    # torch.Size([1, 25])

# 将inputs转换成文字
decoded = tokenizer.decode(inputs["input_ids"]) #.tolist())
print(decoded)

print(tokenizer.vocab_size)