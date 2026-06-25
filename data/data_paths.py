import os

base_data_folder = os.path.dirname(__file__)
# 原始JSON文件路径
raw_json_path = os.path.join(base_data_folder, "laws.json")
# 清洗后的JSON文件路径
cleaned_json_path = os.path.join(base_data_folder, "laws_cleaned.json")

split_method = "split_by_law"    # 按法律来划分，一部法律的各条文只会划分到训练集、验证集、测试集中的一个

if split_method == "split_by_law":
    split_data_folder = os.path.join(base_data_folder, "split_by_law")
    os.makedirs(split_data_folder, exist_ok=True)
else:
    split_data_folder = os.path.join(base_data_folder, "split")
    os.makedirs(split_data_folder, exist_ok=True)


# 训练集、验证集、测试集文件路径
train_txt_path = os.path.join(split_data_folder, "train.txt")
val_txt_path = os.path.join(split_data_folder, "val.txt")
test_txt_path = os.path.join(split_data_folder, "test.txt")
