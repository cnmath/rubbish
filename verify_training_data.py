import pickle
import torch
import numpy as np

# 加载训练数据
with open('data_input.pkl', 'rb') as f:
    train_data = pickle.load(f)

print("=" * 60)
print("训练数据验证")
print("=" * 60)
print(f"总样本数: {len(train_data)}")
print(f"第一个样本: {train_data[0]}")

# 检查数据格式
all_valid = True
for i, (label, text) in enumerate(train_data[:100]):
    if not isinstance(label, int) or label not in [0, 1]:
        print(f"错误: 样本{i}标签格式错误: {label}")
        all_valid = False
    if not isinstance(text, str) or len(text.strip()) < 3:
        print(f"警告: 样本{i}文本太短: {text[:50]}")
        
print(f"\n数据格式检查: {'通过' if all_valid else '失败'}")

# 检查文本长度分布
text_lengths = [len(text.split()) for _, text in train_data]
print(f"\n文本长度统计:")
print(f"  最小长度: {min(text_lengths)}")
print(f"  最大长度: {max(text_lengths)}")
print(f"  平均长度: {np.mean(text_lengths):.1f}")

# 检查标签分布
spam = sum(1 for label, _ in train_data if label == 0)
normal = len(train_data) - spam
print(f"\n标签分布:")
print(f"  垃圾邮件(0): {spam}")
print(f"  正常邮件(1): {normal}")