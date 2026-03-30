import pickle
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
import re

# 导入模型类（从训练脚本复制）
from emailTrain import AdvancedMultiGranularGNNTopicModel, AdvancedGraphEnhancedSpamFilter

print("=" * 60)
print("直接测试模型")
print("=" * 60)

# 加载模型
print("\n1. 加载模型...")
model_data = torch.load('trained_spam_filter_model.pth', map_location='cpu', weights_only=False)

# 创建过滤器并恢复状态
filter = AdvancedGraphEnhancedSpamFilter(
    vocab_size=1000,
    num_topics=6,
    hidden_dim=64,
    max_seq_length=100
)

filter.vocabulary = model_data['vocabulary']
filter.word_to_idx = model_data['word_to_idx']
filter.graph_features = model_data['graph_features']
filter.model = AdvancedMultiGranularGNNTopicModel(
    vocab_size=len(filter.vocabulary),
    num_topics=6,
    hidden_dim=64,
    gnn_layers=2,
    dropout=0.5
)
filter.model.load_state_dict(model_data['model_state_dict'])
filter.model.eval()

print(f"词汇表大小: {len(filter.vocabulary)}")
print(f"图特征形状: {filter.graph_features.shape if filter.graph_features is not None else 'None'}")

# 测试文本转索引
print("\n2. 测试文本转索引...")
test_text = "免费赢取百万奖金"
print(f"测试文本: {test_text}")

# 分词
words = test_text.split()
print(f"分词: {words}")

# 转换索引
indices = []
for word in words:
    if word in filter.word_to_idx:
        indices.append(filter.word_to_idx[word])
        print(f"  '{word}' -> {filter.word_to_idx[word]}")
    else:
        print(f"  '{word}' 不在词汇表中")

print(f"索引: {indices}")

# 测试预测
print("\n3. 测试预测...")
test_entry = [[0, test_text]]
predictions, confidences, topic_dists = filter.predict(test_entry)

print(f"预测: {predictions[0]} (0=垃圾邮件, 1=正常邮件)")
print(f"置信度: {confidences[0]:.4f}")
print(f"主题分布: {topic_dists[0]}")

# 测试更多样本
print("\n4. 测试多个样本...")
test_samples = [
    "免费赢取百万奖金",
    "明天开会讨论项目进度",
    "您的银行账户异常请验证密码",
    "技术分享会通知",
    "赚钱高收益投资理财",
]

for text in test_samples:
    test_entry = [[0, text]]
    pred, conf, _ = filter.predict(test_entry)
    print(f"  {text[:30]:30s} -> {'垃圾邮件' if pred[0]==0 else '正常邮件'} (置信度: {conf[0]:.3f})")