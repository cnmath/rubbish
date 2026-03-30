import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')

from emailTrain import AdvancedGraphEnhancedSpamFilter

def verify_data(train_data):
    """验证数据格式"""
    valid_data = []
    for label, text in train_data:
        if isinstance(label, int) and label in [0, 1] and isinstance(text, str) and len(text.strip()) >= 3:
            valid_data.append([label, text])
    print(f"有效数据: {len(valid_data)} / {len(train_data)}")
    return valid_data

def train_fixed_model():
    """修复后的训练函数"""
    print("=" * 60)
    print("开始修复训练...")
    print("=" * 60)
    
    # 加载训练数据
    with open('data_input.pkl', 'rb') as f:
        train_data = pickle.load(f)
    
    print(f"原始训练数据: {len(train_data)} 条")
    
    # 验证并清理数据
    train_data = verify_data(train_data)
    
    # 统计标签
    labels = [label for label, _ in train_data]
    spam_count = sum(1 for l in labels if l == 0)
    normal_count = sum(1 for l in labels if l == 1)
    print(f"垃圾邮件: {spam_count}, 正常邮件: {normal_count}")
    
    if spam_count == 0 or normal_count == 0:
        print("错误: 数据不平衡严重，请检查数据源")
        return
    
    # 初始化过滤器 - 使用更保守的参数
    spam_filter = AdvancedGraphEnhancedSpamFilter(
        vocab_size=1000,      # 减小词汇表
        num_topics=6,         # 减少主题数
        hidden_dim=64,        # 减小隐藏层
        learning_rate=0.0005, # 降低学习率
        max_seq_length=100    # 减小序列长度
    )
    
    # 准备数据
    train_entries = [[label, text] for label, text in train_data]
    
    # 提取标签
    _, train_labels = spam_filter.extract_labels(train_entries)
    
    # 训练 - 减少epoch，增加验证集
    spam_filter.fit(
        train_entries=train_entries,
        train_labels=train_labels,
        epochs=10,            # 减少训练轮次
        batch_size=64,        # 增大batch size
        validation_split=0.25 # 增大验证集比例
    )
    
    # 保存模型
    spam_filter.save_model('trained_spam_filter_fixed.pth')
    print("\n修复模型已保存!")
    
    return spam_filter

def quick_test():
    """快速测试模型"""
    print("\n" + "=" * 60)
    print("快速测试")
    print("=" * 60)
    
    # 加载修复后的模型
    from emailTrain import AdvancedGraphEnhancedSpamFilter
    from evaluate_model import SpamFilterEvaluator
    
    evaluator = SpamFilterEvaluator()
    
    try:
        evaluator.load_model('trained_spam_filter_fixed.pth')
    except:
        print("模型加载失败，请先训练")
        return
    
    # 测试用例
    test_cases = [
        ("免费赢取百万奖金立即点击领取", 0),
        ("明天开会讨论项目进度", 1),
        ("您的银行账户异常请验证密码", 0),
        ("技术分享会通知请大家参加", 1),
    ]
    
    print("\n测试结果:")
    for text, expected in test_cases:
        predictions, confidences, _ = evaluator.predict([[0, text]])
        pred = predictions[0]
        conf = confidences[0]
        status = "✅" if pred == expected else "❌"
        print(f"{status} 预测={pred} 期望={expected} 置信度={conf:.3f} 文本={text[:40]}...")

if __name__ == "__main__":
    # 先验证数据
    with open('data_input.pkl', 'rb') as f:
        data = pickle.load(f)
    print("数据样本示例:")
    for i in range(3):
        print(f"  {data[i]}")
    
    # 训练
    train_fixed_model()
    
    # 快速测试
    quick_test()