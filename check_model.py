import pickle
import torch
import numpy as np

# 加载模型
model_data = torch.load('trained_spam_filter_model.pth', map_location='cpu', weights_only=False)

print("=" * 60)
print("模型检查")
print("=" * 60)

# 检查配置
print(f"配置: {model_data.get('config', '无配置')}")

# 检查训练历史
if 'training_history' in model_data:
    history = model_data['training_history']
    print(f"\n训练历史 (最后5轮):")
    for epoch in history[-5:]:
        print(f"  Epoch {epoch['epoch']}: train_acc={epoch['train_acc']:.4f}, val_acc={epoch['val_acc']:.4f}")
else:
    print("没有训练历史")

# 检查模型权重
state_dict = model_data['model_state_dict']
print(f"\n模型权重统计:")
for name, param in list(state_dict.items())[:10]:
    print(f"  {name}: shape={param.shape}, mean={param.mean():.4f}, std={param.std():.4f}")

# 检查分类器最后一层的权重
if 'classifier.8.weight' in state_dict:
    print(f"\n分类器最后一层权重: {state_dict['classifier.8.weight'].mean():.4f}")
    print(f"分类器最后一层偏置: {state_dict['classifier.8.bias']}")

# 检查词汇表
vocab = model_data.get('vocabulary', [])
print(f"\n词汇表大小: {len(vocab)}")
print(f"词汇表示例: {list(vocab[:10])}")