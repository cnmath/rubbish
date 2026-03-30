import pickle
import torch

# 加载训练好的模型
model_data = torch.load('trained_spam_filter_model.pth', map_location='cpu')

# 检查训练历史
if 'training_history' in model_data:
    history = model_data['training_history']
    print("训练历史:")
    for epoch in history[-5:]:  # 最后5个epoch
        print(f"  Epoch {epoch['epoch']}: train_acc={epoch['train_acc']:.4f}, val_acc={epoch['val_acc']:.4f}")
else:
    print("没有找到训练历史")

# 检查模型权重
print("\n模型权重统计:")
state_dict = model_data['model_state_dict']
for name, param in state_dict.items():
    if 'classifier' in name and 'weight' in name:
        print(f"  {name}: mean={param.mean():.4f}, std={param.std():.4f}")

# 检查配置
print(f"\n模型配置: {model_data['config']}")