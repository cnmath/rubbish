import pickle

# 检查训练数据
with open('data_input.pkl', 'rb') as f:
    train_data = pickle.load(f)

print("训练数据统计:")
spam = sum(1 for d in train_data if d[0] == 0)
normal = sum(1 for d in train_data if d[0] == 1)
print(f"  垃圾邮件: {spam}")
print(f"  正常邮件: {normal}")
print(f"  总计: {len(train_data)}")
print(f"  垃圾邮件比例: {spam/len(train_data)*100:.2f}%")

print("\n训练数据示例 (前5个):")
for i, (label, text) in enumerate(train_data[:5]):
    print(f"  {i+1}. 标签={label}, 文本={text[:80]}...")

# 检查测试数据
print("\n" + "=" * 60)
with open('data_test.pkl', 'rb') as f:
    test_data = pickle.load(f)

print("测试数据统计:")
spam = sum(1 for d in test_data if d[0] == 0)
normal = sum(1 for d in test_data if d[0] == 1)
print(f"  垃圾邮件: {spam}")
print(f"  正常邮件: {normal}")
print(f"  总计: {len(test_data)}")

print("\n测试数据示例 (前3个):")
for i, (label, text) in enumerate(test_data[:3]):
    print(f"  {i+1}. 标签={label}, 文本={text[:80]}...")