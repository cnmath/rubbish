import pickle
import random

# 加载训练数据
with open('data_input.pkl', 'rb') as f:
    train_data = pickle.load(f)

# 从训练数据中抽取100条垃圾邮件和100条正常邮件作为测试集
spam = [d for d in train_data if d[0] == 0]
normal = [d for d in train_data if d[0] == 1]

print(f"训练数据统计:")
print(f"  垃圾邮件: {len(spam)}")
print(f"  正常邮件: {len(normal)}")

# 随机抽取
test_spam = random.sample(spam, min(100, len(spam)))
test_normal = random.sample(normal, min(100, len(normal)))

test_data = test_spam + test_normal
random.shuffle(test_data)

print(f"\n创建平衡测试集:")
print(f"  垃圾邮件: {len(test_spam)}")
print(f"  正常邮件: {len(test_normal)}")
print(f"  总计: {len(test_data)}")

# 保存
with open('data_test_balanced.pkl', 'wb') as f:
    pickle.dump(test_data, f)

print("\n平衡测试集已保存: data_test_balanced.pkl")

# 显示示例
print("\n示例:")
for i in range(5):
    label, text = test_data[i]
    text_preview = text[:80] + "..." if len(text) > 80 else text
    print(f"  {label}: {text_preview}")