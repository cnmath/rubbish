# analyze_normal_emails.py
import pickle
import random

with open('data_input.pkl', 'rb') as f:
    data = pickle.load(f)

normal = [d for d in data if d[0] == 1]

print(f"正常邮件样本数: {len(normal)}")
print("\n随机抽取10条正常邮件示例:")
for i in range(10):
    text = random.choice(normal)[1]
    print(f"{i+1}. {text[:100]}...")