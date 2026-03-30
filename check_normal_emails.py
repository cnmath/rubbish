# check_normal_emails.py
import pickle
import random

with open('data_input.pkl', 'rb') as f:
    data = pickle.load(f)

normal = [d for d in data if d[0] == 1]
print(f"正常邮件总数: {len(normal)}")

print("\n随机抽取10条正常邮件:")
for i, (label, text) in enumerate(random.sample(normal, min(10, len(normal)))):
    print(f"{i+1}. {text[:100]}...")