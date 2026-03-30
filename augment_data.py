
# augment_data.py
import pickle
import random
import re

def augment_text(text, label):
    """数据增强"""
    augmented = [text]
    
    if label == 1:  # 正常邮件增强
        # 添加不同的日期格式
        dates = ["明天", "后天", "本周五", "下周一", "今天下午", "明天上午"]
        for date in dates:
            if date not in text:
                augmented.append(text + f" {date}")
        
        # 添加不同的地点
        places = ["会议室A", "会议室B", "线上会议", "培训室", "报告厅"]
        for place in places:
            if place not in text:
                augmented.append(text + f" {place}")
        
        # 添加不同的项目名称
        projects = ["AI项目", "大数据平台", "移动端开发", "云服务项目"]
        for project in projects:
            if project not in text:
                augmented.append(text + f" {project}")
    
    elif label == 0:  # 垃圾邮件增强
        # 添加不同的金额
        amounts = ["万元", "千元", "百元", "现金大奖", "丰厚礼品"]
        for amount in amounts:
            if amount not in text:
                augmented.append(text + f" {amount}")
        
        # 添加不同的链接文字
        links = ["点击这里", "立即领取", "马上注册", "查看详情"]
        for link in links:
            if link not in text:
                augmented.append(text + f" {link}")
    
    return augmented

# 加载原始数据
with open('data_input.pkl', 'rb') as f:
    data = pickle.load(f)

print(f"原始数据: {len(data)} 条")

# 数据增强
augmented_data = []
for label, text in data:
    # 原始数据
    augmented_data.append([label, text])
    # 增强数据
    aug_texts = augment_text(text, label)
    for aug_text in aug_texts[1:]:  # 跳过原始文本
        augmented_data.append([label, aug_text])

print(f"增强后数据: {len(augmented_data)} 条")

# 统计增强后的分布
spam = sum(1 for d in augmented_data if d[0] == 0)
normal = sum(1 for d in augmented_data if d[0] == 1)
print(f"增强后: 垃圾邮件={spam}, 正常邮件={normal}")

# 保存增强后的数据
with open('data_input_augmented.pkl', 'wb') as f:
    pickle.dump(augmented_data, f)

print("增强数据已保存: data_input_augmented.pkl")