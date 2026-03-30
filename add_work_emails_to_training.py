# add_work_emails_to_training.py
import pickle
import random

# 加载原始训练数据
with open('data_input.pkl', 'rb') as f:
    train_data = pickle.load(f)

print(f"原始训练数据: {len(train_data)} 条")

# 工作邮件模板
work_emails = [
    [1, "明天上午十点会议室开会讨论项目进度请准时参加"],
    [1, "关于本周技术分享会的通知请大家准时参加学习交流"],
    [1, "团队建设活动报名通知，请感兴趣的同学回复确认"],
    [1, "各位同事，本周五下午2点在会议室A召开项目进度会议"],
    [1, "关于年终总结报告的提交通知，请各部门于12月20日前完成"],
    [1, "技术分享会通知：明天下午3点，主题是深度学习"],
    [1, "人力资源部通知：新员工入职培训，请相关同事做好准备"],
    [1, "财务部提醒：本月报销截止日期为25日，请及时提交"],
    [1, "项目进度汇报请及时提交文档"],
    [1, "工作安排任务分配通知明天开会"],
    [1, "周五下午部门会议重要通知"],
    [1, "学习资料分享请大家查阅"],
    [1, "技术培训会议安排本周三下午"],
    [1, "团队例会通知会议室301"],
    [1, "项目截止时间提醒提交"],
]

# 添加工作邮件（每条重复3次增加权重）
for _ in range(3):
    for email in work_emails:
        train_data.append(email)

# 添加一些变体
variations = [
    [1, "明天{time}在{place}召开{meeting}会议"],
    [1, "关于{theme}的{activity}通知"],
]

times = ["上午9点", "下午2点", "本周五", "下周一"]
places = ["会议室A", "会议室B", "线上会议"]
meetings = ["项目进度", "技术评审", "需求讨论"]
themes = ["技术分享", "项目评审", "年度总结"]
activities = ["培训", "交流会", "研讨会"]

for _ in range(50):
    for template in variations:
        text = template.format(
            time=random.choice(times),
            place=random.choice(places),
            meeting=random.choice(meetings),
            theme=random.choice(themes),
            activity=random.choice(activities)
        )
        train_data.append([1, text])

print(f"增强后训练数据: {len(train_data)} 条")
print(f"正常邮件: {sum(1 for d in train_data if d[0]==1)}")
print(f"垃圾邮件: {sum(1 for d in train_data if d[0]==0)}")

# 保存增强数据
with open('data_input_work.pkl', 'wb') as f:
    pickle.dump(train_data, f)
print("增强数据已保存: data_input_work.pkl")