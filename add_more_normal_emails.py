# add_more_normal_emails.py
import pickle
import random
import jieba
from datetime import datetime, timedelta

print("=" * 70)
print("增加更多类型的正常邮件样本")
print("=" * 70)

# 加载现有训练数据
with open('data_input.pkl', 'rb') as f:
    train_data = pickle.load(f)

print(f"原始训练数据: {len(train_data)} 条")
print(f"  垃圾邮件: {sum(1 for d in train_data if d[0]==0)}")
print(f"  正常邮件: {sum(1 for d in train_data if d[0]==1)}")

# ============================================================
# 1. 工作办公类邮件
# ============================================================
work_emails = [
    # 会议类
    ("明天{time}在{place}召开{meeting}会议，请{action}", "会议通知"),
    ("{time}的{meeting}会议改期到{new_time}，请{action}", "会议改期"),
    ("会议纪要已发送，请{action}", "会议纪要"),
    ("关于{project}项目的{meeting}会议，{time}在{place}", "项目会议"),
    
    # 任务类
    ("{project}项目{deadline}截止，请{action}", "项目截止"),
    ("请{action}本周{task}任务清单", "任务分配"),
    ("{task}任务已完成，请{action}", "任务完成"),
    ("{task}需要{action}，请尽快处理", "任务提醒"),
    
    # 汇报类
    ("请{action}本周{report}，{deadline}前提交", "周报"),
    ("{month}月{report}请{action}", "月报"),
    ("{project}项目{report}已整理，请{action}", "项目汇报"),
    
    # 审批类
    ("您的{request}申请已{status}，请{action}", "审批结果"),
    ("请{action}{request}申请，{deadline}前", "审批提醒"),
    ("{request}申请需要{action}，请处理", "待审批"),
    
    # 协作类
    ("请{action}协助{task}，{reason}", "协作请求"),
    ("关于{issue}的问题，请{action}", "问题反馈"),
    ("{suggestion}建议，请{action}", "建议"),
]

# ============================================================
# 2. 教育培训类邮件
# ============================================================
education_emails = [
    # 课程通知
    ("{course}课程通知：{time}在{place}上课", "课程通知"),
    ("{course}课程资料已上传，请{action}", "课程资料"),
    ("{course}作业提交截止{deadline}，请{action}", "作业提醒"),
    ("{course}考试成绩已公布，请{action}", "成绩通知"),
    
    # 考试类
    ("{exam}考试安排：{time}在{place}，请{action}", "考试安排"),
    ("{exam}考试{score}分，{comment}", "考试成绩"),
    ("{exam}补考通知，{time}在{place}", "补考通知"),
    
    # 讲座类
    ("{lecture}讲座通知：{topic}，{time}在{place}", "讲座通知"),
    ("{lecture}讲座报名，请{action}", "讲座报名"),
    ("{lecture}讲座视频已上传", "讲座视频"),
]

# ============================================================
# 3. 生活日常类邮件
# ============================================================
daily_emails = [
    # 购物类
    ("{product}已发货，快递单号：{tracking}", "物流通知"),
    ("{product}已签收，请{action}", "签收通知"),
    ("{product}降价了，现价{price}元", "降价提醒"),
    
    # 出行类
    ("{transport}订票成功，{time}出发", "订票成功"),
    ("{transport}晚点通知，预计{time}出发", "晚点通知"),
    ("{transport}检票提醒，{time}开始", "检票提醒"),
    
    # 健康类
    ("体检报告已出，请{action}", "体检报告"),
    ("{hospital}就诊提醒，{time}", "就诊提醒"),
    ("{medicine}用药提醒，请按时服用", "用药提醒"),
    
    # 社交类
    ("{friend}发来消息，请{action}", "社交消息"),
    ("{event}邀请函，{time}在{place}", "活动邀请"),
    ("{friend}生日提醒，{date}", "生日提醒"),
]

# ============================================================
# 4. 金融理财类邮件
# ============================================================
financial_emails = [
    # 银行类
    ("{bank}账户变动通知：{amount}元", "账户变动"),
    ("信用卡账单已出，应还{amount}元，{due_date}前", "信用卡账单"),
    ("{bank}理财到期提醒，{product}已到账", "理财到期"),
    ("{bank}积分即将过期，请{action}", "积分提醒"),
    
    # 工资类
    ("{month}月工资已发放，{amount}元", "工资通知"),
    ("年终奖已发放，{amount}元", "年终奖通知"),
    ("奖金发放通知，{amount}元", "奖金通知"),
    
    # 税务类
    ("个人所得税汇算清缴通知", "个税通知"),
    ("{tax}申报提醒，{deadline}截止", "税务提醒"),
]

# ============================================================
# 5. 科技互联网类邮件
# ============================================================
tech_emails = [
    # 账号安全
    ("您的{account}账号在新设备登录，如非本人请{action}", "登录提醒"),
    ("{account}密码修改成功", "密码修改"),
    ("{account}安全验证，请{action}", "安全验证"),
    
    # 订阅通知
    ("{service}订阅即将到期，{date}续费", "续费提醒"),
    ("{service}新功能上线：{feature}", "新功能"),
    ("{service}周报：{summary}", "服务周报"),
    
    # 开发相关
    ("代码审查：{pr}需要{action}", "代码审查"),
    ("{project}部署成功，版本{version}", "部署通知"),
    ("{project}构建失败，请{action}", "构建通知"),
]

# ============================================================
# 6. 新闻资讯类邮件
# ============================================================
news_emails = [
    ("{source}早报：{headline}", "新闻早报"),
    ("{source}晚报：{headline}", "新闻晚报"),
    ("{category}推荐：{title}", "内容推荐"),
    ("{topic}专题报道：{title}", "专题报道"),
]

# ============================================================
# 7. 客服服务类邮件
# ============================================================
service_emails = [
    ("客服回复：关于{issue}的问题，{solution}", "客服回复"),
    ("工单处理进度更新：{status}", "工单进度"),
    ("满意度调查：请{action}", "满意度调查"),
]

# ============================================================
# 8. 家庭亲子类邮件
# ============================================================
family_emails = [
    ("{child}学校通知：{event}", "学校通知"),
    ("{child}家长会通知，{time}在{place}", "家长会"),
    ("{child}作业提醒：{homework}", "作业提醒"),
    ("{child}体检报告已出", "体检报告"),
]

# ============================================================
# 填充变量库
# ============================================================
# 时间变量
times = ["上午9点", "上午10点", "下午2点", "下午3点", "本周五", "下周一", "今天下午", "明天上午", "周三下午"]
new_times = ["下午4点", "上午11点", "本周四", "下周三", "明天下午"]
dates = ["12月20日", "12月25日", "1月5日", "1月10日", "1月15日", "1月20日", "2月1日"]
deadlines = ["本周五前", "下周一前", "月底前", "今天下班前", "明天中午前"]

# 地点
places = ["会议室A", "会议室B", "会议室C", "线上会议", "培训室", "报告厅", "咖啡厅", "线上Zoom"]

# 会议类型
meetings = ["项目进度", "技术评审", "需求讨论", "方案评审", "代码审查", "周例会", "季度总结", "产品评审"]
projects = ["AI平台", "大数据系统", "移动端重构", "云服务", "安全加固", "性能优化", "前端框架", "后端架构"]
tasks = ["需求分析", "设计文档", "代码实现", "单元测试", "集成测试", "部署上线", "性能测试"]
reports = ["周报", "月报", "季度报告", "年度总结", "项目报告", "技术报告"]

# 动作
actions = ["准时参加", "提前准备", "提交材料", "确认回复", "查收邮件", "安排时间", "及时处理", "查看详情"]

# 教育类
courses = ["Python编程", "机器学习", "深度学习", "自然语言处理", "计算机视觉", "数据结构", "算法设计"]
exams = ["期中考试", "期末考试", "单元测试", "模拟考试", "资格认证"]
lectures = ["学术讲座", "技术讲座", "行业分享", "专家讲座"]
scores = ["95分", "88分", "92分", "78分", "85分", "优秀", "良好", "通过"]

# 生活类
products = ["笔记本电脑", "手机", "耳机", "键盘", "鼠标", "显示器", "书籍", "衣服"]
transports = ["高铁", "飞机", "火车", "汽车", "地铁"]
hospitals = ["市人民医院", "中心医院", "社区医院", "体检中心"]
friends = ["张三", "李四", "王五", "赵六", "小明", "小红"]

# 金融类
banks = ["工商银行", "建设银行", "招商银行", "农业银行", "中国银行"]
amounts = ["1000", "2000", "5000", "10000", "3000"]
due_dates = ["5日", "10日", "15日", "20日", "25日"]

# 科技类
services = ["云服务器", "数据库服务", "CDN服务", "邮件服务", "监控服务"]
features = ["自动备份", "弹性伸缩", "安全防护", "数据分析", "智能推荐"]
versions = ["v1.0", "v1.1", "v2.0", "v2.1", "v3.0"]

# 新闻类
sources = ["科技日报", "财经新闻", "人民日报", "新华社", "澎湃新闻"]
headlines = ["科技创新引领发展", "经济稳中向好", "民生保障持续改善", "绿色发展成效显著"]
categories = ["科技", "财经", "体育", "娱乐", "教育"]
topics = ["人工智能", "新能源", "数字经济", "乡村振兴", "健康中国"]

# 家庭类
children = ["小明", "小红", "小华", "小丽", "小刚"]
events = ["家长会", "运动会", "文艺汇演", "开放日", "春游"]
homeworks = ["数学作业", "语文作文", "英语阅读", "科学实验"]

# 生成所有正常邮件
new_normal_emails = []
total_generated = 0

# 生成工作办公类邮件
for template, category in work_emails:
    for _ in range(5):
        try:
            text = template.format(
                time=random.choice(times + new_times),
                place=random.choice(places),
                meeting=random.choice(meetings),
                action=random.choice(actions),
                new_time=random.choice(new_times),
                project=random.choice(projects),
                deadline=random.choice(deadlines),
                task=random.choice(tasks),
                report=random.choice(reports),
                month=random.choice(["1月", "2月", "3月", "4月"]),
                request=random.choice(["请假", "报销", "加班", "调休"]),
                status=random.choice(["已批准", "已拒绝", "处理中"]),
                issue=random.choice(["bug修复", "功能优化", "性能问题"]),
                reason=random.choice(["需要支持", "技术问题", "资源不足"]),
                suggestion=random.choice(["优化流程", "改进方案", "技术升级"]),
            )
            new_normal_emails.append([1, text])
            total_generated += 1
        except:
            pass

# 生成教育培训类邮件
for template, category in education_emails:
    for _ in range(5):
        try:
            text = template.format(
                course=random.choice(courses),
                time=random.choice(times),
                place=random.choice(places),
                action=random.choice(actions),
                deadline=random.choice(deadlines),
                exam=random.choice(exams),
                score=random.choice(scores),
                comment=random.choice(["继续保持", "有进步", "需加强", "优秀"]),
                lecture=random.choice(lectures),
                topic=random.choice(topics),
            )
            new_normal_emails.append([1, text])
            total_generated += 1
        except:
            pass

# 生成生活日常类邮件
for template, category in daily_emails:
    for _ in range(5):
        try:
            text = template.format(
                product=random.choice(products),
                tracking=random.choice(["SF123456", "YT789012", "JD345678"]),
                action=random.choice(actions),
                price=random.choice(["2999", "1999", "999", "499"]),
                transport=random.choice(transports),
                time=random.choice(times),
                hospital=random.choice(hospitals),
                medicine=random.choice(["感冒药", "维生素", "降压药"]),
                friend=random.choice(friends),
                event=random.choice(["聚会", "聚餐", "看电影", "打球"]),
                place=random.choice(places),
                date=random.choice(dates),
            )
            new_normal_emails.append([1, text])
            total_generated += 1
        except:
            pass

# 生成金融理财类邮件
for template, category in financial_emails:
    for _ in range(5):
        try:
            text = template.format(
                bank=random.choice(banks),
                amount=random.choice(amounts),
                due_date=random.choice(due_dates),
                product=random.choice(products),
                month=random.choice(["1月", "2月", "3月"]),
                action=random.choice(actions),
                tax=random.choice(["个人所得税", "增值税", "企业所得税"]),
                deadline=random.choice(deadlines),
            )
            new_normal_emails.append([1, text])
            total_generated += 1
        except:
            pass

# 生成科技互联网类邮件
for template, category in tech_emails:
    for _ in range(5):
        try:
            text = template.format(
                account=random.choice(["微信", "支付宝", "网银", "邮箱"]),
                action=random.choice(actions),
                service=random.choice(services),
                date=random.choice(dates),
                feature=random.choice(features),
                summary=random.choice(["运行正常", "有异常", "性能提升"]),
                pr=random.choice(["PR-001", "PR-002", "PR-003"]),
                project=random.choice(projects),
                version=random.choice(versions),
            )
            new_normal_emails.append([1, text])
            total_generated += 1
        except:
            pass

# 生成新闻资讯类邮件
for template, category in news_emails:
    for _ in range(3):
        try:
            text = template.format(
                source=random.choice(sources),
                headline=random.choice(headlines),
                category=random.choice(categories),
                title=random.choice(headlines),
                topic=random.choice(topics),
            )
            new_normal_emails.append([1, text])
            total_generated += 1
        except:
            pass

# 生成客服服务类邮件
for template, category in service_emails:
    for _ in range(3):
        try:
            text = template.format(
                issue=random.choice(["退款", "换货", "咨询", "投诉"]),
                solution=random.choice(["已处理", "正在处理", "请联系客服"]),
                status=random.choice(["已完成", "处理中", "待确认"]),
                action=random.choice(actions),
            )
            new_normal_emails.append([1, text])
            total_generated += 1
        except:
            pass

# 生成家庭亲子类邮件
for template, category in family_emails:
    for _ in range(3):
        try:
            text = template.format(
                child=random.choice(children),
                event=random.choice(events),
                time=random.choice(times),
                place=random.choice(places),
                homework=random.choice(homeworks),
                action=random.choice(actions),
            )
            new_normal_emails.append([1, text])
            total_generated += 1
        except:
            pass

print(f"\n生成新正常邮件: {len(new_normal_emails)} 条")

# 合并数据
train_data.extend(new_normal_emails)

# 随机打乱
random.shuffle(train_data)

# 统计最终数据
final_spam = sum(1 for d in train_data if d[0] == 0)
final_normal = sum(1 for d in train_data if d[0] == 1)

print(f"\n最终训练数据: {len(train_data)} 条")
print(f"  垃圾邮件: {final_spam}")
print(f"  正常邮件: {final_normal}")
print(f"  垃圾邮件比例: {final_spam/len(train_data)*100:.2f}%")
print(f"  正常邮件比例: {final_normal/len(train_data)*100:.2f}%")

# 保存增强后的数据
with open('data_input_enhanced.pkl', 'wb') as f:
    pickle.dump(train_data, f)

print("\n增强数据已保存: data_input_enhanced.pkl")

# 显示一些示例
print("\n新增正常邮件示例:")
for i, (label, text) in enumerate(new_normal_emails[:20]):
    if i < 20:
        print(f"{i+1}. {text[:80]}...")

# 生成统计报告
print("\n" + "=" * 60)
print("生成统计报告")
print("=" * 60)

from collections import Counter

# 分析新增邮件的关键词
all_new_text = " ".join([text for _, text in new_normal_emails])
words = jieba.cut(all_new_text)
word_counts = Counter([w for w in words if len(w) > 1])

print("\n新增邮件高频词:")
for word, count in word_counts.most_common(20):
    print(f"  {word}: {count}")

print("\n训练数据已增强完成！")