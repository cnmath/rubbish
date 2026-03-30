# test_10000_demo.py
import pickle
import random
import numpy as np
from evaluate_model import SpamFilterEvaluator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from collections import Counter
import time

print("=" * 70)
print("10000条演示数据全面测试")
print("=" * 70)

def create_diverse_test_set(num_samples=10000):
    """创建10000条多样化的测试数据"""
    print(f"\n创建 {num_samples} 条多样化测试数据...")
    
    # 正常邮件模板（工作类）
    work_templates = [
        "明天{time}在{place}召开{meeting}会议，请{action}",
        "关于{theme}的{activity}通知，请大家{action}",
        "{event}通知，请相关同事{action}",
        "各位同事，{content}，请{action}",
        "{department}提醒：{reminder}，请及时{action}",
        "{date}截止，请{action}",
        "项目{project}进度汇报，请{action}",
        "技术分享会：{topic}，{time}在{place}举行",
        "团队建设活动：{activity_desc}，欢迎{action}",
        "培训通知：{training_name}，{time}开始",
    ]
    
    # 正常邮件模板（个人类）
    personal_templates = [
        "今天心情{emotion}，{thought}",
        "朋友说{something}，我觉得{opinion}",
        "最近在{situation}，有点{feeling}",
        "看到{someone}发的{post}，深有感触",
        "生活感悟：{reflection}",
        "今天遇到{event}，真是{reaction}",
        "推荐一部电影{film}，{description}",
        "学习{subject}的第{days}天，{progress}",
        "健身打卡第{days}天，{achievement}",
        "今天天气{weather}，适合{activity}",
    ]
    
    # 垃圾邮件模板
    spam_templates = [
        "免费赢取{amount}奖金，立即{action}",
        "恭喜您获得{prize}大奖！请点击{link}领取",
        "您的{account}账户出现异常，请立即{action}",
        "赚钱机会：{opportunity}，{action}获取",
        "紧急！您的账户存在风险，请{action}验证",
        "{discount}优惠促销，{action}领取优惠券",
        "中奖通知：您已获得{prize}，请{action}验证",
        "银行账户异常，请{action}验证密码",
        "限时{product}特价清仓，{action}抢购",
        "立即注册获取{benefit}，{action}",
        "{company}诚邀您参加{event}，{action}",
        "您的{service}即将到期，请{action}续费",
        "独家{product}，{action}享受优惠",
        "{reward}奖励，{action}领取",
    ]
    
    # 填充变量
    times = ["上午9点", "上午10点", "下午2点", "下午3点", "本周五", "下周一", "今天下午", "明天上午"]
    places = ["会议室A", "会议室B", "会议室C", "线上会议", "培训室", "报告厅"]
    meetings = ["项目进度", "技术评审", "需求讨论", "方案评审", "代码审查", "周例会", "季度总结"]
    themes = ["技术分享", "项目评审", "年度总结", "季度规划", "安全培训", "产品发布"]
    activities = ["培训", "交流会", "研讨会", "座谈会", "讲座", "分享会"]
    events = ["新员工入职培训", "绩效考核", "员工体检", "团建活动", "技术沙龙", "年会"]
    actions = ["准时参加", "提前准备", "提交材料", "确认回复", "查收邮件", "安排时间"]
    contents = ["请查收附件", "注意截止时间", "提前安排好工作", "如有问题请反馈", "收到请回复"]
    departments = ["人力资源部", "财务部", "技术部", "市场部", "运营部", "行政部"]
    reminders = ["本月报销截止", "季度考核开始", "项目交付日期", "会议时间变更", "资料提交截止"]
    dates = ["12月20日", "12月25日", "1月5日", "1月10日", "1月15日", "1月20日"]
    projects = ["AI平台", "大数据系统", "移动端重构", "云服务", "安全加固", "性能优化"]
    topics = ["深度学习", "机器学习", "自然语言处理", "计算机视觉", "大模型技术", "DevOps"]
    
    # 个人邮件变量
    emotions = ["不错", "很好", "有点低落", "开心", "疲惫", "兴奋", "平静"]
    thoughts = ["生活就是这样", "一切都会好的", "需要加油了", "珍惜当下", "慢慢来"]
    situations = ["找工作", "备考", "准备面试", "学习新技能", "健身", "读书"]
    feelings = ["焦虑", "期待", "充实", "迷茫", "充满希望", "有点累"]
    reactions = ["惊讶", "感动", "好笑", "无奈", "欣喜"]
    reflections = ["人生就像一场马拉松", "坚持就是胜利", "珍惜身边的人", "活在当下"]
    films = ["肖申克的救赎", "阿甘正传", "当幸福来敲门", "三傻大闹宝莱坞"]
    subjects = ["Python", "机器学习", "英语", "日语", "吉他", "摄影"]
    
    # 垃圾邮件变量
    amounts = ["万元", "千元", "百元", "现金大奖", "丰厚礼品", "iPhone", "iPad", "MacBook"]
    prizes = ["一等奖", "特等奖", "幸运奖", "参与奖", "超级大奖", "神秘大奖"]
    links = ["这里", "下方", "马上", "立即", "点击"]
    accounts = ["银行", "支付宝", "微信", "信用卡", "PayPal", "网银"]
    opportunities = ["高收益投资", "零风险理财", "稳定收益", "保本理财", "基金定投"]
    discounts = ["全场5折", "买一送一", "限时8折", "满减优惠", "折上折"]
    products = ["优惠券", "代金券", "会员资格", "积分", "礼品卡", "体验卡"]
    benefits = ["独家商机", "VIP资格", "优先体验", "专属福利", "现金红包"]
    services = ["会员服务", "保险", "贷款", "信用卡", "理财产品"]
    rewards = ["积分兑换", "现金返现", "红包奖励", "抽奖机会"]
    
    test_data = []
    
    # 生成工作类正常邮件 (3000条)
    for _ in range(3000):
        template = random.choice(work_templates)
        try:
            text = template.format(
                time=random.choice(times),
                place=random.choice(places),
                meeting=random.choice(meetings),
                action=random.choice(actions),
                theme=random.choice(themes),
                activity=random.choice(activities),
                event=random.choice(events),
                content=random.choice(contents),
                department=random.choice(departments),
                reminder=random.choice(reminders),
                date=random.choice(dates),
                project=random.choice(projects),
                topic=random.choice(topics),
                training_name=random.choice(themes),
                activity_desc=random.choice(activities),
            )
        except:
            text = template.split("{")[0]
        test_data.append([1, text])
    
    # 生成个人类正常邮件 (3000条)
    for _ in range(3000):
        template = random.choice(personal_templates)
        try:
            text = template.format(
                emotion=random.choice(emotions),
                thought=random.choice(thoughts),
                situation=random.choice(situations),
                feeling=random.choice(feelings),
                reaction=random.choice(reactions),
                reflection=random.choice(reflections),
                film=random.choice(films),
                subject=random.choice(subjects),
                days=random.randint(1, 100),
                progress=random.choice(["有进步", "坚持中", "有点难", "继续加油"]),
                achievement=random.choice(["减重2kg", "跑了5km", "完成了目标", "坚持下来了"]),
                weather=random.choice(["晴天", "阴天", "下雨", "多云"]),
                activity=random.choice(["散步", "读书", "看电影", "听音乐"]),
                someone=random.choice(["朋友", "同学", "同事", "家人"]),
                post=random.choice(["朋友圈", "微博", "动态", "文章"]),
                opinion=random.choice(["认同", "有同感", "不太同意", "需要思考"]),
                event=random.choice(["趣事", "小插曲", "意外", "惊喜"]),
                description=random.choice(["很感人", "很有意思", "值得一看", "强烈推荐"]),
            )
        except:
            text = template.split("{")[0]
        test_data.append([1, text])
    
    # 生成垃圾邮件 (4000条)
    for _ in range(4000):
        template = random.choice(spam_templates)
        try:
            text = template.format(
                amount=random.choice(amounts),
                prize=random.choice(prizes),
                link=random.choice(links),
                account=random.choice(accounts),
                opportunity=random.choice(opportunities),
                discount=random.choice(discounts),
                product=random.choice(products),
                benefit=random.choice(benefits),
                service=random.choice(services),
                reward=random.choice(rewards),
                company=random.choice(["XX公司", "某某集团", "知名企业"]),
                event=random.choice(["发布会", "推广活动", "促销活动"]),
                action=random.choice(["点击领取", "立即注册", "马上验证", "查看详情"]),
            )
        except:
            text = template.split("{")[0]
        test_data.append([0, text])
    
    # 添加一些真实风格的邮件
    real_emails = [
        [1, "收到请回复，明天下午2点会议室A开会"],
        [1, "请大家注意，本周五前提交周报"],
        [1, "新版本上线，请大家测试"],
        [1, "今天加班，大家辛苦了"],
        [1, "恭喜XX同事晋升！"],
        [0, "【限时抢购】全场5折起，点击领取"],
        [0, "您的快递已到达，请点击查看"],
        [0, "您的订单已确认，点击查看详情"],
        [0, "【重要通知】您的账户存在异常"],
        [0, "恭喜您成为幸运用户，领取礼品"],
    ]
    for email in real_emails:
        test_data.append(email)
    
    random.shuffle(test_data)
    
    spam_count = sum(1 for d in test_data if d[0] == 0)
    normal_count = sum(1 for d in test_data if d[0] == 1)
    print(f"生成完成: 垃圾邮件={spam_count}, 正常邮件={normal_count}")
    
    return test_data

def test_model_with_data(evaluator, test_data, name="测试"):
    """测试模型并返回指标"""
    print(f"\n{'='*60}")
    print(f"{name} - 开始预测...")
    print(f"{'='*60}")
    
    predictions = []
    true_labels = []
    confidences = []
    
    start_time = time.time()
    
    for i, (label, text) in enumerate(test_data):
        if i % 1000 == 0 and i > 0:
            print(f"  进度: {i}/{len(test_data)}")
        
        try:
            preds, confs, _ = evaluator.predict([[0, text]])
            predictions.append(preds[0])
            true_labels.append(label)
            confidences.append(confs[0])
        except Exception as e:
            print(f"  预测失败: {text[:50]}... 错误: {e}")
            predictions.append(1)  # 默认正常邮件
            true_labels.append(label)
            confidences.append(0.5)
    
    elapsed = time.time() - start_time
    print(f"预测完成，用时: {elapsed:.2f} 秒")
    
    # 计算指标
    accuracy = accuracy_score(true_labels, predictions)
    precision = precision_score(true_labels, predictions, zero_division=0)
    recall = recall_score(true_labels, predictions, zero_division=0)
    f1 = f1_score(true_labels, predictions, zero_division=0)
    cm = confusion_matrix(true_labels, predictions)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'predictions': predictions,
        'true_labels': true_labels,
        'confidences': confidences
    }

def print_results(results, name):
    """打印结果"""
    print(f"\n{'='*60}")
    print(f"{name} 评估结果")
    print(f"{'='*60}")
    print(f"准确率 (Accuracy):  {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"精确率 (Precision): {results['precision']:.4f} ({results['precision']*100:.2f}%)")
    print(f"召回率 (Recall):    {results['recall']:.4f} ({results['recall']*100:.2f}%)")
    print(f"F1分数:            {results['f1']:.4f} ({results['f1']*100:.2f}%)")
    
    cm = results['confusion_matrix']
    print(f"\n混淆矩阵:")
    if cm.shape == (2, 2):
        print(f"               预测垃圾邮件  预测正常邮件")
        print(f"真实垃圾邮件      {cm[0,0]:>6}        {cm[0,1]:>6}")
        print(f"真实正常邮件      {cm[1,0]:>6}        {cm[1,1]:>6}")
        
        tn, fp, fn, tp = cm.ravel()
        print(f"\n详细指标:")
        print(f"  垃圾邮件正确识别: {cm[0,0]}")
        print(f"  垃圾邮件误判: {cm[0,1]}")
        print(f"  正常邮件正确识别: {cm[1,1]}")
        print(f"  正常邮件误判: {cm[1,0]}")
        
        spam_recall = cm[0,0] / (cm[0,0] + cm[0,1]) if (cm[0,0] + cm[0,1]) > 0 else 0
        normal_recall = cm[1,1] / (cm[1,0] + cm[1,1]) if (cm[1,0] + cm[1,1]) > 0 else 0
        print(f"\n  垃圾邮件召回率: {spam_recall:.4f} ({spam_recall*100:.2f}%)")
        print(f"  正常邮件召回率: {normal_recall:.4f} ({normal_recall*100:.2f}%)")
    
    # 置信度统计
    confidences = results['confidences']
    print(f"\n置信度统计:")
    print(f"  平均置信度: {np.mean(confidences):.4f}")
    print(f"  中位数置信度: {np.median(confidences):.4f}")
    print(f"  最小置信度: {np.min(confidences):.4f}")
    print(f"  最大置信度: {np.max(confidences):.4f}")

def main():
    print("=" * 70)
    print("10000条演示数据全面测试")
    print("=" * 70)
    
    # 创建测试数据
    test_data = create_diverse_test_set(10000)
    
    # 加载微调后的模型
    print("\n加载微调后的模型...")
    evaluator_work = SpamFilterEvaluator()
    try:
        evaluator_work.load_model('trained_spam_filter_work.pth')
        print("✓ 微调模型加载成功")
    except Exception as e:
        print(f"✗ 微调模型加载失败: {e}")
        evaluator_work = None
    
    # 加载原始模型
    print("\n加载原始模型...")
    evaluator_original = SpamFilterEvaluator()
    try:
        evaluator_original.load_model('trained_spam_filter_model.pth')
        print("✓ 原始模型加载成功")
    except Exception as e:
        print(f"✗ 原始模型加载失败: {e}")
        evaluator_original = None
    
    # 测试微调模型
    if evaluator_work:
        results_work = test_model_with_data(evaluator_work, test_data, "微调模型")
        print_results(results_work, "微调模型")
    
    # 测试原始模型
    if evaluator_original:
        results_original = test_model_with_data(evaluator_original, test_data, "原始模型")
        print_results(results_original, "原始模型")
    
    # 对比总结
    print("\n" + "=" * 70)
    print("对比总结")
    print("=" * 70)
    
    if evaluator_work and evaluator_original:
        print(f"微调模型准确率: {results_work['accuracy']*100:.2f}%")
        print(f"原始模型准确率: {results_original['accuracy']*100:.2f}%")
        
        improvement = (results_work['accuracy'] - results_original['accuracy']) * 100
        if improvement > 0:
            print(f"微调模型提升: +{improvement:.2f}%")
        else:
            print(f"微调模型下降: {improvement:.2f}%")
        
        # 分类别对比
        cm_work = results_work['confusion_matrix']
        cm_original = results_original['confusion_matrix']
        
        if cm_work.shape == (2, 2) and cm_original.shape == (2, 2):
            work_normal_recall = cm_work[1,1] / (cm_work[1,0] + cm_work[1,1]) if (cm_work[1,0] + cm_work[1,1]) > 0 else 0
            orig_normal_recall = cm_original[1,1] / (cm_original[1,0] + cm_original[1,1]) if (cm_original[1,0] + cm_original[1,1]) > 0 else 0
            
            print(f"\n正常邮件召回率对比:")
            print(f"  微调模型: {work_normal_recall*100:.2f}%")
            print(f"  原始模型: {orig_normal_recall*100:.2f}%")
    
    print("\n" + "=" * 70)
    print("测试完成！")
    print("=" * 70)

if __name__ == "__main__":
    main()