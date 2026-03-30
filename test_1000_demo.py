import pickle
import random
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from evaluate_model import SpamFilterEvaluator
import jieba

def load_test_data_from_training(num_samples=500):
    """从训练数据中抽取测试样本"""
    with open('data_input.pkl', 'rb') as f:
        data = pickle.load(f)
    
    spam = [d for d in data if d[0] == 0]
    normal = [d for d in data if d[0] == 1]
    
    # 抽取指定数量的样本
    test_spam = random.sample(spam, min(num_samples, len(spam)))
    test_normal = random.sample(normal, min(num_samples, len(normal)))
    
    test_data = test_spam + test_normal
    random.shuffle(test_data)
    
    return test_data

def create_diverse_test_set():
    """创建多样化的测试集，包含不同类型邮件"""
    
    # 正常邮件模板
    normal_templates = [
        "明天上午{time}点{place}开会讨论{project}项目进度请准时参加",
        "关于{theme}的通知请大家准时参加{activity}",
        "团队建设活动报名通知，请感兴趣的同学回复确认",
        "各位同事，本周{day}下午{time}点在{place}召开{meeting}会议",
        "关于{report}的提交通知，请各部门于{date}前完成",
        "技术分享会通知：明天下午{time}点，主题是{topic}",
        "人力资源部通知：{event}，请相关同事做好准备",
        "财务部提醒：本月报销截止日期为{date}，请及时提交",
        "项目进度汇报请及时提交文档",
        "工作安排任务分配通知明天开会",
        "周五下午部门会议重要通知",
        "学习资料分享请大家查阅",
        "技术培训会议安排本周三下午",
        "团队例会通知会议室301",
        "项目截止时间提醒提交",
    ]
    
    # 垃圾邮件模板
    spam_templates = [
        "免费赢取{amount}奖金立即点击领取{product}",
        "恭喜您获得{prize}大奖！请点击{link}领取",
        "您的{account}账户出现异常需要立即验证密码安全",
        "赚钱机会高收益零风险投资立即注册获取{product}",
        "紧急！您的账户存在风险，请立即验证身份信息",
        "优惠促销折扣立即点击{link}领取优惠券",
        "中奖通知您已获得万元大奖请点击链接验证",
        "银行账户异常请立即验证密码安全",
        "特价清仓大促销数量有限",
        "信用卡提额申请点击链接",
        "限时特价清仓大促销",
        "立即注册获取独家赚钱商机",
        "验证银行账户确保资金安全",
        "点击链接赢取百万现金",
        "赚钱高收益零风险投资理财",
    ]
    
    # 填充变量
    times = ["9", "10", "14", "15", "16"]
    places = ["会议室A", "会议室B", "会议室C", "线上会议"]
    projects = ["AI", "大数据", "云计算", "移动端"]
    themes = ["技术分享", "项目评审", "年度总结", "季度规划"]
    activities = ["培训", "交流会", "研讨会", "座谈会"]
    days = ["周一", "周二", "周三", "周四", "周五"]
    reports = ["周报", "月报", "季度报告", "年度总结"]
    dates = ["12月20日", "12月25日", "1月5日", "1月10日"]
    topics = ["深度学习", "机器学习", "自然语言处理", "计算机视觉"]
    events = ["新员工入职培训", "绩效考核", "员工体检", "团建活动"]
    
    amounts = ["万元", "千元", "百元", "现金"]
    prizes = ["一等奖", "特等奖", "幸运奖", "参与奖"]
    links = ["链接", "网址", "这里", "下方"]
    accounts = ["银行", "支付宝", "微信", "信用卡"]
    products = ["优惠券", "代金券", "会员资格", "积分"]
    
    test_data = []
    
    # 生成正常邮件
    for _ in range(500):
        template = random.choice(normal_templates)
        text = template.format(
            time=random.choice(times),
            place=random.choice(places),
            project=random.choice(projects),
            theme=random.choice(themes),
            activity=random.choice(activities),
            day=random.choice(days),
            meeting=random.choice(["项目进度", "技术评审", "需求讨论", "方案评审"]),
            report=random.choice(reports),
            date=random.choice(dates),
            topic=random.choice(topics),
            event=random.choice(events)
        )
        test_data.append([1, text])
    
    # 生成垃圾邮件
    for _ in range(500):
        template = random.choice(spam_templates)
        text = template.format(
            amount=random.choice(amounts),
            prize=random.choice(prizes),
            link=random.choice(links),
            account=random.choice(accounts),
            product=random.choice(products)
        )
        test_data.append([0, text])
    
    random.shuffle(test_data)
    return test_data

def test_with_custom_data():
    """使用自定义数据测试"""
    print("=" * 70)
    print("使用自定义多样化测试集 (1000条)")
    print("=" * 70)
    
    # 创建多样化测试数据
    test_data = create_diverse_test_set()
    
    # 统计
    spam_count = sum(1 for d in test_data if d[0] == 0)
    normal_count = sum(1 for d in test_data if d[0] == 1)
    print(f"测试数据统计: 垃圾邮件={spam_count}, 正常邮件={normal_count}")
    
    # 加载模型
    evaluator = SpamFilterEvaluator()
    try:
        evaluator.load_model('trained_spam_filter_model.pth')
    except Exception as e:
        print(f"模型加载失败: {e}")
        return
    
    # 预测
    print("\n开始预测...")
    predictions = []
    true_labels = []
    confidences = []
    
    for i, (label, text) in enumerate(test_data):
        if i % 100 == 0:
            print(f"  进度: {i}/{len(test_data)}")
        
        test_entry = [[0, text]]
        preds, confs, _ = evaluator.predict(test_entry)
        
        predictions.append(preds[0])
        true_labels.append(label)
        confidences.append(confs[0])
    
    # 计算指标
    accuracy = accuracy_score(true_labels, predictions)
    precision = precision_score(true_labels, predictions, zero_division=0)
    recall = recall_score(true_labels, predictions, zero_division=0)
    f1 = f1_score(true_labels, predictions, zero_division=0)
    
    print("\n" + "=" * 60)
    print("模型评估结果 (1000条测试数据)")
    print("=" * 60)
    print(f"准确率 (Accuracy):  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"精确率 (Precision): {precision:.4f} ({precision*100:.2f}%)")
    print(f"召回率 (Recall):    {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1分数:            {f1:.4f} ({f1*100:.2f}%)")
    
    # 混淆矩阵
    cm = confusion_matrix(true_labels, predictions)
    print(f"\n混淆矩阵:")
    print(f"               预测垃圾邮件  预测正常邮件")
    print(f"真实垃圾邮件      {cm[0,0]:>6}        {cm[0,1]:>6}")
    print(f"真实正常邮件      {cm[1,0]:>6}        {cm[1,1]:>6}")
    
    # 分类报告
    print(f"\n分类报告:")
    print(classification_report(true_labels, predictions, 
                               target_names=['垃圾邮件', '正常邮件'],
                               zero_division=0))
    
    # 错误分析
    print("\n" + "=" * 60)
    print("错误分析")
    print("=" * 60)
    
    errors = []
    for i, (pred, true, text, conf) in enumerate(zip(predictions, true_labels, [d[1] for d in test_data], confidences)):
        if pred != true:
            errors.append((pred, true, text[:80], conf))
    
    print(f"总错误数: {len(errors)}")
    
    # 显示错误示例
    print("\n错误示例 (前10个):")
    for i, (pred, true, text, conf) in enumerate(errors[:10]):
        pred_type = "垃圾邮件" if pred == 0 else "正常邮件"
        true_type = "垃圾邮件" if true == 0 else "正常邮件"
        print(f"{i+1}. 预测={pred_type}, 真实={true_type}, 置信度={conf:.3f}")
        print(f"   文本: {text}...")
    
    return accuracy, precision, recall, f1, cm

def test_with_training_data(num_samples=500):
    """使用训练数据中的样本测试"""
    print("=" * 70)
    print(f"使用训练数据样本测试 ({num_samples}条垃圾邮件 + {num_samples}条正常邮件)")
    print("=" * 70)
    
    test_data = load_test_data_from_training(num_samples)
    
    spam_count = sum(1 for d in test_data if d[0] == 0)
    normal_count = sum(1 for d in test_data if d[0] == 1)
    print(f"测试数据统计: 垃圾邮件={spam_count}, 正常邮件={normal_count}")
    
    # 加载模型
    evaluator = SpamFilterEvaluator()
    try:
        evaluator.load_model('trained_spam_filter_model.pth')
    except Exception as e:
        print(f"模型加载失败: {e}")
        return
    
    # 预测
    print("\n开始预测...")
    predictions = []
    true_labels = []
    confidences = []
    
    for i, (label, text) in enumerate(test_data):
        if i % 100 == 0:
            print(f"  进度: {i}/{len(test_data)}")
        
        test_entry = [[0, text]]
        preds, confs, _ = evaluator.predict(test_entry)
        
        predictions.append(preds[0])
        true_labels.append(label)
        confidences.append(confs[0])
    
    # 计算指标
    accuracy = accuracy_score(true_labels, predictions)
    precision = precision_score(true_labels, predictions, zero_division=0)
    recall = recall_score(true_labels, predictions, zero_division=0)
    f1 = f1_score(true_labels, predictions, zero_division=0)
    
    print("\n" + "=" * 60)
    print("模型评估结果")
    print("=" * 60)
    print(f"准确率 (Accuracy):  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"精确率 (Precision): {precision:.4f} ({precision*100:.2f}%)")
    print(f"召回率 (Recall):    {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1分数:            {f1:.4f} ({f1*100:.2f}%)")
    
    # 混淆矩阵
    cm = confusion_matrix(true_labels, predictions)
    print(f"\n混淆矩阵:")
    print(f"               预测垃圾邮件  预测正常邮件")
    print(f"真实垃圾邮件      {cm[0,0]:>6}        {cm[0,1]:>6}")
    print(f"真实正常邮件      {cm[1,0]:>6}        {cm[1,1]:>6}")
    
    # 分类报告
    print(f"\n分类报告:")
    print(classification_report(true_labels, predictions, 
                               target_names=['垃圾邮件', '正常邮件'],
                               zero_division=0))
    
    return accuracy, precision, recall, f1, cm

if __name__ == "__main__":
    print("=" * 70)
    print("垃圾邮件过滤模型 - 1000条演示数据测试")
    print("=" * 70)
    
    # 测试1: 使用自定义多样化数据
    print("\n【测试1】多样化数据测试 (包含不同类型的邮件)")
    acc1, prec1, rec1, f1_1, cm1 = test_with_custom_data()
    
    # 测试2: 使用训练数据样本
    print("\n【测试2】训练数据样本测试 (从训练集中抽取)")
    acc2, prec2, rec2, f1_2, cm2 = test_with_training_data(500)
    
    # 总结
    print("\n" + "=" * 70)
    print("测试总结")
    print("=" * 70)
    print(f"多样化数据测试准确率: {acc1*100:.2f}%")
    print(f"训练数据样本测试准确率: {acc2*100:.2f}%")
    
    if acc1 < 0.5:
        print("\n⚠️ 警告: 模型在多样化数据上表现不佳")
        print("建议:")
        print("1. 检查训练数据中正常邮件的多样性")
        print("2. 增加更多正常邮件样本")
        print("3. 调整模型参数或使用更简单的模型")