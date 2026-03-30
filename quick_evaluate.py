# quick_evaluate.py - 简化版评估脚本
import pickle
import numpy as np
import torch
from evaluate_model import SpamFilterEvaluator
import random

def create_simple_test_set(n=500):
    """创建简单的测试集"""
    test_data = []
    
    # 正常邮件
    normal_texts = [
        "明天上午十点会议室开会讨论项目进度",
        "关于本周技术分享会的通知请大家准时参加",
        "团队建设活动报名通知，请感兴趣的同学回复确认",
        "项目进度汇报请及时提交文档",
        "工作安排任务分配通知明天开会",
        "周五下午部门会议重要通知",
        "学习资料分享请大家查阅",
        "技术培训会议安排本周三下午",
        "团队例会通知会议室301",
        "项目截止时间提醒提交",
    ]
    
    # 垃圾邮件
    spam_texts = [
        "免费赢取百万奖金立即点击领取",
        "您的银行账户出现异常需要立即验证密码",
        "赚钱机会高收益零风险投资立即注册",
        "紧急！您的账户存在风险，请立即验证身份信息",
        "优惠促销折扣立即点击领取优惠券",
        "中奖通知您已获得万元大奖请点击链接验证",
        "特价清仓大促销数量有限",
        "信用卡提额申请点击链接",
        "限时特价清仓大促销",
        "立即注册获取独家赚钱商机",
    ]
    
    for _ in range(n // 2):
        test_data.append([1, random.choice(normal_texts)])
        test_data.append([0, random.choice(spam_texts)])
    
    random.shuffle(test_data)
    return test_data

def main():
    print("=" * 60)
    print("快速评估垃圾邮件过滤模型")
    print("=" * 60)
    
    # 加载模型
    evaluator = SpamFilterEvaluator()
    try:
        evaluator.load_model('trained_spam_filter_model.pth')
    except Exception as e:
        print(f"模型加载失败: {e}")
        print("请先运行 python emailTrain.py 训练模型")
        return
    
    # 创建测试数据
    print("\n创建测试数据...")
    test_data = create_simple_test_set(200)
    
    spam_count = sum(1 for d in test_data if d[0] == 0)
    normal_count = sum(1 for d in test_data if d[0] == 1)
    print(f"测试数据: 垃圾邮件={spam_count}, 正常邮件={normal_count}")
    
    # 预测
    print("\n开始预测...")
    predictions = []
    true_labels = []
    
    for i, (label, text) in enumerate(test_data):
        if i % 50 == 0:
            print(f"  进度: {i}/{len(test_data)}")
        
        test_entry = [[0, text]]
        preds, confs, _ = evaluator.predict(test_entry)
        predictions.append(preds[0])
        true_labels.append(label)
    
    # 计算准确率
    from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
    accuracy = accuracy_score(true_labels, predictions)
    cm = confusion_matrix(true_labels, predictions)
    
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\n混淆矩阵:")
    print(f"               预测垃圾邮件  预测正常邮件")
    print(f"真实垃圾邮件      {cm[0,0]:>6}        {cm[0,1]:>6}")
    print(f"真实正常邮件      {cm[1,0]:>6}        {cm[1,1]:>6}")
    
    # 分类报告
    print(f"\n分类报告:")
    print(classification_report(true_labels, predictions, 
                               target_names=['垃圾邮件', '正常邮件']))
    
    # 测试演示用例
    print("\n" + "=" * 60)
    print("演示用例测试")
    print("=" * 60)
    
    demo_cases = [
        ("免费赢取百万奖金立即点击领取", 0),
        ("明天上午十点会议室开会讨论项目进度", 1),
        ("您的银行账户出现异常请立即验证密码", 0),
        ("关于本周技术分享会的通知", 1),
        ("赚钱机会高收益零风险投资", 0),
        ("团队建设活动报名通知", 1),
    ]
    
    for text, expected in demo_cases:
        test_entry = [[0, text]]
        preds, confs, _ = evaluator.predict(test_entry)
        result = "垃圾邮件" if preds[0] == 0 else "正常邮件"
        expected_str = "垃圾邮件" if expected == 0 else "正常邮件"
        status = "✅" if preds[0] == expected else "❌"
        print(f"{status} 预测: {result} (置信度: {confs[0]:.3f}) | 期望: {expected_str}")
        print(f"   文本: {text[:50]}")

if __name__ == "__main__":
    main()