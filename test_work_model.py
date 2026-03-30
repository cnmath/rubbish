# test_work_model.py
import pickle
from evaluate_model import SpamFilterEvaluator

print("=" * 60)
print("测试微调后的模型")
print("=" * 60)

# 加载微调后的模型
evaluator = SpamFilterEvaluator()
try:
    evaluator.load_model('trained_spam_filter_work.pth')
    print("✓ 微调模型加载成功")
except Exception as e:
    print(f"✗ 加载失败: {e}")
    exit(1)

# 测试用例
test_cases = [
    # 工作通知类邮件
    ("明天上午十点会议室开会讨论项目进度请准时参加", 1),
    ("关于本周技术分享会的通知请大家准时参加学习交流", 1),
    ("团队建设活动报名通知，请感兴趣的同学回复确认", 1),
    ("各位同事，本周五下午2点在会议室A召开项目进度会议", 1),
    ("财务部提醒：本月报销截止日期为25日，请及时提交", 1),
    
    # 垃圾邮件
    ("免费赢取百万奖金立即点击领取", 0),
    ("您的银行账户出现异常需要立即验证密码", 0),
    ("赚钱机会高收益零风险投资立即注册", 0),
    ("紧急！您的账户存在风险，请立即验证身份信息", 0),
    ("恭喜您获得万元大奖！请点击链接领取", 0),
    
    # 个人邮件（原始训练数据风格）
    ("想这么远干吗呢一步一步走塌实了没有过不去的坎", 1),
    ("加油另外一定要想清楚你最擅长的东西那才是就业的利器", 1),
    ("你真没资格说话当初干吗赖上她现在开始觉得处处不满意了", 1),
]

print("\n测试结果:")
print("-" * 60)
correct = 0
for text, expected in test_cases:
    predictions, confidences, _ = evaluator.predict([[0, text]])
    pred = predictions[0]
    result = "垃圾邮件" if pred == 0 else "正常邮件"
    expected_str = "垃圾邮件" if expected == 0 else "正常邮件"
    status = "✅" if pred == expected else "❌"
    if pred == expected:
        correct += 1
    print(f"{status} 预测: {result} (置信度: {confidences[0]:.3f}) | 期望: {expected_str}")
    print(f"   文本: {text[:50]}...")

print("-" * 60)
print(f"\n准确率: {correct}/{len(test_cases)} = {correct/len(test_cases)*100:.1f}%")

# 对比原始模型
print("\n" + "=" * 60)
print("对比原始模型")
print("=" * 60)

original_evaluator = SpamFilterEvaluator()
try:
    original_evaluator.load_model('trained_spam_filter_model.pth')
    print("✓ 原始模型加载成功")
    
    print("\n原始模型测试工作通知类邮件:")
    work_tests = [
        ("明天上午十点会议室开会讨论项目进度请准时参加", 1),
        ("关于本周技术分享会的通知请大家准时参加学习交流", 1),
    ]
    
    for text, expected in work_tests:
        predictions, confidences, _ = original_evaluator.predict([[0, text]])
        pred = predictions[0]
        result = "垃圾邮件" if pred == 0 else "正常邮件"
        status = "✅" if pred == expected else "❌"
        print(f"{status} {text[:40]}... -> {result}")
        
except Exception as e:
    print(f"原始模型加载失败: {e}")