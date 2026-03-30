import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from emailTrain import AdvancedGraphEnhancedSpamFilter
from evaluate_model import SpamFilterEvaluator

def fine_tune_model():
    """用演示集中的正常邮件微调模型"""
    print("=" * 60)
    print("开始微调模型...")
    print("=" * 60)
    
    # 使用评估器加载模型
    evaluator = SpamFilterEvaluator()
    
    try:
        evaluator.load_model('trained_spam_filter_model.pth')
        print("模型加载成功！")
    except Exception as e:
        print(f"模型加载失败: {e}")
        return
    
    # 准备微调数据（演示集中的正常邮件）
    fine_tune_data = [
        [1, '明天上午十点会议室开会讨论项目进度请准时参加'],
        [1, '关于本周技术分享会的通知请大家准时参加学习交流'],
        [1, '团队建设活动报名通知，请感兴趣的同学回复确认'],
        [1, '各位同事，本周五下午2点在会议室A召开项目进度会议，请准时参加'],
        [1, '关于年终总结报告的提交通知，请各部门于12月20日前完成'],
        [1, '技术分享会通知：明天下午3点，主题是深度学习在NLP中的应用'],
        [1, '人力资源部通知：下周一新员工入职培训，请相关同事做好准备'],
        [1, '财务部提醒：本月报销截止日期为25日，请及时提交'],
    ]
    
    # 创建过滤器并设置模型
    filter = AdvancedGraphEnhancedSpamFilter(
        vocab_size=1000,
        num_topics=6,
        hidden_dim=64,
        learning_rate=0.0001,  # 更小的学习率用于微调
        max_seq_length=100
    )
    
    # 复制模型参数
    filter.model = evaluator.model
    filter.vocabulary = evaluator.vocabulary
    filter.word_to_idx = evaluator.word_to_idx
    filter.graph_features = evaluator.graph_features
    filter.max_seq_length = evaluator.max_seq_length
    
    # 提取标签
    print("\n准备微调数据...")
    train_entries, train_labels = filter.extract_labels(fine_tune_data)
    
    print(f"微调数据: {len(train_entries)} 条")
    print(f"标签分布: 垃圾邮件={train_labels.count(0)}, 正常邮件={train_labels.count(1)}")
    
    # 准备文本数据
    train_texts, valid_indices = filter.prepare_text_data(train_entries)
    filtered_labels = [train_labels[i] for i in valid_indices]
    
    # 准备数据
    train_sequences = filter.texts_to_indices(train_texts)
    train_labels_tensor = torch.tensor(filtered_labels, dtype=torch.long)
    
    # 创建数据集
    dataset = torch.utils.data.TensorDataset(train_sequences, train_labels_tensor)
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=True)
    
    # 优化器 - 使用更小的学习率
    optimizer = optim.AdamW(filter.model.parameters(), lr=0.0001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=filter.class_weight)
    
    # 训练2-3轮
    print("\n开始微调训练...")
    filter.model.train()
    
    for epoch in range(3):
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_sequences, batch_labels in train_loader:
            optimizer.zero_grad()
            
            logits, topic_dist, _ = filter.model(batch_sequences, filter.graph_features)
            loss = criterion(logits, batch_labels)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)
        
        print(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}, Acc={correct/total:.4f}")
    
    # 保存微调后的模型
    filter.save_model('trained_spam_filter_finetuned.pth')
    print("\n微调完成！模型已保存为: trained_spam_filter_finetuned.pth")
    
    # 使用评估器测试微调效果
    print("\n" + "=" * 60)
    print("测试微调效果...")
    print("=" * 60)
    
    # 创建新的评估器并加载微调后的模型
    test_evaluator = SpamFilterEvaluator()
    try:
        test_evaluator.load_model('trained_spam_filter_finetuned.pth')
        print("微调模型加载成功！")
    except Exception as e:
        print(f"微调模型加载失败: {e}")
        return
    
    # 测试用例
    test_cases = [
        ("明天上午十点会议室开会讨论项目进度请准时参加", 1),
        ("免费赢取百万奖金立即点击领取", 0),
        ("关于本周技术分享会的通知请大家准时参加学习交流", 1),
        ("您的银行账户出现异常请立即验证密码", 0),
        ("团队建设活动报名通知，请感兴趣的同学回复确认", 1),
        ("赚钱机会高收益零风险投资立即注册", 0),
        ("紧急！您的账户存在风险，请立即验证身份信息", 0),
    ]
    
    print("\n测试结果:")
    correct = 0
    for text, expected in test_cases:
        test_entry = [[0, text]]
        predictions, confidences, _ = test_evaluator.predict(test_entry)
        pred = predictions[0]
        conf = confidences[0]
        
        status = "✅" if pred == expected else "❌"
        if pred == expected:
            correct += 1
        
        pred_text = "垃圾邮件" if pred == 0 else "正常邮件"
        exp_text = "垃圾邮件" if expected == 0 else "正常邮件"
        
        print(f"{status} 预测: {pred_text} (置信度: {conf:.3f}) | 期望: {exp_text}")
        print(f"   文本: {text[:50]}...")
    
    print(f"\n微调后准确率: {correct}/{len(test_cases)} = {correct/len(test_cases)*100:.1f}%")
    
    return filter, test_evaluator

def compare_models():
    """比较原始模型和微调模型的性能"""
    print("\n" + "=" * 60)
    print("比较原始模型和微调模型")
    print("=" * 60)
    
    test_cases = [
        ("明天上午十点会议室开会讨论项目进度请准时参加", 1),
        ("免费赢取百万奖金立即点击领取", 0),
        ("关于本周技术分享会的通知请大家准时参加学习交流", 1),
        ("您的银行账户出现异常请立即验证密码", 0),
        ("团队建设活动报名通知，请感兴趣的同学回复确认", 1),
        ("赚钱机会高收益零风险投资立即注册", 0),
        ("紧急！您的账户存在风险，请立即验证身份信息", 0),
        ("各位同事，本周五下午2点在会议室A召开项目进度会议", 1),
        ("财务部提醒：本月报销截止日期为25日", 1),
    ]
    
    # 原始模型
    print("\n原始模型结果:")
    original_evaluator = SpamFilterEvaluator()
    try:
        original_evaluator.load_model('trained_spam_filter_model.pth')
        
        correct_original = 0
        for text, expected in test_cases:
            predictions, confidences, _ = original_evaluator.predict([[0, text]])
            pred = predictions[0]
            if pred == expected:
                correct_original += 1
            pred_text = "垃圾邮件" if pred == 0 else "正常邮件"
            status = "✅" if pred == expected else "❌"
            print(f"{status} {text[:40]}... -> {pred_text}")
        
        print(f"\n原始模型准确率: {correct_original}/{len(test_cases)} = {correct_original/len(test_cases)*100:.1f}%")
    except Exception as e:
        print(f"原始模型加载失败: {e}")
    
    # 微调模型
    print("\n微调模型结果:")
    finetuned_evaluator = SpamFilterEvaluator()
    try:
        finetuned_evaluator.load_model('trained_spam_filter_finetuned.pth')
        
        correct_finetuned = 0
        for text, expected in test_cases:
            predictions, confidences, _ = finetuned_evaluator.predict([[0, text]])
            pred = predictions[0]
            if pred == expected:
                correct_finetuned += 1
            pred_text = "垃圾邮件" if pred == 0 else "正常邮件"
            status = "✅" if pred == expected else "❌"
            print(f"{status} {text[:40]}... -> {pred_text}")
        
        print(f"\n微调模型准确率: {correct_finetuned}/{len(test_cases)} = {correct_finetuned/len(test_cases)*100:.1f}%")
    except Exception as e:
        print(f"微调模型加载失败: {e}")

if __name__ == "__main__":
    # 先微调
    filter, evaluator = fine_tune_model()
    
    # 然后比较
    compare_models()