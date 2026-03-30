# fine_tune_work_emails.py
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from evaluate_model import SpamFilterEvaluator
from emailTrain import AdvancedGraphEnhancedSpamFilter

def create_work_email_dataset():
    """创建工作邮件数据集"""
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
        [1, "请各位同事查收附件中的会议纪要"],
        [1, "下周工作计划安排，请各部门提交"],
        [1, "季度总结会议通知，请准时参加"],
        [1, "年度绩效考核通知"],
        [1, "代码审查会议通知"],
    ]
    
    # 生成更多变体
    augmented = []
    for label, text in work_emails:
        augmented.append([label, text])
        # 添加一些简单变体
        if "开会" in text:
            augmented.append([label, text.replace("开会", "召开会议")])
        if "通知" in text:
            augmented.append([label, text.replace("通知", "提醒")])
    
    return augmented

def fine_tune():
    print("=" * 60)
    print("工作邮件微调")
    print("=" * 60)
    
    # 加载原始模型
    evaluator = SpamFilterEvaluator()
    evaluator.load_model('trained_spam_filter_model.pth')
    
    # 创建工作邮件数据集
    work_data = create_work_email_dataset()
    print(f"微调数据: {len(work_data)} 条工作邮件")
    
    # 创建过滤器
    filter = AdvancedGraphEnhancedSpamFilter(
        vocab_size=800,
        num_topics=4,
        hidden_dim=32,
        learning_rate=0.0001,
        max_seq_length=80
    )
    
    # 复制模型参数
    filter.model = evaluator.model
    filter.vocabulary = evaluator.vocabulary
    filter.word_to_idx = evaluator.word_to_idx
    filter.graph_features = evaluator.graph_features
    
    # 微调训练
    print("\n开始微调...")
    train_entries, train_labels = filter.extract_labels(work_data)
    
    filter.fit(
        train_entries=train_entries,
        train_labels=train_labels,
        epochs=5,
        batch_size=16,
        validation_split=0.1
    )
    
    # 保存微调后的模型
    filter.save_model('trained_spam_filter_work.pth')
    print("\n微调完成！模型已保存: trained_spam_filter_work.pth")
    
    return filter

if __name__ == "__main__":
    fine_tune()