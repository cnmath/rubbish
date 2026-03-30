import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
import re
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import sys
import os
import random

# 尝试导入结巴分词
try:
    import jieba
    JIEBA_AVAILABLE = True
    print("结巴分词已加载")
except ImportError:
    JIEBA_AVAILABLE = False
    print("警告: 结巴分词未安装，将使用字符级分词")
    print("建议运行: pip install jieba")

warnings.filterwarnings('ignore')

# 设置中文字体 - 改进版
try:
    plt.rcParams['font.sans-serif'] = [
        'WenQuanYi Micro Hei',
        'WenQuanYi Zen Hei', 
        'Noto Sans CJK SC',
        'Noto Sans CJK TC',
        'SimHei',
        'DejaVu Sans'
    ]
    plt.rcParams['axes.unicode_minus'] = False
    print("中文字体设置成功")
except Exception as e:
    print(f"字体设置警告: {e}")
    plt.rcParams['axes.unicode_minus'] = False


class AdvancedMultiGranularGNNTopicModel(nn.Module):
    """先进的多粒度图神经网络增强主题模型 - 与训练版本一致"""

    def __init__(self, vocab_size, num_topics, hidden_dim=32,  # 改为32
                 gnn_layers=1, attention_heads=4, dropout=0.7):  # gnn_layers=1, dropout=0.7
        super().__init__()

        self.vocab_size = vocab_size
        self.num_topics = num_topics
        self.hidden_dim = hidden_dim

        # 词嵌入层
        self.word_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        nn.init.xavier_uniform_(self.word_embedding.weight)
        self.embed_dropout = nn.Dropout(0.3)

        # 图神经网络组件
        self.gcn_layers = nn.ModuleList()
        self.gcn_norms = nn.ModuleList()
        for i in range(gnn_layers):
            self.gcn_layers.append(GCNConv(hidden_dim, hidden_dim))
            self.gcn_norms.append(nn.LayerNorm(hidden_dim))

        # 多头注意力机制
        self.word_attention = nn.MultiheadAttention(
            hidden_dim, attention_heads, dropout=dropout, batch_first=True)

        # 主题建模层 - 简化
        self.topic_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2, eps=1e-5, momentum=0.1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim, eps=1e-5, momentum=0.1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_topics)
        )

        # 分类器 - 简化版本
        self.classifier = nn.Sequential(
            nn.Linear(num_topics, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)
        )

        # 初始化偏置
        with torch.no_grad():
            self.classifier[-1].bias[0] = 0.0
            self.classifier[-1].bias[1] = 0.0

        # 主题词分布解码器
        self.topic_word_decoder = nn.Linear(num_topics, vocab_size)

        # 正则化
        self.dropout = nn.Dropout(dropout)

        print(f"高级模型初始化: vocab_size={vocab_size}, num_topics={num_topics}, hidden_dim={hidden_dim}")

    def forward(self, text_indices, graph_features=None):
        """前向传播"""
        batch_size, seq_len = text_indices.shape

        word_embeddings = self.word_embedding(text_indices)
        word_embeddings = self.embed_dropout(word_embeddings)

        if graph_features is not None:
            batch_graph_features = graph_features[text_indices]
        else:
            batch_graph_features = torch.zeros_like(word_embeddings)

        word_attended, attention_weights = self.word_attention(
            word_embeddings, word_embeddings, word_embeddings)

        combined_features = word_attended + 0.3 * batch_graph_features
        combined_features = self.dropout(combined_features)

        document_features = combined_features.mean(dim=1)

        topic_logits = self.topic_encoder(document_features)
        topic_dist = F.softmax(topic_logits, dim=-1)

        logits = self.classifier(topic_dist)

        return logits, topic_dist, attention_weights

    def get_topic_words(self, vocabulary, top_k=10):
        """获取每个主题的关键词"""
        with torch.no_grad():
            topic_word_weights = self.topic_word_decoder.weight.t()
            topic_words = {}

            for topic_idx in range(self.num_topics):
                weights = topic_word_weights[topic_idx]
                top_indices = torch.topk(weights, top_k).indices.cpu().numpy()
                words = [vocabulary[idx] for idx in top_indices]
                topic_words[topic_idx] = words

            return topic_words


def create_diverse_test_set(num_samples=1000):
    """创建多样化的测试集"""
    print("\n创建多样化测试集...")
    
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
        "请各位同事查收附件中的会议纪要",
        "下周工作计划安排，请各部门提交",
        "季度总结会议通知，请准时参加",
        "新员工入职培训安排",
        "年度绩效考核通知",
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
        "恭喜您被选为幸运用户，领取丰厚礼品",
        "您的会员资格即将到期，请续费",
        "独家内部消息，股市暴涨机会",
        "轻松在家兼职，日赚千元",
        "您的快递已滞留，请点击查看",
    ]
    
    # 填充变量
    times = ["9", "10", "14", "15", "16"]
    places = ["会议室A", "会议室B", "会议室C", "线上会议"]
    projects = ["AI", "大数据", "云计算", "移动端", "前端重构"]
    themes = ["技术分享", "项目评审", "年度总结", "季度规划", "安全培训"]
    activities = ["培训", "交流会", "研讨会", "座谈会", "讲座"]
    days = ["周一", "周二", "周三", "周四", "周五"]
    reports = ["周报", "月报", "季度报告", "年度总结", "项目报告"]
    dates = ["12月20日", "12月25日", "1月5日", "1月10日", "1月15日"]
    topics = ["深度学习", "机器学习", "自然语言处理", "计算机视觉", "大模型技术"]
    events = ["新员工入职培训", "绩效考核", "员工体检", "团建活动", "技术沙龙"]
    
    amounts = ["万元", "千元", "百元", "现金大奖", "丰厚礼品", "iPhone"]
    prizes = ["一等奖", "特等奖", "幸运奖", "参与奖", "超级大奖"]
    links = ["链接", "网址", "这里", "下方", "马上"]
    accounts = ["银行", "支付宝", "微信", "信用卡", "PayPal"]
    products = ["优惠券", "代金券", "会员资格", "积分", "礼品卡"]
    
    test_data = []
    
    # 生成正常邮件
    for _ in range(num_samples // 2):
        template = random.choice(normal_templates)
        try:
            text = template.format(
                time=random.choice(times),
                place=random.choice(places),
                project=random.choice(projects),
                theme=random.choice(themes),
                activity=random.choice(activities),
                day=random.choice(days),
                meeting=random.choice(["项目进度", "技术评审", "需求讨论", "方案评审", "代码审查"]),
                report=random.choice(reports),
                date=random.choice(dates),
                topic=random.choice(topics),
                event=random.choice(events)
            )
        except KeyError:
            # 如果模板有缺失字段，使用简单版本
            text = template.split("{")[0] if "{" in template else template
        test_data.append([1, text])
    
    # 生成垃圾邮件
    for _ in range(num_samples // 2):
        template = random.choice(spam_templates)
        try:
            text = template.format(
                amount=random.choice(amounts),
                prize=random.choice(prizes),
                link=random.choice(links),
                account=random.choice(accounts),
                product=random.choice(products)
            )
        except KeyError:
            text = template.split("{")[0] if "{" in template else template
        test_data.append([0, text])
    
    random.shuffle(test_data)
    return test_data


class SpamFilterEvaluator:
    """垃圾邮件过滤器评估器"""

    def __init__(self):
        self.model = None
        self.vocabulary = None
        self.word_to_idx = None
        self.graph_features = None
        self.max_seq_length = 128

    def _tokenize(self, text):
        """中文分词 - 与训练脚本一致"""
        if JIEBA_AVAILABLE:
            words = jieba.cut(text)
            return ' '.join(words)
        else:
            return ' '.join(list(text))

    def _enhanced_text_cleaning(self, text):
        """增强文本清洗"""
        text = re.sub(r'http\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'[^\w\u4e00-\u9fff\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def prepare_text_data(self, data_entries):
        """准备文本数据 - 添加分词处理"""
        texts = []
        valid_indices = []

        for idx, entry in enumerate(data_entries):
            if isinstance(entry, (list, tuple)) and len(entry) > 0:
                text_parts = []
                for i, part in enumerate(entry):
                    if i == 0 and str(part).strip() in ['0', '1']:
                        continue
                    text_parts.append(str(part))
                text = ' '.join(text_parts)
            elif isinstance(entry, str):
                text = entry
            else:
                text = str(entry)

            text = self._enhanced_text_cleaning(text)
            text = self._tokenize(text)

            if text and len(text) >= 3:
                texts.append(text)
                valid_indices.append(idx)

        print(f"处理了 {len(texts)} 个有效测试样本")
        return texts, valid_indices

    def load_model(self, filepath):
        """加载训练好的模型"""
        print(f"正在加载模型: {filepath}")
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"模型文件不存在: {filepath}")

        try:
            model_data = torch.load(filepath, map_location='cpu', weights_only=False)
        except Exception as e:
            print(f"torch.load 失败: {e}")
            try:
                model_data = torch.load(filepath, map_location='cpu', pickle_module=pickle)
            except Exception as e2:
                print(f"备用加载也失败: {e2}")
                with open(filepath, 'rb') as f:
                    model_data = pickle.load(f)

        # 恢复配置 - 使用训练时的配置
        if 'config' not in model_data:
            config = {
                'vocab_size': len(model_data.get('vocabulary', [])),
                'num_topics': 4,
                'hidden_dim': 32,
                'max_seq_length': 80
            }
        else:
            config = model_data['config']
        
        vocab_size = config.get('vocab_size', len(model_data.get('vocabulary', [])))
        num_topics = config.get('num_topics', 4)
        hidden_dim = config.get('hidden_dim', 32)
        self.max_seq_length = config.get('max_seq_length', 80)

        # 恢复数据
        self.vocabulary = model_data['vocabulary']
        self.word_to_idx = model_data['word_to_idx']
        
        # 处理 graph_features
        if 'graph_features' in model_data and model_data['graph_features'] is not None:
            if isinstance(model_data['graph_features'], np.ndarray):
                self.graph_features = torch.tensor(model_data['graph_features'], dtype=torch.float)
            else:
                self.graph_features = model_data['graph_features']
        else:
            self.graph_features = None
            print("警告: 未找到图特征，可能影响预测效果")

        # 重新初始化模型 - 使用与训练一致的参数
        self.model = AdvancedMultiGranularGNNTopicModel(
            vocab_size=len(self.vocabulary),
            num_topics=num_topics,
            hidden_dim=hidden_dim,
            gnn_layers=1,
            dropout=0.7
        )

        # 加载权重
        if 'model_state_dict' in model_data and model_data['model_state_dict']:
            self.model.load_state_dict(model_data['model_state_dict'])
        else:
            raise ValueError("模型状态字典不存在")
        
        self.model.eval()
        print(f"模型加载成功!")
        print(f"词汇表大小: {len(self.vocabulary)}")
        print(f"主题数量: {num_topics}")
        print(f"隐藏层维度: {hidden_dim}")

    def texts_to_indices(self, texts):
        """将文本转换为索引序列"""
        sequences = []

        for text in texts:
            words = text.split()
            indices = []
            for word in words:
                if word in self.word_to_idx:
                    indices.append(self.word_to_idx[word])
                if len(indices) >= self.max_seq_length:
                    break

            if len(indices) < self.max_seq_length:
                indices.extend([0] * (self.max_seq_length - len(indices)))
            else:
                indices = indices[:self.max_seq_length]

            sequences.append(indices)

        return torch.tensor(sequences, dtype=torch.long)

    def extract_labels(self, data_entries):
        """从数据中提取标签"""
        labels = []
        valid_entries = []

        for idx, entry in enumerate(data_entries):
            if not entry:
                continue

            if isinstance(entry, (list, tuple)):
                first_element = str(entry[0]).strip()
                if first_element in ['0', '1']:
                    label = int(first_element)
                    labels.append(label)
                    valid_entries.append(entry)
                else:
                    labels.append(1)
                    valid_entries.append(entry)
            else:
                labels.append(1)
                valid_entries.append([entry])

        spam_count = labels.count(0)
        normal_count = labels.count(1)
        print(f"测试集标签分布: 垃圾邮件={spam_count}, 正常邮件={normal_count}")
        
        if spam_count == 0:
            print("警告: 测试集中没有垃圾邮件样本")

        return labels, valid_entries

    def predict(self, test_entries):
        """预测"""
        if self.model is None:
            raise ValueError("模型尚未加载")

        self.model.eval()
        
        _, cleaned_entries = self.extract_labels(test_entries)
        
        test_texts, valid_indices = self.prepare_text_data(cleaned_entries)

        if len(test_texts) == 0:
            print("警告: 没有有效的测试文本")
            return [1] * len(test_entries), [0.5] * len(test_entries), [np.zeros(self.model.num_topics) for _ in range(len(test_entries))]

        test_sequences = self.texts_to_indices(test_texts)

        predictions = []
        confidence_scores = []
        topic_distributions = []

        with torch.no_grad():
            batch_size = 32
            for i in range(0, len(test_sequences), batch_size):
                batch_end = min(i + batch_size, len(test_sequences))
                batch_sequences = test_sequences[i:batch_end]

                if self.graph_features is not None:
                    logits, topic_dist, _ = self.model(batch_sequences, self.graph_features)
                else:
                    logits, topic_dist, _ = self.model(batch_sequences)

                probs = F.softmax(logits, dim=-1)
                confidences, preds = torch.max(probs, 1)

                predictions.extend(preds.cpu().numpy())
                confidence_scores.extend(confidences.cpu().numpy())
                topic_distributions.extend(topic_dist.cpu().numpy())

        predictions = np.array(predictions)
        confidence_scores = np.array(confidence_scores)
        
        all_predictions = np.ones(len(test_entries), dtype=np.int32)
        all_confidence_scores = np.zeros(len(test_entries), dtype=np.float32)
        all_topic_distributions = [np.zeros(self.model.num_topics) for _ in range(len(test_entries))]

        for idx, valid_idx in enumerate(valid_indices):
            if valid_idx < len(all_predictions):
                all_predictions[valid_idx] = predictions[idx]
                all_confidence_scores[valid_idx] = confidence_scores[idx]
                all_topic_distributions[valid_idx] = topic_distributions[idx]

        return all_predictions, all_confidence_scores, all_topic_distributions

    def evaluate(self, test_entries, true_labels):
        """评估模型性能 - 处理单类别测试集"""
        print("正在评估模型...")
        predictions, confidences, topic_dists = self.predict(test_entries)

        min_len = min(len(predictions), len(true_labels))
        predictions = predictions[:min_len]
        true_labels = true_labels[:min_len]
        confidences = confidences[:min_len]

        accuracy = accuracy_score(true_labels, predictions)
        
        unique_true = np.unique(true_labels)
        unique_pred = np.unique(predictions)
        
        if len(unique_true) == 1 or len(unique_pred) == 1:
            precision = 0.0
            recall = 0.0
            f1 = 0.0
            print("\n注意: 测试集只有单一类别，精确率/召回率/F1分数无法计算")
        else:
            precision = precision_score(true_labels, predictions, zero_division=0)
            recall = recall_score(true_labels, predictions, zero_division=0)
            f1 = f1_score(true_labels, predictions, zero_division=0)
        
        cm = confusion_matrix(true_labels, predictions)
        
        print("\n" + "=" * 60)
        print("模型评估结果")
        print("=" * 60)
        print(f"准确率 (Accuracy):  {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        if len(unique_true) > 1 and len(unique_pred) > 1:
            print(f"精确率 (Precision): {precision:.4f} ({precision*100:.2f}%)")
            print(f"召回率 (Recall):    {recall:.4f} ({recall*100:.2f}%)")
            print(f"F1分数:            {f1:.4f} ({f1*100:.2f}%)")
        
        print(f"\n混淆矩阵:")
        if cm.shape == (2, 2):
            print(f"               预测垃圾邮件  预测正常邮件")
            print(f"真实垃圾邮件      {cm[0,0]:>6}        {cm[0,1]:>6}")
            print(f"真实正常邮件      {cm[1,0]:>6}        {cm[1,1]:>6}")
            
            tn, fp, fn, tp = cm.ravel()
            print(f"\n详细指标:")
            print(f"真负例(TN): {tn}, 假正例(FP): {fp}")
            print(f"假负例(FN): {fn}, 真正例(TP): {tp}")
            
            if fp + tn > 0:
                fpr = fp / (fp + tn)
                print(f"假正率/误报率 (FPR): {fpr:.4f} ({fpr*100:.2f}%)")
            if fn + tp > 0:
                fnr = fn / (fn + tp)
                print(f"假负率/漏报率 (FNR): {fnr:.4f} ({fnr*100:.2f}%)")
            if tn + fp > 0:
                specificity = tn / (tn + fp)
                print(f"特异性/真负率: {specificity:.4f} ({specificity*100:.2f}%)")
        elif cm.shape == (1, 1):
            print(f"               预测垃圾邮件")
            print(f"真实垃圾邮件      {cm[0,0]:>6}")
        elif cm.shape == (1, 2):
            print(f"               预测垃圾邮件  预测正常邮件")
            print(f"真实垃圾邮件      {cm[0,0]:>6}        {cm[0,1]:>6}")

        if len(unique_true) > 1 and len(unique_pred) > 1:
            print(f"\n分类报告:")
            print(classification_report(true_labels, predictions, 
                                       target_names=['垃圾邮件', '正常邮件'],
                                       zero_division=0))

        self._plot_confusion_matrix(cm)
        self._plot_confidence_distribution(confidences, true_labels, predictions)

        return accuracy, precision, recall, f1, cm

    def _plot_confusion_matrix(self, cm):
        """绘制混淆矩阵"""
        plt.figure(figsize=(8, 6))
        
        if cm.shape == (1, 1):
            cm_display = np.zeros((2, 2), dtype=int)
            cm_display[0, 0] = cm[0, 0]
            labels = ['垃圾邮件', '正常邮件']
            annot_data = cm_display
        elif cm.shape == (1, 2):
            cm_display = np.zeros((2, 2), dtype=int)
            cm_display[0, 0] = cm[0, 0]
            cm_display[0, 1] = cm[0, 1]
            labels = ['垃圾邮件', '正常邮件']
            annot_data = cm_display
        else:
            annot_data = cm
            labels = ['垃圾邮件', '正常邮件']
        
        sns.heatmap(annot_data, annot=True, fmt='d', cmap='Blues',
                    xticklabels=labels,
                    yticklabels=labels,
                    annot_kws={'size': 16})
        plt.xlabel('预测标签', fontsize=12)
        plt.ylabel('真实标签', fontsize=12)
        plt.title('混淆矩阵 - 垃圾邮件分类', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('evaluation_confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("混淆矩阵已保存为: evaluation_confusion_matrix.png")
        plt.close()

    def _plot_confidence_distribution(self, confidences, true_labels, predictions):
        """绘制置信度分布"""
        confidences = np.array(confidences)
        true_labels = np.array(true_labels)
        predictions = np.array(predictions)
        
        plt.figure(figsize=(12, 5))
        
        correct_mask = (true_labels == predictions)
        correct_conf = confidences[correct_mask]
        incorrect_conf = confidences[~correct_mask]
        
        plt.subplot(1, 2, 1)
        if len(correct_conf) > 0:
            plt.hist(correct_conf, bins=20, alpha=0.7, label=f'正确预测 (n={len(correct_conf)})', color='green')
        if len(incorrect_conf) > 0:
            plt.hist(incorrect_conf, bins=20, alpha=0.7, label=f'错误预测 (n={len(incorrect_conf)})', color='red')
        plt.xlabel('置信度', fontsize=12)
        plt.ylabel('频数', fontsize=12)
        plt.title('预测置信度分布', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        spam_conf = confidences[true_labels == 0] if len(true_labels[true_labels == 0]) > 0 else []
        normal_conf = confidences[true_labels == 1] if len(true_labels[true_labels == 1]) > 0 else []
        
        box_data = []
        labels = []
        if len(spam_conf) > 0:
            box_data.append(spam_conf)
            labels.append(f'垃圾邮件\n(n={len(spam_conf)})')
        if len(normal_conf) > 0:
            box_data.append(normal_conf)
            labels.append(f'正常邮件\n(n={len(normal_conf)})')
        
        if box_data:
            bp = plt.boxplot(box_data, labels=labels, patch_artist=True)
            colors = ['lightcoral', 'lightgreen']
            for i, box in enumerate(bp['boxes']):
                if i < len(colors):
                    box.set_facecolor(colors[i])
        
        plt.ylabel('置信度', fontsize=12)
        plt.title('各类别置信度分布', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('confidence_distribution.png', dpi=300, bbox_inches='tight')
        print("置信度分布图已保存为: confidence_distribution.png")
        plt.close()

    def topic_analysis(self, top_k=10):
        """主题分析"""
        if self.model is None:
            raise ValueError("模型尚未加载")

        topic_words = self.model.get_topic_words(self.vocabulary, top_k=top_k)

        print("\n" + "=" * 60)
        print("主题分析结果")
        print("=" * 60)

        for topic_idx, words in topic_words.items():
            print(f"\n主题 {topic_idx + 1}:")
            print(f"  关键词: {', '.join(words)}")
        
        with open('topic_analysis.txt', 'w', encoding='utf-8') as f:
            f.write("主题分析结果\n")
            f.write("=" * 60 + "\n")
            for topic_idx, words in topic_words.items():
                f.write(f"\n主题 {topic_idx + 1}:\n")
                f.write(f"  关键词: {', '.join(words)}\n")
        print("\n主题分析已保存到: topic_analysis.txt")

        return topic_words

    def practical_demo(self, test_cases=None):
        """实际应用演示"""
        if test_cases is None:
            test_cases = [
                {'text': '免费赢取百万奖金立即点击领取限时优惠不要错过最后机会', 'expected': 0, 'description': '典型促销垃圾邮件'},
                {'text': '明天上午十点会议室开会讨论项目进度请准时参加', 'expected': 1, 'description': '正常工作邮件'},
                {'text': '您的银行账户出现异常需要立即验证密码安全请点击链接', 'expected': 0, 'description': '金融诈骗垃圾邮件'},
                {'text': '关于本周技术分享会的通知请大家准时参加学习交流', 'expected': 1, 'description': '正常通知邮件'},
                {'text': '赚钱机会高收益零风险投资立即注册获取独家商机', 'expected': 0, 'description': '商业推广垃圾邮件'},
                {'text': '紧急！您的账户存在风险，请立即验证身份信息', 'expected': 0, 'description': '紧急诈骗垃圾邮件'},
                {'text': '团队建设活动报名通知，请感兴趣的同学回复确认', 'expected': 1, 'description': '正常团队活动邮件'},
            ]

        print("\n" + "=" * 60)
        print("实际应用演示 - 垃圾邮件实时检测")
        print("=" * 60)

        correct_predictions = 0
        total_cases = len(test_cases)

        for i, case in enumerate(test_cases, 1):
            test_entry = [[0, case['text']]]
            predictions, confidences, topic_dists = self.predict(test_entry)

            result = predictions[0] if len(predictions) > 0 else 1
            confidence = confidences[0] if len(confidences) > 0 else 0.5

            is_correct = result == case['expected']
            if is_correct:
                correct_predictions += 1

            status_icon = "✅" if is_correct else "❌"
            prediction_text = "🚫 垃圾邮件" if result == 0 else "✅ 正常邮件"
            expected_text = "🚫 垃圾邮件" if case['expected'] == 0 else "✅ 正常邮件"

            print(f"\n{status_icon} 案例 {i}: {case['description']}")
            print(f"📝 文本: {case['text'][:60]}{'...' if len(case['text']) > 60 else ''}")
            print(f"🔍 预测: {prediction_text} (置信度: {confidence:.3f})")
            print(f"🎯 真实: {expected_text}")
            
            if len(topic_dists) > 0 and len(topic_dists[0]) > 0:
                topic_idx = np.argmax(topic_dists[0])
                print(f"📚 主要主题: {topic_idx + 1}")
            print("-" * 50)

        demo_accuracy = correct_predictions / total_cases if total_cases > 0 else 0
        print(f"\n🎯 演示准确率: {demo_accuracy:.1%} ({correct_predictions}/{total_cases})")

        return demo_accuracy


def evaluate_spam_filter():
    """评估垃圾邮件过滤器的主函数"""
    print("=" * 70)
    print("先进的多粒度图神经网络垃圾邮件过滤模型 - 评估系统")
    print("=" * 70)

    evaluator = SpamFilterEvaluator()

    model_path = 'trained_spam_filter_model.pth'
    if not os.path.exists(model_path):
        print(f"错误: 未找到训练好的模型文件 '{model_path}'")
        print("请先运行 emailTrain.py 训练模型")
        return None, 0, 0
    
    try:
        evaluator.load_model(model_path)
    except Exception as e:
        print(f"加载模型失败: {e}")
        import traceback
        traceback.print_exc()
        return None, 0, 0

    # 创建1000条多样化测试数据
    print("\n" + "=" * 60)
    print("创建1000条多样化测试数据...")
    print("=" * 60)
    diverse_test_data = create_diverse_test_set(1000)
    
    print(f"\n多样化测试数据统计:")
    spam_count = sum(1 for d in diverse_test_data if d[0] == 0)
    normal_count = sum(1 for d in diverse_test_data if d[0] == 1)
    print(f"  垃圾邮件: {spam_count}")
    print(f"  正常邮件: {normal_count}")
    
    # 评估多样化测试数据
    print("\n" + "=" * 60)
    print("评估多样化测试数据 (1000条)")
    print("=" * 60)
    test_labels, cleaned_test_data = evaluator.extract_labels(diverse_test_data)
    accuracy, precision, recall, f1, cm = evaluator.evaluate(cleaned_test_data, test_labels)

    # 同时加载原有的测试数据
    test_data_path = 'data_test_balanced.pkl'
    if not os.path.exists(test_data_path):
        test_data_path = 'data_test.pkl'
    
    if os.path.exists(test_data_path):
        try:
            with open(test_data_path, 'rb') as f:
                original_test_data = pickle.load(f)
            print(f"\n成功加载原测试数据: {len(original_test_data)} 条样本")
            
            print("\n" + "=" * 60)
            print("评估原测试数据")
            print("=" * 60)
            test_labels_orig, cleaned_test_data_orig = evaluator.extract_labels(original_test_data)
            accuracy_orig, precision_orig, recall_orig, f1_orig, cm_orig = evaluator.evaluate(cleaned_test_data_orig, test_labels_orig)
        except Exception as e:
            print(f"加载测试数据失败: {e}")
            accuracy_orig = None
    else:
        accuracy_orig = None

    # 主题分析
    print("\n进行主题分析...")
    evaluator.topic_analysis(top_k=10)

    # 实际演示
    print("\n进行实际应用演示...")
    demo_accuracy = evaluator.practical_demo()

    # 总结报告
    print("\n" + "=" * 70)
    print("🎉 模型评估完成！")
    print("=" * 70)
    print(f"📊 多样化测试集准确率 (1000条): {accuracy:.2%}")
    if accuracy_orig is not None:
        print(f"📊 原测试集准确率: {accuracy_orig:.2%}")
    print(f"🎯 演示集准确率: {demo_accuracy:.2%}")
    if f1 > 0:
        print(f"📈 F1分数: {f1:.4f}")
    print("\n📁 生成的文件:")
    print("   - evaluation_confusion_matrix.png  (混淆矩阵)")
    print("   - confidence_distribution.png      (置信度分布)")
    print("   - topic_analysis.txt               (主题分析)")
    print("=" * 70)

    return evaluator