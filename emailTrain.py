import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
import re
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
import seaborn as sns
from datetime import datetime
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

# 设置中文字体
try:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
except:
    plt.rcParams['axes.unicode_minus'] = False


class AdvancedMultiGranularGNNTopicModel(nn.Module):
    """先进的多粒度图神经网络增强主题模型 - 增加正则化"""

    def __init__(self, vocab_size, num_topics, hidden_dim=64,
                 gnn_layers=1, attention_heads=4, dropout=0.7):  # 减少层数，增加dropout
        super().__init__()

        self.vocab_size = vocab_size
        self.num_topics = num_topics
        self.hidden_dim = hidden_dim

        # 词嵌入层 - 增加dropout
        self.word_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        nn.init.xavier_uniform_(self.word_embedding.weight)
        self.embed_dropout = nn.Dropout(0.3)

        # 图神经网络组件 - 减少层数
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

        # 分类器 - 简化
        self.classifier = nn.Sequential(
            nn.Linear(num_topics, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)  # 减少一层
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

    def build_vocabulary_graph(self, texts, vocabulary, window_size=2):
        """构建词汇共现图"""
        print("构建词汇共现图...")

        word_to_idx = {word: idx for idx, word in enumerate(vocabulary)}
        n_words = len(vocabulary)

        from scipy import sparse
        cooccurrence = sparse.lil_matrix((n_words, n_words), dtype=np.float32)

        for doc in tqdm(texts, desc="处理文档"):
            words = doc.split()
            valid_indices = [word_to_idx[word] for word in words if word in word_to_idx]

            for i, idx1 in enumerate(valid_indices):
                start = max(0, i - window_size)
                end = min(len(valid_indices), i + window_size + 1)

                for j in range(start, end):
                    if i != j:
                        idx2 = valid_indices[j]
                        distance = abs(i - j)
                        weight = 1.0 / (distance + 1)
                        cooccurrence[idx1, idx2] += weight

        cooccurrence = cooccurrence + cooccurrence.T

        edge_index = []
        edge_attr = []

        nonzero_values = cooccurrence.data
        if len(nonzero_values) > 0:
            cooccurrence_threshold = np.percentile(nonzero_values, 80)
        else:
            cooccurrence_threshold = 0.1

        cooccurrence_coo = cooccurrence.tocoo()

        for i, j, weight in zip(cooccurrence_coo.row, cooccurrence_coo.col, cooccurrence_coo.data):
            if weight > cooccurrence_threshold and i != j:
                edge_index.extend([[i, j], [j, i]])
                edge_attr.extend([weight, weight])

        if not edge_index:
            for i in range(min(100, n_words)):
                for j in range(i + 1, min(i + 4, n_words)):
                    edge_index.extend([[i, j], [j, i]])
                    edge_attr.extend([0.1, 0.1])

        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)

        print(f"图构建完成: {len(edge_attr)} 条边, {n_words} 个节点")
        return edge_index, edge_attr

    def precompute_graph_features(self, texts, vocabulary):
        """预计算图特征"""
        print("预计算图特征...")

        edge_index, edge_attr = self.build_vocabulary_graph(texts, vocabulary)

        graph_data = Data(
            x=self.word_embedding(torch.arange(len(vocabulary), dtype=torch.long)),
            edge_index=edge_index,
            edge_attr=edge_attr,
            num_nodes=len(vocabulary)
        )

        with torch.no_grad():
            self.eval()
            x, edge_index, edge_weight = graph_data.x, graph_data.edge_index, graph_data.edge_attr

            for i, (gcn_layer, norm_layer) in enumerate(zip(self.gcn_layers, self.gcn_norms)):
                residual = x
                x = gcn_layer(x, edge_index, edge_weight)
                x = norm_layer(x)
                if i < len(self.gcn_layers) - 1:
                    x = F.gelu(x)
                    x = self.dropout(x)
                    x = x + residual

            graph_features = x.detach()
            self.train()

        print("图特征预计算完成")
        return graph_features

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


class AdvancedGraphEnhancedSpamFilter:
    """先进的GNN增强垃圾邮件过滤器 - 增加数据增强"""

    def __init__(self, vocab_size=1000, num_topics=6, hidden_dim=64,
                 learning_rate=0.0003, max_seq_length=100, class_weight=None):
        self.vocab_size = vocab_size
        self.num_topics = num_topics
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.max_seq_length = max_seq_length
        self.class_weight = class_weight

        self.model = None
        self.vectorizer = None
        self.vocabulary = None
        self.word_to_idx = None
        self.graph_features = None
        self.training_history = []

    def _tokenize(self, text):
        """中文分词"""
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

    def _augment_text(self, text, label):
        """数据增强"""
        augmented = [text]
        
        if label == 1:  # 正常邮件增强
            # 随机替换日期
            dates = ["明天", "后天", "本周五", "下周一", "今天下午", "明天上午", "下周三"]
            for date in dates[:2]:
                if random.random() > 0.7:
                    augmented.append(text + f" {date}")
            
            # 随机添加地点
            places = ["会议室A", "会议室B", "线上会议", "培训室"]
            for place in places[:2]:
                if random.random() > 0.7:
                    augmented.append(text + f" {place}")
        
        elif label == 0:  # 垃圾邮件增强
            # 随机添加金额
            amounts = ["万元", "千元", "现金大奖", "丰厚礼品"]
            for amount in amounts[:2]:
                if random.random() > 0.7:
                    augmented.append(text + f" {amount}")
            
            # 随机添加链接文字
            links = ["点击这里", "立即领取", "马上注册"]
            for link in links[:2]:
                if random.random() > 0.7:
                    augmented.append(text + f" {link}")
        
        return augmented

    def prepare_text_data(self, data_entries, augment=False):
        """准备文本数据 - 可选数据增强"""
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
                if augment:
                    # 数据增强
                    label = entry[0] if isinstance(entry, list) and len(entry) > 0 and str(entry[0]).strip() in ['0', '1'] else 1
                    aug_texts = self._augment_text(text, label)
                    for aug_text in aug_texts:
                        texts.append(aug_text)
                        valid_indices.append(idx)
                else:
                    texts.append(text)
                    valid_indices.append(idx)

        print(f"处理了 {len(texts)} 个有效文本样本")
        return texts, valid_indices

    def extract_labels(self, data_entries):
        """从数据中提取标签 - 平衡权重"""
        labels = []
        cleaned_entries = []

        for entry in data_entries:
            if not entry:
                continue

            if isinstance(entry, (list, tuple)):
                first_element = str(entry[0]).strip()
                if first_element in ['0', '1']:
                    label = int(first_element)
                else:
                    label = 1
                labels.append(label)
                cleaned_entries.append(entry)
            else:
                labels.append(1)
                cleaned_entries.append([entry])

        spam_count = labels.count(0)
        normal_count = labels.count(1)
        print(f"标签分布: 垃圾邮件={spam_count}, 正常邮件={normal_count}")
        print(f"垃圾邮件比例: {spam_count / len(labels):.2%}")

        # 平衡类别权重
        if self.class_weight is None:
            total = len(labels)
            if spam_count > 0 and normal_count > 0:
                # 使用更平衡的权重
                spam_weight = 1.0
                normal_weight = spam_count / normal_count if spam_count > normal_count else 1.0
                # 归一化
                spam_weight = spam_weight / (spam_weight + normal_weight) * 2
                normal_weight = normal_weight / (spam_weight + normal_weight) * 2
            else:
                spam_weight = 1.0
                normal_weight = 1.0
            
            self.class_weight = torch.tensor([spam_weight, normal_weight], dtype=torch.float)
            print(f"平衡类别权重: 垃圾邮件={self.class_weight[0]:.2f}, 正常邮件={self.class_weight[1]:.2f}")

        return cleaned_entries, labels

    def build_vocabulary(self, texts):
        """构建词汇表 - 减小词汇表大小"""
        print("构建词汇表...")

        count_vectorizer = CountVectorizer(
            max_features=self.vocab_size,
            token_pattern=r'\b\w+\b',
            min_df=3,  # 提高最小文档频率，减少稀疏特征
            max_df=0.8
        )

        count_vectorizer.fit(texts)
        
        self.vocabulary = np.array(count_vectorizer.get_feature_names_out())
        self.word_to_idx = {word: idx for idx, word in enumerate(self.vocabulary)}
        self.vectorizer = count_vectorizer

        print(f"词汇表构建完成: {len(self.vocabulary)} 个词")
        print(f"词汇示例: {list(self.vocabulary[:30])}")

        return self.vocabulary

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

    def fit(self, train_entries, train_labels, epochs=20, batch_size=64, validation_split=0.25):
        """训练模型 - 增加正则化"""
        print("准备训练数据...")

        # 使用数据增强
        train_texts, valid_indices = self.prepare_text_data(train_entries, augment=True)
        filtered_labels = [train_labels[i] for i in valid_indices]

        if len(train_texts) == 0:
            raise ValueError("没有有效的训练文本数据")

        self.build_vocabulary(train_texts)

        self.model = AdvancedMultiGranularGNNTopicModel(
            vocab_size=len(self.vocabulary),
            num_topics=self.num_topics,
            hidden_dim=self.hidden_dim,
            gnn_layers=1,  # 减少GNN层数
            dropout=0.7    # 增加dropout
        )

        print("预计算图特征...")
        self.graph_features = self.model.precompute_graph_features(train_texts, self.vocabulary)

        train_sequences = self.texts_to_indices(train_texts)
        train_labels_tensor = torch.tensor(filtered_labels, dtype=torch.long)

        dataset_size = len(train_sequences)
        indices = torch.randperm(dataset_size)
        split = int(np.floor(validation_split * dataset_size))

        train_indices, val_indices = indices[split:], indices[:split]

        train_dataset = torch.utils.data.TensorDataset(
            train_sequences[train_indices],
            train_labels_tensor[train_indices]
        )
        val_dataset = torch.utils.data.TensorDataset(
            train_sequences[val_indices],
            train_labels_tensor[val_indices]
        )

        actual_batch_size = min(batch_size, len(train_dataset))
        if actual_batch_size < 2:
            actual_batch_size = 2

        train_loader = torch.utils.data.DataLoader(
            train_dataset, 
            batch_size=actual_batch_size, 
            shuffle=True,
            drop_last=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, 
            batch_size=actual_batch_size,
            drop_last=False
        )

        print(f"训练数据: {len(train_dataset)} 个样本, {len(train_loader)} 个batch")
        print(f"验证数据: {len(val_dataset)} 个样本")

        # 使用更小的学习率和更强的权重衰减
        optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-2)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss(weight=self.class_weight)

        print("开始训练...")
        self.model.train()

        best_val_acc = 0
        patience_counter = 0
        patience = 7

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [训练]")
            for batch_sequences, batch_labels in pbar:
                optimizer.zero_grad()

                logits, topic_dist, _ = self.model(batch_sequences, self.graph_features)

                classification_loss = criterion(logits, batch_labels)
                
                # 添加L2正则化
                l2_loss = 0
                for param in self.model.parameters():
                    l2_loss += torch.norm(param, 2)
                
                # 主题多样性损失
                topic_diversity_loss = -torch.mean(torch.sum(topic_dist * torch.log(topic_dist + 1e-8), dim=1))
                
                loss = classification_loss + 0.001 * l2_loss + 0.05 * topic_diversity_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                train_loss += loss.item()
                _, predicted = torch.max(logits, 1)
                train_correct += (predicted == batch_labels).sum().item()
                train_total += batch_labels.size(0)

                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{train_correct / train_total:.4f}'
                })

            # 验证阶段
            self.model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0
            val_spam_correct = 0
            val_normal_correct = 0
            val_spam_total = 0
            val_normal_total = 0

            with torch.no_grad():
                for batch_sequences, batch_labels in val_loader:
                    logits, topic_dist, _ = self.model(batch_sequences, self.graph_features)
                    loss = criterion(logits, batch_labels)

                    val_loss += loss.item()
                    _, predicted = torch.max(logits, 1)
                    val_correct += (predicted == batch_labels).sum().item()
                    val_total += batch_labels.size(0)
                    
                    spam_mask = (batch_labels == 0)
                    normal_mask = (batch_labels == 1)
                    val_spam_correct += (predicted[spam_mask] == batch_labels[spam_mask]).sum().item()
                    val_spam_total += spam_mask.sum().item()
                    val_normal_correct += (predicted[normal_mask] == batch_labels[normal_mask]).sum().item()
                    val_normal_total += normal_mask.sum().item()

            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            train_acc = train_correct / train_total
            val_acc = val_correct / val_total
            val_spam_acc = val_spam_correct / val_spam_total if val_spam_total > 0 else 0
            val_normal_acc = val_normal_correct / val_normal_total if val_normal_total > 0 else 0

            scheduler.step()

            self.training_history.append({
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'train_acc': train_acc,
                'val_acc': val_acc,
                'val_spam_acc': val_spam_acc,
                'val_normal_acc': val_normal_acc,
                'lr': optimizer.param_groups[0]['lr']
            })

            print(f"Epoch {epoch + 1}:")
            print(f"  训练损失: {avg_train_loss:.4f}, 训练准确率: {train_acc:.4f}")
            print(f"  验证损失: {avg_val_loss:.4f}, 验证准确率: {val_acc:.4f}")
            print(f"  验证 - 垃圾邮件准确率: {val_spam_acc:.4f}, 正常邮件准确率: {val_normal_acc:.4f}")
            print(f"  学习率: {optimizer.param_groups[0]['lr']:.6f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(self.model.state_dict(), 'best_spam_model.pth')
                print(f"  ✓ 保存最佳模型 (验证准确率: {val_acc:.4f})")
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"早停触发")
                break

        self.model.load_state_dict(torch.load('best_spam_model.pth'))
        self._plot_training_curves()

        return self

    def _plot_training_curves(self):
        """绘制训练曲线"""
        if not self.training_history:
            return

        epochs = [x['epoch'] for x in self.training_history]
        train_losses = [x['train_loss'] for x in self.training_history]
        val_losses = [x['val_loss'] for x in self.training_history]
        train_accs = [x['train_acc'] for x in self.training_history]
        val_accs = [x['val_acc'] for x in self.training_history]
        val_spam_accs = [x.get('val_spam_acc', 0) for x in self.training_history]
        val_normal_accs = [x.get('val_normal_acc', 0) for x in self.training_history]

        plt.figure(figsize=(15, 5))

        plt.subplot(1, 3, 1)
        plt.plot(epochs, train_losses, 'b-', label='训练损失', linewidth=2)
        plt.plot(epochs, val_losses, 'r-', label='验证损失', linewidth=2)
        plt.xlabel('训练轮次')
        plt.ylabel('损失值')
        plt.title('训练和验证损失曲线')
        plt.grid(True, alpha=0.3)
        plt.legend()

        plt.subplot(1, 3, 2)
        plt.plot(epochs, train_accs, 'b-', label='训练准确率', linewidth=2)
        plt.plot(epochs, val_accs, 'r-', label='验证准确率', linewidth=2)
        plt.plot(epochs, val_spam_accs, 'g--', label='垃圾邮件准确率', linewidth=1.5, alpha=0.7)
        plt.plot(epochs, val_normal_accs, 'm--', label='正常邮件准确率', linewidth=1.5, alpha=0.7)
        plt.xlabel('训练轮次')
        plt.ylabel('准确率')
        plt.title('训练和验证准确率曲线')
        plt.grid(True, alpha=0.3)
        plt.legend()

        plt.subplot(1, 3, 3)
        lrs = [x['lr'] for x in self.training_history]
        plt.plot(epochs, lrs, 'g-', label='学习率', linewidth=2)
        plt.xlabel('训练轮次')
        plt.ylabel('学习率')
        plt.title('学习率变化曲线')
        plt.grid(True, alpha=0.3)
        plt.legend()

        plt.tight_layout()
        plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("训练曲线已保存: training_curves.png")

    def _get_chinese_stop_words(self):
        """中文停用词表"""
        return ['的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '这个', '那个']

    def save_model(self, filepath):
        """保存模型"""
        model_data = {
            'model_state_dict': self.model.state_dict() if self.model else None,
            'vocabulary': self.vocabulary,
            'word_to_idx': self.word_to_idx,
            'vectorizer': self.vectorizer,
            'graph_features': self.graph_features,
            'training_history': self.training_history,
            'config': {
                'vocab_size': self.vocab_size,
                'num_topics': self.num_topics,
                'hidden_dim': self.hidden_dim,
                'max_seq_length': self.max_seq_length
            }
        }
        torch.save(model_data, filepath)
        print(f"模型已保存到: {filepath}")


def train_spam_filter():
    """训练垃圾邮件过滤器的主函数"""
    print("=" * 70)
    print("开始训练先进的多粒度图神经网络垃圾邮件过滤模型...")
    print("=" * 70)

    try:
        with open('data_input.pkl', 'rb') as f:
            train_data = pickle.load(f)
        print(f"成功加载训练数据: {len(train_data)} 条样本")
        
        spam = sum(1 for d in train_data if d[0] == 0)
        normal = sum(1 for d in train_data if d[0] == 1)
        print(f"标签分布: 垃圾邮件={spam}, 正常邮件={normal}")
        
    except FileNotFoundError:
        print("错误: 数据文件 data_input.pkl 不存在")
        print("请先运行 emailInput.py 生成数据")
        return

    # 使用更小的模型和更强的正则化
    spam_filter = AdvancedGraphEnhancedSpamFilter(
        vocab_size=800,      # 减小词汇表
        num_topics=4,        # 减少主题数
        hidden_dim=32,       # 减小隐藏层
        learning_rate=0.0003, # 降低学习率
        max_seq_length=80    # 减小序列长度
    )

    print("\n正在提取训练数据标签...")
    train_entries, train_labels = spam_filter.extract_labels(train_data)

    print("\n开始训练模型...")
    spam_filter.fit(
        train_entries=train_entries,
        train_labels=train_labels,
        epochs=20,
        batch_size=64,
        validation_split=0.25
    )

    spam_filter.save_model('trained_spam_filter_model.pth')

    print("\n" + "=" * 70)
    print("🎉 模型训练完成！")
    print("📁 模型已保存为: trained_spam_filter_model.pth")
    print("📊 训练曲线已保存为: training_curves.png")
    print("=" * 70)

    return spam_filter


if __name__ == "__main__":
    try:
        model = train_spam_filter()
    except Exception as e:
        print(f"训练过程中出错: {e}")
        import traceback
        traceback.print_exc()