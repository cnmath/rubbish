from flask import Flask, render_template, request, jsonify, session
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
import re
from datetime import datetime
import os
import uuid

# 尝试导入结巴分词
try:
    import jieba
    JIEBA_AVAILABLE = True
    print("结巴分词已加载")
except ImportError:
    JIEBA_AVAILABLE = False
    print("警告: 结巴分词未安装，将使用字符级分词")
    print("建议运行: pip install jieba")

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'


class AdvancedMultiGranularGNNTopicModelV1(nn.Module):
    """原始模型结构 (advanced_spam_filter_model.pth) - 3层GNN + 2层分类器"""
    def __init__(self, vocab_size, num_topics, hidden_dim=128,
                 gnn_layers=3, attention_heads=4, dropout=0.3):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_topics = num_topics
        self.hidden_dim = hidden_dim

        self.word_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        nn.init.xavier_uniform_(self.word_embedding.weight)

        self.gcn_layers = nn.ModuleList()
        self.gcn_norms = nn.ModuleList()
        for i in range(gnn_layers):
            self.gcn_layers.append(GCNConv(hidden_dim, hidden_dim))
            self.gcn_norms.append(nn.LayerNorm(hidden_dim))

        self.word_attention = nn.MultiheadAttention(
            hidden_dim, attention_heads, dropout=dropout, batch_first=True)

        self.topic_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_topics)
        )

        self.classifier = nn.Sequential(
            nn.Linear(num_topics, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)
        )

        self.topic_word_decoder = nn.Linear(num_topics, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text_indices, graph_features=None):
        batch_size, seq_len = text_indices.shape
        word_embeddings = self.word_embedding(text_indices)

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


class AdvancedMultiGranularGNNTopicModelV2(nn.Module):
    """微调模型结构 (trained_spam_filter_finetuned.pth) - 2层GNN + 3层分类器"""
    def __init__(self, vocab_size, num_topics, hidden_dim=64,
                 gnn_layers=2, attention_heads=4, dropout=0.5):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_topics = num_topics
        self.hidden_dim = hidden_dim

        self.word_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        nn.init.xavier_uniform_(self.word_embedding.weight)

        self.gcn_layers = nn.ModuleList()
        self.gcn_norms = nn.ModuleList()
        for i in range(gnn_layers):
            self.gcn_layers.append(GCNConv(hidden_dim, hidden_dim))
            self.gcn_norms.append(nn.LayerNorm(hidden_dim))

        self.word_attention = nn.MultiheadAttention(
            hidden_dim, attention_heads, dropout=dropout, batch_first=True)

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

        self.classifier = nn.Sequential(
            nn.Linear(num_topics, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2)
        )

        self.topic_word_decoder = nn.Linear(num_topics, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text_indices, graph_features=None):
        batch_size, seq_len = text_indices.shape
        word_embeddings = self.word_embedding(text_indices)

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


class AdvancedMultiGranularGNNTopicModelV3(nn.Module):
    """简化模型结构 (trained_spam_filter_model.pth) - 1层GNN + 2层分类器"""
    def __init__(self, vocab_size, num_topics, hidden_dim=32,
                 gnn_layers=1, attention_heads=4, dropout=0.7):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_topics = num_topics
        self.hidden_dim = hidden_dim

        self.word_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        nn.init.xavier_uniform_(self.word_embedding.weight)
        self.embed_dropout = nn.Dropout(0.3)

        self.gcn_layers = nn.ModuleList()
        self.gcn_norms = nn.ModuleList()
        for i in range(gnn_layers):
            self.gcn_layers.append(GCNConv(hidden_dim, hidden_dim))
            self.gcn_norms.append(nn.LayerNorm(hidden_dim))

        self.word_attention = nn.MultiheadAttention(
            hidden_dim, attention_heads, dropout=dropout, batch_first=True)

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

        self.classifier = nn.Sequential(
            nn.Linear(num_topics, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)
        )

        self.topic_word_decoder = nn.Linear(num_topics, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text_indices, graph_features=None):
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


# 全局变量
model = None
vocabulary = None
word_to_idx = None
graph_features = None
max_seq_length = 100
model_config = None
current_model_type = None


def tokenize(text):
    """中文分词"""
    if JIEBA_AVAILABLE:
        words = jieba.cut(text)
        return ' '.join(words)
    else:
        return ' '.join(list(text))


def enhanced_text_cleaning(text):
    """增强文本清洗"""
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^\w\u4e00-\u9fff\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def load_model_by_type(model_path, model_data):
    """根据模型特征选择正确的模型类"""
    global model, vocabulary, word_to_idx, graph_features, max_seq_length, model_config, current_model_type
    
    # 获取配置
    if 'config' in model_data:
        config = model_data['config']
        max_seq_length = config.get('max_seq_length', 100)
        num_topics = config.get('num_topics', 6)
        hidden_dim = config.get('hidden_dim', 64)
    else:
        max_seq_length = 100
        num_topics = 6
        hidden_dim = 64
    
    vocabulary = model_data['vocabulary']
    word_to_idx = model_data['word_to_idx']
    graph_features = model_data.get('graph_features')
    
    if graph_features is not None and isinstance(graph_features, np.ndarray):
        graph_features = torch.tensor(graph_features, dtype=torch.float)
    
    model_config = {
        'num_topics': num_topics,
        'hidden_dim': hidden_dim,
        'vocab_size': len(vocabulary),
        'max_seq_length': max_seq_length
    }
    
    # 根据词汇表大小和配置选择模型类型
    if len(vocabulary) > 900 and hidden_dim == 128:
        # V1: advanced_spam_filter_model.pth
        current_model_type = "V1 (原始大模型)"
        model = AdvancedMultiGranularGNNTopicModelV1(
            vocab_size=len(vocabulary),
            num_topics=num_topics,
            hidden_dim=hidden_dim,
            gnn_layers=3,
            dropout=0.3
        )
    elif len(vocabulary) > 500 and hidden_dim == 64:
        # V2: trained_spam_filter_finetuned.pth
        current_model_type = "V2 (微调模型)"
        model = AdvancedMultiGranularGNNTopicModelV2(
            vocab_size=len(vocabulary),
            num_topics=num_topics,
            hidden_dim=hidden_dim,
            gnn_layers=2,
            dropout=0.5
        )
    else:
        # V3: trained_spam_filter_model.pth
        current_model_type = "V3 (简化模型)"
        model = AdvancedMultiGranularGNNTopicModelV3(
            vocab_size=len(vocabulary),
            num_topics=num_topics,
            hidden_dim=hidden_dim,
            gnn_layers=1,
            dropout=0.7
        )
    
    # 加载权重
    model.load_state_dict(model_data['model_state_dict'])
    model.eval()
    
    return True


def load_model():
    """加载模型 - 尝试所有模型"""
    global model, vocabulary, word_to_idx, graph_features, max_seq_length, model_config
    
    model_candidates = [
        'advanced_spam_filter_model.pth',
        'trained_spam_filter_finetuned.pth',
        'trained_spam_filter_model.pth',
    ]
    
    print("\n" + "=" * 60)
    print("扫描模型文件...")
    print("=" * 60)
    
    for candidate in model_candidates:
        if os.path.exists(candidate):
            size_kb = os.path.getsize(candidate) / 1024
            print(f"  {candidate}: {size_kb:.1f} KB")
    
    print("=" * 60)
    
    for model_path in model_candidates:
        if not os.path.exists(model_path):
            continue
            
        print(f"\n尝试加载: {model_path}")
        
        try:
            model_data = torch.load(model_path, map_location='cpu', weights_only=False)
            
            vocab = model_data.get('vocabulary', [])
            vocab_size = len(vocab)
            
            if vocab_size < 100:
                print(f"  ⚠️ 词汇表太小 ({vocab_size}词)，跳过")
                continue
            
            print(f"  ✅ 词汇表大小: {vocab_size}")
            
            # 尝试加载
            if load_model_by_type(model_path, model_data):
                print(f"  ✅ 模型类型: {current_model_type}")
                print(f"  ✅ 主题数量: {model_config['num_topics']}")
                print(f"  ✅ 隐藏层维度: {model_config['hidden_dim']}")
                print(f"\n✅ 成功加载模型: {model_path}")
                return True
            else:
                print(f"  ❌ 模型类型匹配失败")
                
        except Exception as e:
            print(f"  ❌ 加载失败: {e}")
            continue
    
    print("\n❌ 所有模型加载失败")
    return False


def text_to_indices(text):
    """将文本转换为索引序列"""
    global word_to_idx, max_seq_length

    cleaned_text = enhanced_text_cleaning(text)
    cleaned_text = tokenize(cleaned_text)
    
    words = cleaned_text.split()
    indices = []
    
    for word in words:
        if word in word_to_idx:
            indices.append(word_to_idx[word])
        if len(indices) >= max_seq_length:
            break

    if len(indices) < max_seq_length:
        indices.extend([0] * (max_seq_length - len(indices)))
    else:
        indices = indices[:max_seq_length]

    return torch.tensor([indices], dtype=torch.long), cleaned_text


def save_to_text_file(original_text, prediction, confidence, main_topic):
    """保存结果到文本文件"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    result_label = "垃圾邮件" if prediction == 0 else "正常邮件"

    try:
        with open('textResult.txt', 'a', encoding='utf-8') as f:
            f.write(f"\n{'=' * 50}\n")
            f.write(f"检测时间: {timestamp}\n")
            f.write(f"结果: {result_label}\n")
            f.write(f"置信度: {confidence:.3f}\n")
            f.write(f"主要主题: 主题{main_topic + 1}\n")
            f.write(f"原文: {original_text}\n")
            f.write(f"{'=' * 50}\n")
    except Exception as e:
        print(f"保存结果失败: {e}")


# 启动时加载模型
model_loaded = load_model()


@app.route('/')
def index():
    """首页"""
    vocab_size = len(vocabulary) if vocabulary is not None else 0
    num_topics = model_config.get('num_topics', 0) if model_config else 0
    model_status = "loaded" if model is not None else "not_loaded"
    
    return render_template('index.html',
                           model_status=model_status,
                           vocab_size=vocab_size,
                           num_topics=num_topics)


@app.route('/predict', methods=['POST'])
def predict():
    """预测单条邮件"""
    if model is None:
        return jsonify({'success': False, 'error': '模型未加载'})

    data = request.get_json()
    text = data.get('text', '').strip()

    if not text:
        return jsonify({'success': False, 'error': '请输入邮件内容'})

    try:
        sequences, cleaned_text = text_to_indices(text)

        with torch.no_grad():
            logits, topic_dist, _ = model(sequences, graph_features)
            probs = F.softmax(logits, dim=-1)
            confidence, prediction = torch.max(probs, 1)

        pred_label = int(prediction.item())
        confidence_score = float(confidence.item())
        main_topic = int(torch.argmax(topic_dist[0]).item())
        main_topic_weight = float(topic_dist[0][main_topic].item())

        save_to_text_file(text, pred_label, confidence_score, main_topic)

        return jsonify({
            'success': True,
            'prediction': pred_label,
            'result_text': '垃圾邮件' if pred_label == 0 else '正常邮件',
            'result_icon': '🚫' if pred_label == 0 else '✅',
            'confidence': confidence_score,
            'main_topic': main_topic + 1,
            'main_topic_weight': main_topic_weight,
            'cleaned_text': cleaned_text[:200] + ('...' if len(cleaned_text) > 200 else ''),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """批量预测"""
    if model is None:
        return jsonify({'success': False, 'error': '模型未加载'})

    try:
        lines = []
        
        if request.files and 'file' in request.files:
            file = request.files['file']
            if file.filename == '':
                return jsonify({'success': False, 'error': '请选择文件'})
            content = file.read().decode('utf-8', errors='ignore')
            lines = content.split('\n')
        else:
            if not os.path.exists('email_test_input.txt'):
                return jsonify({'success': False, 'error': '未找到测试文件'})
            with open('email_test_input.txt', 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()

        results = []
        total_count = 0
        spam_count = 0

        for line in lines:
            line = line.strip()
            if not line:
                continue

            parts = line.split('\t', 1)
            text = parts[1] if len(parts) == 2 else line

            try:
                sequences, _ = text_to_indices(text)

                with torch.no_grad():
                    logits, _, _ = model(sequences, graph_features)
                    probs = F.softmax(logits, dim=-1)
                    confidence, prediction = torch.max(probs, 1)

                pred_label = prediction.item()
                if pred_label == 0:
                    spam_count += 1
                total_count += 1

                results.append({
                    'text': text[:100] + '...' if len(text) > 100 else text,
                    'prediction': pred_label,
                    'result_text': '垃圾邮件' if pred_label == 0 else '正常邮件',
                    'confidence': float(confidence.item())
                })
                
                if len(results) >= 10:
                    break
                    
            except Exception as e:
                print(f"处理行失败: {e}")
                continue

        spam_ratio = spam_count / total_count if total_count > 0 else 0

        return jsonify({
            'success': True,
            'total_count': total_count,
            'spam_count': spam_count,
            'normal_count': total_count - spam_count,
            'spam_ratio': spam_ratio,
            'results': results
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/reload_model', methods=['POST'])
def reload_model():
    """重新加载模型"""
    global model, vocabulary, word_to_idx, graph_features, max_seq_length, model_config
    
    success = load_model()
    
    if success:
        vocab_size = len(vocabulary) if vocabulary is not None else 0
        num_topics = model_config.get('num_topics', 0) if model_config else 0
        
        return jsonify({
            'success': True,
            'message': '模型加载成功',
            'vocab_size': vocab_size,
            'num_topics': num_topics,
            'model_type': current_model_type
        })
    else:
        return jsonify({
            'success': False,
            'message': '模型加载失败'
        })


@app.route('/model_status', methods=['GET'])
def model_status():
    """获取模型状态"""
    vocab_size = len(vocabulary) if vocabulary is not None else 0
    num_topics = model_config.get('num_topics', 0) if model_config else 0
    
    return jsonify({
        'loaded': model is not None,
        'vocab_size': vocab_size,
        'num_topics': num_topics,
        'model_type': current_model_type
    })


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("智能垃圾邮件过滤系统启动")
    print("=" * 60)
    print(f"模型状态: {'✅ 已加载' if model_loaded else '❌ 未加载'}")
    if model_loaded:
        print(f"模型类型: {current_model_type}")
        print(f"词汇表大小: {len(vocabulary)}")
        print(f"主题数量: {model_config.get('num_topics', 0)}")
        print(f"最大序列长度: {max_seq_length}")
    print("=" * 60)
    print("\n🌐 访问地址: http://localhost:5000")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)