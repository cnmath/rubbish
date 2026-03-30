import pickle
import re
import chardet

def detect_encoding(filepath):
    """检测文件编码"""
    with open(filepath, 'rb') as f:
        raw_data = f.read(10000)  # 读取前10000字节
        result = chardet.detect(raw_data)
        return result['encoding']

def read_with_encoding(filepath, encodings=None):
    """尝试多种编码读取文件"""
    if encodings is None:
        encodings = ['utf-8', 'gbk', 'gb2312', 'gb18030', 'latin-1', 'cp936']
    
    for encoding in encodings:
        try:
            with open(filepath, 'r', encoding=encoding) as f:
                lines = f.readlines()
            print(f"成功使用 {encoding} 编码读取文件")
            return lines, encoding
        except UnicodeDecodeError:
            continue
    
    # 如果都失败，使用二进制模式读取并忽略错误
    with open(filepath, 'rb') as f:
        raw_data = f.read()
        text = raw_data.decode('utf-8', errors='ignore')
        lines = text.splitlines()
    print("使用 UTF-8 (忽略错误) 模式读取")
    return lines, 'utf-8-ignore'

def check_chineseoutput():
    """检查 chineseoutput.txt 文件"""
    print("=" * 60)
    print("检查 chineseoutput.txt")
    print("=" * 60)
    
    # 检测编码
    encoding = detect_encoding('chineseoutput.txt')
    print(f"检测到编码: {encoding}")
    
    # 读取文件
    lines, used_encoding = read_with_encoding('chineseoutput.txt')
    print(f"实际使用编码: {used_encoding}")
    print(f"总行数: {len(lines)}")
    
    spam_count = 0
    normal_count = 0
    unknown_count = 0
    error_lines = []
    
    # 统计所有行
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        
        # 检查格式：可能是 "标签\t文本" 或 "标签 文本"
        parts = None
        for sep in ['\t', ' ', ',', '|']:
            if sep in line:
                parts = line.split(sep)
                break
        
        if parts and len(parts) >= 2:
            label = parts[0].strip()
            text = ' '.join(parts[1:])
            
            if label in ['0', '1']:
                if label == '0':
                    spam_count += 1
                else:
                    normal_count += 1
            else:
                unknown_count += 1
                if len(error_lines) < 10:
                    error_lines.append((i+1, line[:80]))
        else:
            unknown_count += 1
            if len(error_lines) < 10:
                error_lines.append((i+1, line[:80]))
    
    print(f"\n统计结果:")
    print(f"  垃圾邮件(0): {spam_count}")
    print(f"  正常邮件(1): {normal_count}")
    print(f"  未知格式: {unknown_count}")
    
    if error_lines:
        print(f"\n格式异常示例 (前10个):")
        for line_num, line in error_lines:
            print(f"  行{line_num}: {line}")
    
    # 显示正常格式的示例
    print(f"\n正常格式示例:")
    sample_count = 0
    for line in lines:
        if sample_count >= 5:
            break
        line = line.strip()
        if not line:
            continue
        
        parts = None
        for sep in ['\t', ' ', ',', '|']:
            if sep in line:
                parts = line.split(sep)
                break
        
        if parts and len(parts) >= 2:
            label = parts[0].strip()
            if label in ['0', '1']:
                text = ' '.join(parts[1:])[:80]
                print(f"  标签={label}, 文本={text}...")
                sample_count += 1
    
    return lines, spam_count, normal_count

def check_emailInput():
    """检查 emailInput.py 生成的数据"""
    print("\n" + "=" * 60)
    print("检查 emailInput.py 生成的数据")
    print("=" * 60)
    
    # 检查训练数据
    try:
        with open('data_input.pkl', 'rb') as f:
            train_data = pickle.load(f)
        print(f"data_input.pkl 加载成功，样本数: {len(train_data)}")
        
        spam_count = 0
        normal_count = 0
        for d in train_data:
            if isinstance(d, (list, tuple)) and len(d) > 0:
                if d[0] == 0:
                    spam_count += 1
                elif d[0] == 1:
                    normal_count += 1
        
        print(f"  垃圾邮件(0): {spam_count}")
        print(f"  正常邮件(1): {normal_count}")
        
        # 显示前5个样本
        print("\n前5个样本:")
        for i, sample in enumerate(train_data[:5]):
            if isinstance(sample, list) and len(sample) > 0:
                label = sample[0]
                text = ' '.join(str(x) for x in sample[1:3])[:80]
                print(f"  {i+1}. 标签={label}, 文本={text}...")
            else:
                print(f"  {i+1}. 格式异常: {sample}")
                
    except FileNotFoundError:
        print("data_input.pkl 不存在")
    except Exception as e:
        print(f"加载 data_input.pkl 失败: {e}")
    
    # 检查测试数据
    try:
        with open('data_test.pkl', 'rb') as f:
            test_data = pickle.load(f)
        print(f"\ndata_test.pkl 加载成功，样本数: {len(test_data)}")
        
        spam_count = 0
        normal_count = 0
        for d in test_data:
            if isinstance(d, (list, tuple)) and len(d) > 0:
                if d[0] == 0:
                    spam_count += 1
                elif d[0] == 1:
                    normal_count += 1
        
        print(f"  垃圾邮件(0): {spam_count}")
        print(f"  正常邮件(1): {normal_count}")
    except FileNotFoundError:
        print("data_test.pkl 不存在")
    except Exception as e:
        print(f"加载 data_test.pkl 失败: {e}")

def fix_data_format():
    """修复数据格式问题"""
    print("\n" + "=" * 60)
    print("修复数据格式")
    print("=" * 60)
    
    # 读取 chineseoutput.txt
    lines, encoding = read_with_encoding('chineseoutput.txt')
    
    fixed_data = []
    spam_count = 0
    normal_count = 0
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # 尝试多种分隔符
        parts = None
        for sep in ['\t', ' ', ',', '|']:
            if sep in line:
                parts = line.split(sep)
                break
        
        if parts and len(parts) >= 2:
            label = parts[0].strip()
            text = ' '.join(parts[1:]).strip()
            
            # 确保标签正确
            if label in ['0', '1']:
                label_int = int(label)
                fixed_data.append([label_int, text])
                if label_int == 0:
                    spam_count += 1
                else:
                    normal_count += 1
            elif '垃圾' in label or 'spam' in label.lower() or '广告' in label:
                fixed_data.append([0, text])
                spam_count += 1
            elif '正常' in label or 'ham' in label.lower() or '工作' in label:
                fixed_data.append([1, text])
                normal_count += 1
            else:
                # 无法判断，默认正常邮件
                fixed_data.append([1, line])
                normal_count += 1
        else:
            # 没有标签，检查内容是否包含垃圾邮件特征
            spam_keywords = ['免费', '赢取', '中奖', '优惠', '折扣', '促销', '赚钱', '投资', '理财']
            if any(kw in line for kw in spam_keywords):
                fixed_data.append([0, line])
                spam_count += 1
            else:
                fixed_data.append([1, line])
                normal_count += 1
    
    print(f"修复后数据:")
    print(f"  总样本数: {len(fixed_data)}")
    print(f"  垃圾邮件: {spam_count}")
    print(f"  正常邮件: {normal_count}")
    print(f"  垃圾邮件比例: {spam_count/len(fixed_data)*100:.2f}%")
    
    # 保存修复后的数据 (UTF-8编码)
    with open('chineseoutput_fixed.txt', 'w', encoding='utf-8') as f:
        for label, text in fixed_data:
            f.write(f"{label}\t{text}\n")
    
    print("\n修复后的数据已保存到: chineseoutput_fixed.txt")
    
    # 同时生成 pickle 格式
    with open('data_input_fixed.pkl', 'wb') as f:
        pickle.dump(fixed_data, f)
    
    print("修复后的 pickle 数据已保存到: data_input_fixed.pkl")
    
    # 显示一些示例
    print("\n垃圾邮件示例:")
    spam_samples = [d for d in fixed_data if d[0] == 0][:5]
    for i, (label, text) in enumerate(spam_samples):
        print(f"  {i+1}. {text[:80]}...")
    
    print("\n正常邮件示例:")
    normal_samples = [d for d in fixed_data if d[0] == 1][:5]
    for i, (label, text) in enumerate(normal_samples):
        print(f"  {i+1}. {text[:80]}...")
    
    return fixed_data

def check_test_data():
    """检查测试数据"""
    print("\n" + "=" * 60)
    print("检查测试数据")
    print("=" * 60)
    
    try:
        # 检测编码
        encoding = detect_encoding('email_test_input.txt')
        print(f"email_test_input.txt 编码: {encoding}")
        
        lines, used_encoding = read_with_encoding('email_test_input.txt')
        print(f"总行数: {len(lines)}")
        
        # 统计前20行
        print("\n前10行内容:")
        for i, line in enumerate(lines[:10]):
            line = line.strip()
            if line:
                print(f"  {i+1}. {line[:100]}")
                
    except FileNotFoundError:
        print("email_test_input.txt 不存在")

if __name__ == "__main__":
    # 先检查
    lines, spam, normal = check_chineseoutput()
    check_emailInput()
    check_test_data()
    
    # 如果垃圾邮件数量为0，修复数据
    if spam == 0 and normal > 0:
        print("\n" + "=" * 60)
        print("检测到没有垃圾邮件样本，开始修复数据...")
        print("=" * 60)
        fixed_data = fix_data_format()
        
        print("\n" + "=" * 60)
        print("请使用修复后的数据重新训练模型:")
        print("1. 将 chineseoutput_fixed.txt 重命名为 chineseoutput.txt")
        print("2. 或者修改 emailInput.py 读取 chineseoutput_fixed.txt")
        print("=" * 60)