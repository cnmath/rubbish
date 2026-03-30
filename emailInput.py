import pickle
import re

def read_chinese_output(filepath):
    """读取 chineseoutput.txt 文件 - 修复版本"""
    data = []
    
    # 尝试多种编码
    encodings = ['gbk', 'gb2312', 'gb18030', 'utf-8']
    
    lines = None
    used_encoding = None
    
    for encoding in encodings:
        try:
            with open(filepath, 'r', encoding=encoding) as f:
                lines = f.readlines()
            used_encoding = encoding
            print(f"成功使用 {encoding} 编码读取文件")
            break
        except UnicodeDecodeError:
            continue
    
    if lines is None:
        # 如果都失败，使用二进制模式
        with open(filepath, 'rb') as f:
            raw = f.read()
            text = raw.decode('utf-8', errors='ignore')
            lines = text.splitlines()
        print("使用 UTF-8 (忽略错误) 模式读取")
    
    print(f"总行数: {len(lines)}")
    
    spam_count = 0
    normal_count = 0
    error_count = 0
    
    for line_num, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        
        # 分割标签和文本
        # 格式可能是: "0\t文本" 或 "0 文本"
        parts = None
        for sep in ['\t', ' ', ',', '|']:
            if sep in line:
                parts = line.split(sep, 1)  # 只分割一次
                break
        
        if parts and len(parts) == 2:
            label_str = parts[0].strip()
            text = parts[1].strip()
            
            # 检查标签是否为数字
            if label_str in ['0', '1']:
                label = int(label_str)
                data.append([label, text])
                if label == 0:
                    spam_count += 1
                else:
                    normal_count += 1
            else:
                # 标签不是数字，可能格式有问题
                error_count += 1
                if error_count <= 5:
                    print(f"警告: 行{line_num} 标签格式错误: {label_str}")
                # 尝试从文本中判断
                if any(kw in text for kw in ['免费', '赢取', '中奖', '优惠', '促销']):
                    data.append([0, text])
                    spam_count += 1
                else:
                    data.append([1, text])
                    normal_count += 1
        else:
            # 没有标签，默认为正常邮件
            error_count += 1
            if error_count <= 5:
                print(f"警告: 行{line_num} 无法解析: {line[:50]}")
            data.append([1, line])
            normal_count += 1
    
    print(f"\n解析结果:")
    print(f"  总样本数: {len(data)}")
    print(f"  垃圾邮件(0): {spam_count}")
    print(f"  正常邮件(1): {normal_count}")
    print(f"  垃圾邮件比例: {spam_count/len(data)*100:.2f}%")
    
    if error_count > 0:
        print(f"  解析错误行数: {error_count}")
    
    return data

def generate_data():
    """生成训练和测试数据"""
    print("=" * 60)
    print("开始生成数据...")
    print("=" * 60)
    
    # 读取训练数据
    print("\n处理训练数据...")
    train_data = read_chinese_output('chineseoutput.txt')
    
    # 保存训练数据
    with open('data_input.pkl', 'wb') as f:
        pickle.dump(train_data, f)
    print(f"\n训练数据已保存: data_input.pkl ({len(train_data)} 条)")
    
    # 读取测试数据
    print("\n处理测试数据...")
    try:
        test_data = read_chinese_output('email_test_input.txt')
        
        # 保存测试数据
        with open('data_test.pkl', 'wb') as f:
            pickle.dump(test_data, f)
        print(f"\n测试数据已保存: data_test.pkl ({len(test_data)} 条)")
    except FileNotFoundError:
        print("测试文件 email_test_input.txt 不存在")
    
    print("\n" + "=" * 60)
    print("数据生成完成！")
    print("=" * 60)

if __name__ == "__main__":
    generate_data()