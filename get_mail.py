# -*- coding: utf-8 -*-
import poplib
import base64
from email.parser import Parser
from email.header import decode_header
from email.utils import parseaddr

user_account = '13630804174@163.com'
password = 'BDiNaKDnJBDm78SC'  # 使用授权码而不是密码
debuggerForGetMailInformation = True


def get_email_content(server, i):
    try:
        rsp, msgLines, msgSize = server.retr(i + 1)
        msg_content = b'\r\n'.join(msgLines).decode('utf-8', errors='ignore')
        msg = Parser().parsestr(msg_content)
        return msg
    except Exception as e:
        print(f"获取邮件内容失败: {e}")
        return None


def parser_subject(msg):
    subject = msg['Subject']
    if subject:
        value, charset = decode_header(subject)[0]
        if charset:
            try:
                value = value.decode(charset)
            except:
                value = value.decode('utf-8', errors='ignore')
        print(f'邮件主题： {value}')
        return value
    return "无主题"


def parser_address(msg):
    from_header = msg['From']
    if from_header:
        hdr, addr = parseaddr(from_header)
        name, charset = decode_header(hdr)[0]
        if charset and isinstance(name, bytes):
            try:
                name = name.decode(charset)
            except:
                name = name.decode('utf-8', errors='ignore')
        if debuggerForGetMailInformation:
            print(f'发送人邮箱名称: {name}，发送人邮箱地址: {addr}')
        return addr
    return "未知发件人"


def parser_content(msg, file):
    try:
        if msg.is_multipart():
            for part in msg.get_payload():
                content_type = part.get_content_type()
                if content_type == 'text/plain':
                    payload = part.get_payload(decode=True)
                    if payload:
                        charset = part.get_content_charset() or 'utf-8'
                        try:
                            text = payload.decode(charset, errors='ignore')
                        except:
                            text = payload.decode('utf-8', errors='ignore')
                        # 清理文本
                        text = ' '.join(text.split())
                        file.write('0\t' + text + '\n')
                        return text
        else:
            payload = msg.get_payload(decode=True)
            if payload:
                charset = msg.get_content_charset() or 'utf-8'
                try:
                    text = payload.decode(charset, errors='ignore')
                except:
                    text = payload.decode('utf-8', errors='ignore')
                text = ' '.join(text.split())
                file.write('0\t' + text + '\n')
                return text
    except Exception as e:
        print(f"解析内容失败: {e}")
    return ""


def get_all_email():
    try:
        # 邮件服务器地址
        pop3_server = 'pop.163.com'

        # 开始连接到服务器
        server = poplib.POP3_SSL(pop3_server, 995)
        server.set_debuglevel(1)

        # 打印POP3服务器的欢迎文字
        print(server.getwelcome().decode('utf8', errors='ignore'))

        # 身份验证
        server.user(user_account)
        server.pass_(password)

        print("登录成功！")

        # 获取邮件列表
        rsp, msg_list, rsp_siz = server.list()
        print(f'邮件总数： {len(msg_list)}')

        file = open('email_test_input.txt', 'w', encoding='utf-8')
        email_count = 0

        for i in range(len(msg_list)):
            print(f"正在处理第 {i + 1} 封邮件...")
            message = get_email_content(server, i)
            if message:
                parser_subject(message)
                parser_address(message)
                parser_content(message, file)
                email_count += 1

        file.close()
        print(f"成功处理 {email_count} 封邮件")

        server.quit()

    except poplib.error_proto as e:
        print(f"POP3协议错误: {e}")
        print("请检查：")
        print("1. 用户名和密码（授权码）是否正确")
        print("2. POP3服务是否已开启")
        print("3. 网络连接是否正常")
    except Exception as e:
        print(f"发生错误: {e}")


if __name__ == "__main__":
    get_all_email()