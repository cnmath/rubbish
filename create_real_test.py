# create_real_test.py
import pickle

# 真实的正常邮件示例
real_normal_emails = [
    [1, '各位同事，本周五下午2点在会议室A召开项目进度会议，请准时参加'],
    [1, '关于年终总结报告的提交通知，请各部门于12月20日前完成'],
    [1, '技术分享会通知：明天下午3点，主题是深度学习在NLP中的应用'],
    [1, '人力资源部通知：下周一新员工入职培训，请相关同事做好准备'],
    [1, '财务部提醒：本月报销截止日期为25日，请及时提交'],
]

# 真实的垃圾邮件示例
real_spam_emails = [
    [0, '恭喜您获得万元大奖！请点击链接领取'],
    [0, '您的账户存在风险，请立即验证身份信息'],
    [0, '免费领取独家优惠券，限时抢购'],
]

real_test_data = real_normal_emails + real_spam_emails

with open('data_test_real.pkl', 'wb') as f:
    pickle.dump(real_test_data, f)

print(f"真实测试集已保存: {len(real_test_data)} 条样本")