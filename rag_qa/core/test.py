# -*- coding:utf-8 -*-
"""
测试 DashScope API 连接
"""
from openai import OpenAI

# 从配置文件读取配置
import configparser
import os

# 获取当前文件所在目录
current_file_path = os.path.abspath(__file__)
current_dir_path = os.path.dirname(current_file_path)
# print(f'current_dir_path--》{current_dir_path}')  # rag_qa/core 目录

# 获取 rag_qa 目录
rag_qa_path = os.path.dirname(current_dir_path)
# print(f'rag_qa_path--》{rag_qa_path}')  # rag_qa 目录

# 获取 Edu 目录（项目根目录）
edu_path = os.path.dirname(rag_qa_path)
# print(f'edu_path--》{edu_path}')  # Edu 目录

# 拼接配置文件路径：Edu/config.ini
config_file_path = os.path.join(edu_path, 'config.ini')
print(f'配置文件路径：{config_file_path}')

# 读取配置
config = configparser.ConfigParser()
with open(config_file_path, 'r', encoding='utf-8') as fp:
    config.read_file(fp)

# 获取 LLM 配置
model_name = config.get('llm', 'model', fallback='qwen-plus')
api_key = config.get('llm', 'dashscope_api_key', fallback='')
base_url = config.get('llm', 'dashscope_base_url', fallback='https://dashscope.aliyuncs.com/compatible-mode/v1')

print("=" * 80)
print("DashScope API 连接测试")
print("=" * 80)
print(f"模型名称：{model_name}")
print(f"API Key: {api_key[:10]}...{api_key[-5:] if len(api_key) > 15 else ''}")
print(f"Base URL: {base_url}")
print("=" * 80)

try:
    # 创建客户端
    client = OpenAI(
        api_key=api_key,
        base_url=base_url
    )
    
    print("\n✓ 客户端创建成功")
    
    # 发送测试请求
    print("\n正在发送测试请求...")
    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "你是一个有用的助手。"},
            {"role": "user", "content": "你好，请用一句话介绍你自己。"},
        ],
        temperature=0.7
    )
    
    print("\n✓ API 调用成功！")
    print("=" * 80)
    print(f"返回结果：{completion.choices[0].message.content}")
    print("=" * 80)
    print(f"使用的模型：{completion.model}")
    print(f"Token 使用：输入={completion.usage.prompt_tokens}, 输出={completion.usage.completion_tokens}")
    print("=" * 80)
    
except Exception as e:
    print("\n✗ API 调用失败！")
    print("=" * 80)
    print(f"错误类型：{type(e).__name__}")
    print(f"错误信息：{str(e)}")
    print("=" * 80)
    
    # 如果是 HTTP 错误，打印详细信息
    if hasattr(e, 'status_code'):
        print(f"HTTP 状态码：{e.status_code}")
    
    # 提供可能的解决方案
    print("\n可能的原因：")
    print("1. API Key 无效或已过期")
    print("2. 模型名称不正确（尝试使用 qwen-turbo, qwen-plus, qwen-max）")
    print("3. Base URL 地址不正确")
    print("4. 网络连接问题")
    print("5. API Key 余额不足")
    print("\n建议：")
    print("- 检查阿里云百炼控制台的 API Key 是否有效")
    print("- 确认可用的模型列表：https://help.aliyun.com/zh/dashscope/")
    print("- 尝试修改 config.ini 中的 model 参数为 qwen-plus 或 qwen-turbo")
