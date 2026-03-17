# -*-coding:utf-8-*-
# core/strategy_selector.py 源码
# ======================== 板块1：导入依赖库与路径配置 ========================
# 导入sys和os库：用于修改Python模块搜索路径，确保能导入项目内的自定义模块
import sys, os
# 获取当前文件所在目录的绝对路径：__file__是当前脚本路径，abspath转绝对路径，dirname取目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 打印当前目录（注释保留）
# print(f'current_dir--》{current_dir}')
# 获取core文件所在的目录的绝对路径：当前目录的上一级（假设当前文件在rag_qa/core下）
rag_qa_path = os.path.dirname(current_dir)
# 打印rag_qa路径（注释保留）
# print(f'rag_qa_path--》{rag_qa_path}')
# 将rag_qa路径添加到Python模块搜索路径的首位：确保导入base等自定义模块
sys.path.insert(0, rag_qa_path)
# 获取根目录文件所在的绝对位置：rag_qa目录的上一级（项目根目录）
project_root = os.path.dirname(rag_qa_path)
# 将项目根目录添加到模块搜索路径：进一步确保所有自定义模块可导入
sys.path.insert(0, project_root)
# 导入 LangChain 提示模板：用于构建标准化的策略选择提示词模板
from langchain.prompts import PromptTemplate
# 导入日志和配置：base模块下的logger用于记录运行日志，Config用于读取项目配置（如API密钥、模型地址）
from base import logger, Config
# 导入 OpenAI 客户端：用于调用DashScope API（DashScope兼容OpenAI接口规范）
from openai import OpenAI

"""
该代码实现了一个检索策略智能选择器（StrategySelector 类），核心作用是接收用户的查询文本（query），
通过调用 DashScope（阿里云通义千问）大模型 API，结合预设的 4 种 RAG 检索增强策略的适用场景，
自动为用户查询匹配最优的检索策略（直接检索 / 假设问题检索 / 子查询检索 / 回溯问题检索），
为 RAG 系统的检索环节提供智能化的策略决策支持。
"""
# ======================== 板块2：定义StrategySelector核心类 ========================
# 定义检索策略选择器类：封装策略选择的全流程（初始化客户端、构建提示词、调用API、返回策略）
class StrategySelector:
    # ======================== 板块3：类初始化方法（__init__） ========================
    def __init__(self):
        # 初始化 OpenAI 客户端：适配DashScope API（使用阿里云API密钥和网关地址）
        # Config().DASHSCOPE_API_KEY：从配置文件读取DashScope的API密钥
        # Config().DASHSCOPE_BASE_URL：从配置文件读取DashScope的API网关地址
        self.client = OpenAI(api_key=Config().DASHSCOPE_API_KEY,
                             base_url=Config().DASHSCOPE_BASE_URL)
        # 获取策略选择提示模板：调用私有方法_get_strategy_prompt()，初始化提示词模板
        self.strategy_prompt_template = self._get_strategy_prompt()

    # ======================== 板块4：调用DashScope API的核心方法 ========================
    def call_dashscope(self, prompt):
        # 调用 DashScope API：接收提示词（prompt），调用大模型并返回响应结果
        try:
            # 创建聊天完成请求：调用OpenAI兼容的chat.completions.create接口
            completion = self.client.chat.completions.create(
                model=Config().LLM_MODEL,  # 从配置读取要使用的大模型名称（如通义千问-7B）
                messages=[
                    {"role": "system", "content": "你是一个有用的助手。"},  # 系统角色：定义大模型的行为
                    {"role": "user", "content": prompt},  # 用户角色：传入构建好的策略选择提示词
                ],
                temperature=0.1  # 温度系数：0.1表示生成结果高度确定，避免策略选择随机
            )
            # 打印API返回结果（注释保留，用于调试）
            # print(f'completion--》{completion}')
            # print('*'*80)
            # print(f'completion.choices -->{completion.choices }')
            # print('*'*80)
            # print(f'completion.choices[0].message -->{completion.choices[0].message}')
            # print('*' * 80)
            # print(f'completion.choices[0].message.content -->{completion.choices[0].message.content}')
            # 返回完成结果：若有返回结果则取第一个choices的content，否则默认返回"直接检索"
            return completion.choices[0].message.content if completion.choices else "直接检索"
        except Exception as e:
            # 记录 API 调用失败：将异常信息写入日志，便于排查问题
            logger.error(f"DashScope API 调用失败: {e}")
            # 默认返回直接检索：API调用失败时的兜底策略，保证RAG系统不中断
            return "直接检索"


    # ======================== 板块5：获取策略选择Prompt模板的私有方法 ========================
    def _get_strategy_prompt(self):
        #   定义类似私有方法，获取策略选择 Prompt 模板（原有注释保留）
        # 创建并返回PromptTemplate对象：构建标准化的策略选择提示词模板
        return PromptTemplate(
            # template参数：策略选择的核心提示词，包含4种检索策略的定义、适用场景、示例
            template="""
            你是一个智能助手，负责分析用户查询 {query}，并从以下四种检索增强策略中选择一个最适合的策略，直接返回策略名称，不需要解释过程。

            以下是几种检索增强策略及其适用场景：

            1.  **直接检索：**
                * 描述：对用户查询直接进行检索，不进行任何增强处理。
                * 适用场景：适用于查询意图明确，需要从知识库中检索**特定信息**的问题，例如：
                    * 示例：
                        * 查询：AI 学科学费是多少？
                        * 策略：直接检索
                    * 查询：JAVA的课程大纲是什么？
                        * 策略：直接检索
            2.  **假设问题检索（HyDE）：**
                * 描述：使用 LLM 生成一个假设的答案，然后基于假设答案进行检索。
                * 适用场景：适用于查询较为抽象，直接检索效果不佳的问题，例如：
                    * 示例：
                        * 查询：人工智能在教育领域的应用有哪些？
                        * 策略：假设问题检索
            3.  **子查询检索：**
                * 描述：将复杂的用户查询拆分为多个简单的子查询，分别检索并合并结果。
                * 适用场景：适用于查询涉及多个实体或方面，需要分别检索不同信息的问题，例如：
                    * 示例：
                        * 查询：比较 Milvus 和 Zilliz Cloud 的优缺点。
                        * 策略：子查询检索
            4.  **回溯问题检索：**
                * 描述：将复杂的用户查询转化为更基础、更易于检索的问题，然后进行检索。
                * 适用场景：适用于查询较为复杂，需要简化后才能有效检索的问题，例如：
                    * 示例：
                        * 查询：我有一个包含 100 亿条记录的数据集，想把它存储到 Milvus 中进行查询。可以吗？
                        * 策略：回溯问题检索

            根据用户查询 {query}，直接返回最适合的策略名称，例如 "直接检索"。不要输出任何分析过程或其他内容。
            """,
            # input_variables参数：定义模板中需要填充的变量，仅需{query}（用户查询文本）
            input_variables=["query"],
        )
    # ======================== 板块6：选择检索策略的核心方法 ========================
    #   定义方法，选择检索策略（原有注释保留）
    def select_strategy(self, query):
        # 打印提示词模板/格式化后的提示词（注释保留，用于调试）
        # print(f'self.strategy_prompt_template-->{self.strategy_prompt_template}')
        # print(f'self.strategy_prompt_template.format(query=query)-->{self.strategy_prompt_template.format(query=query)}')
        # print("*"*80)
        #   调用 LLM 获取检索策略（原有注释保留）
        # 1. 格式化提示词模板：将用户查询填充到{query}占位符，生成完整提示词
        # 2. 调用call_dashscope方法：传入提示词，获取大模型返回的策略
        # 3. strip()：去除返回结果的首尾空格，避免格式问题
        strategy = self.call_dashscope(self.strategy_prompt_template.format(query=query)).strip()
        # 打印返回的策略（注释保留，用于调试）
        print(f'strategy--》{strategy}')
        # 记录策略选择日志：将用户查询和匹配的策略写入日志，便于追踪和分析
        logger.info(f"为查询 '{query}' 选择的检索策略：{strategy}")
        # 返回最终选择的检索策略：供RAG系统的检索模块使用
        return strategy

# ======================== 板块7：主函数（测试策略选择器） ========================
if __name__ == '__main__':
    # 实例化策略选择器：创建StrategySelector对象，自动初始化OpenAI客户端和提示词模板
    ss = StrategySelector()
    # 打印客户端/测试API调用（注释保留，用于调试）
    # print(f'ss.clinet--->{ss.client}')
    result = ss.call_dashscope(prompt="你是谁")
    print(f'result--》{result}')
    # 测试策略选择功能：传入查询"Mysql数据库能不能支持100w个样本的插入"，匹配最优检索策略
    # ss.select_strategy(query="AI和JAVA有什么区别？")