# -*- coidng:utf-8 -*-  # 编码声明：指定文件编码为 UTF-8（注：原拼写错误应为 coding，不影响运行）
# ======================== 板块 1：导入依赖库与核心模块 ========================
# 导入 MySQL 系统组件，用于数据库操作和搜索（原有注释保留）
from mysql_qa.db.mysql_client import MySQLClient
from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.retrieval.bm25_search import BM25Search
# 导入 RAG 系统组件，用于知识库检索和答案生成（原有注释保留）
from rag_qa import VectorStore, RAGSystem
# # 导入配置和日志工具，用于系统配置和日志记录（原有注释保留，注释仅为说明）
from base import logger, Config
# # 导入 OpenAI 客户端，用于调用 DashScope API（原有注释保留，注释仅为说明）
from openai import OpenAI
# # 导入时间库，用于记录处理时间（原有注释保留，注释仅为说明）
import time

"""
该代码实现了一个集成式智能问答系统，核心整合「结构化数据检索（MySQL+Redis+BM25）」和「非结构化知识库检索（RAG）」两大能力：
1.优先从 MySQL 数据库中通过 BM25 算法检索高匹配度的可靠答案；
2.若 MySQL 无可靠答案，自动回退到 RAG 系统（向量库检索 + 通义千问大模型）生成答案；
3.支持学科 / 来源过滤，提供交互式命令行界面，记录完整的运行日志和查询耗时，保证系统可追溯、易用且容错。
"""
# ======================== 板块2：定义集成问答系统核心类 ========================
class IntegratedQASystem:
    def __init__(self):
        # 初始化日志工具，用于记录系统运行信息（原有注释保留）
        self.logger = logger  # 绑定全局日志对象，便于类内记录日志
        # 初始化配置对象，加载系统参数（原有注释保留）
        self.config = Config()  # 加载全局配置（如API Key、Milvus地址、有效学科等）
        # 初始化 MySQL 客户端，用于数据库操作（原有注释保留）
        self.mysql_client = MySQLClient()  # 创建MySQL连接客户端，处理结构化数据查询
        # 初始化 Redis 客户端，用于缓存管理（原有注释保留）
        self.redis_client = RedisClient()  # 创建Redis连接客户端，缓存BM25索引/查询结果
        # 初始化 BM25 搜索模块，结合 MySQL 和 Redis（原有注释保留）
        self.bm25_search = BM25Search(self.redis_client, self.mysql_client)  # 初始化BM25检索器，整合缓存和数据库
        try:
            # 初始化 OpenAI 客户端，连接 DashScope API（原有注释保留）
            self.client = OpenAI(api_key=self.config.DASHSCOPE_API_KEY, base_url=self.config.DASHSCOPE_BASE_URL)
        except Exception as e:
            # 记录 OpenAI 初始化失败的错误日志（原有注释保留）
            self.logger.error(f"OpenAI 客户端初始化失败: {e}")
            # 抛出异常，终止初始化（原有注释保留）
            raise  # 初始化失败则终止系统启动，避免后续调用报错
        # 初始化向量存储，用于 RAG 系统的知识库管理（原有注释保留）
        try:
            self.logger.info("正在初始化 VectorStore...")
            self.vector_store = VectorStore()  # 连接 Milvus 向量库，处理非结构化文档检索
            self.logger.info("✓ VectorStore 初始化成功")
        except Exception as e:
            self.logger.error(f"✗ VectorStore 初始化失败：{e}")
            import traceback
            self.logger.error(f"详细错误：{traceback.format_exc()}")
            raise  # 重新抛出异常
        # 初始化 RAG 系统，传入向量存储和 DashScope API 调用函数（原有注释保留）
        self.rag_system = RAGSystem(self.vector_store, self.call_dashscope)  # 初始化 RAG 系统，绑定向量库和 LLM 调用方法

    def call_dashscope(self, prompt):
        # 定义调用 DashScope API 的方法，生成自然语言答案（原有注释保留）
        try:
            # 创建聊天完成请求，调用 DashScope API（原有注释保留）
            completion = self.client.chat.completions.create(
                model=self.config.LLM_MODEL,  # 使用配置中的语言模型（如qwen3.5-plus）（原有注释保留）
                messages=[
                    {"role": "system", "content": "你是一个有用的助手。"},  # 系统提示，定义模型行为（原有注释保留）
                    {"role": "user", "content": prompt},  # 用户输入的提示（原有注释保留）
                ]
            )
            # 检查响应是否有效，返回答案内容（原有注释保留）
            return completion.choices[0].message.content if completion.choices else "错误：无效的 LLM 响应"
        except Exception as e:
            # 记录 API 调用失败的错误日志（原有注释保留）
            self.logger.error(f"LLM 调用失败: {e}")
            # 返回错误信息，便于调试（原有注释保留）
            return f"错误：LLM 调用失败 - {e}"

    def query(self, query, source_filter=None):
        # 定义查询方法，处理用户输入的查询（原有注释保留）
        start_time = time.time()  # 记录查询开始时间（原有注释保留）
        # 记录查询信息到日志（原有注释保留）
        self.logger.info(f"处理查询: '{query}'")
        # 执行 BM25 搜索，获取答案和是否需要 RAG 的标志（原有注释保留）
        answer, need_rag = self.bm25_search.search(query, threshold=0.85)  # BM25检索，阈值0.85（匹配度≥0.85视为可靠答案）
        if answer:
            # 如果找到可靠答案，记录答案到日志（原有注释保留）
            self.logger.info(f"MySQL 答案: {answer}")
            # 计算处理时间（原有注释保留）
            processing_time = time.time() - start_time
            # 记录处理时间到日志（原有注释保留）
            self.logger.info(f"查询处理耗时 {processing_time:.2f}秒")
            # 返回 MySQL 答案（原有注释保留）
            return answer
        elif need_rag:
            # 如果需要 RAG，记录回退信息到日志（原有注释保留）
            self.logger.info("无可靠 MySQL 答案，回退到 RAG")
            # 调用 RAG 系统生成答案，支持学科过滤（原有注释保留）
            answer_generator = self.rag_system.generate_answer(query, source_filter=source_filter)
            # 将生成器转换为实际文本
            answer = "".join([chunk for chunk in answer_generator]) if hasattr(answer_generator, '__iter__') else answer_generator
            # 记录 RAG 答案到日志（原有注释保留）
            self.logger.info(f"RAG 答案：{answer}")
            # 计算处理时间（原有注释保留）
            processing_time = time.time() - start_time
            # 记录处理时间到日志（原有注释保留）
            self.logger.info(f"查询处理耗时 {processing_time:.2f}秒")
            # 返回 RAG 答案（原有注释保留）
            return answer

        # 如果无答案，记录信息到日志（原有注释保留）
        self.logger.info("未找到答案")
        # 计算处理时间（原有注释保留）
        processing_time = time.time() - start_time
        # 记录处理时间到日志（原有注释保留）
        self.logger.info(f"查询处理耗时 {processing_time:.2f}秒")
        # 返回默认答案（原有注释保留）
        return "未找到答案"

# ======================== 板块3：定义主函数（交互式命令行界面） ========================
def main():
    # 定义主函数，提供命令行交互界面（原有注释保留）
    qa_system = IntegratedQASystem()  # 初始化问答系统（原有注释保留）
    try:
        print("=" * 60)
        print("欢迎使用医疗 RAG 智能问答系统")
        print("=" * 60)
        print(f"支持的来源：{qa_system.config.VALID_SOURCES}")
        print("\n学科说明:")
        print("  - medication_guidance: 用药指导")
        print("  - health_education: 健康科普")
        print("  - disease_consultation: 疾病咨询")
        print("  - medical_process: 就医流程")
        print("-" * 60)
        while True:
            # 获取用户输入的查询（原有注释保留）
            query = input("\n输入查询: ").strip()  # 读取用户输入并去除首尾空格
            if query.lower() == "exit":
                # 如果用户输入 exit，记录退出日志（原有注释保留）
                logger.info("退出系统")
                # 打印退出信息（原有注释保留）
                print("再见！")
                # 退出循环（原有注释保留）
                break
            # 获取用户输入的学科过滤（原有注释保留）
            source_filter = input(f"输入来源过滤 ({'/'.join(qa_system.config.VALID_SOURCES)}) (按 Enter 跳过): ").strip()
            if source_filter and source_filter not in qa_system.config.VALID_SOURCES:
                # 如果学科过滤无效，记录警告日志（原有注释保留）
                logger.warning(f"无效来源 '{source_filter}'，忽略过滤")
                # 打印无效信息，忽略过滤（原有注释保留）
                print(f"无效来源 '{source_filter}'，继续无过滤。")
                source_filter = None  # 重置为None，取消过滤
            # 执行查询，获取答案（原有注释保留）
            answer = qa_system.query(query, source_filter)
            # 打印答案（原有注释保留）
            print(f"\n答案: {answer}")
    except Exception as e:
        # 记录系统错误日志（原有注释保留）
        logger.error(f"系统错误: {e}")
        # 打印错误信息（原有注释保留）
        print(f"发生错误: {e}")
    finally:
        # 无论是否发生错误，关闭 MySQL 连接（原有注释保留）
        qa_system.mysql_client.close()  # 确保MySQL连接正常关闭，避免资源泄漏

# ======================== 板块4：程序入口 ========================
if __name__ == '__main__':
    # 测试代码（注释保留，用于调试）
    qa_system = IntegratedQASystem()
    print(qa_system.query(query="AI是什么？", source_filter='ai'))
    # main()  # 执行主函数，启动交互式问答系统