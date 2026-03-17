'''
todo: 和之前的rag_system不一样的地方是：生成答案时，考虑了历史对话记录，以及我们大模型输出结果时stream流式输出结果
'''
# -*-coding:utf-8-*-  # 编码声明：指定文件编码为UTF-8
# core/rag_system.py 源码（原有注释保留）



"""
这段代码实现了一个支持多检索策略、对话历史上下文、流式输出的增强版 RAG（检索增强生成）系统核心类（RAGSystem），是智能问答系统的核心模块，核心特性如下：
1.多策略智能检索：集成回溯问题、子查询、HyDE（假设文档）、直接检索 4 种策略，可自动选择或手动指定检索策略；
2.对话历史支持：生成答案时融入最多 5 轮历史对话上下文，实现多轮交互；
3.查询分类优化：先将查询分为 “通用知识 / 专业咨询”，通用知识直接调用 LLM，专业咨询执行完整 RAG 流程；
4.流式输出答案：对接 DashScope API 实现逐 token 返回答案，提升交互体验；
5.来源过滤 + 结果处理：支持学科 / 来源过滤，检索结果自动去重、截断，保证上下文质量；
6.完善的日志与异常处理：全流程记录日志，捕获检索 / LLM 调用异常，保证系统稳定性。
"""


# ======================== 板块1：导入依赖库与路径配置 ========================
# 导入sys和os模块，用于系统路径配置（新增注释）
import sys, os
# 导入 OpenAI 客户端，用于调用 DashScope API（原有注释保留）
# OpenAI：兼容DashScope的OpenAI风格客户端，用于调用大模型生成文本/答案
from openai import OpenAI
# 获取当前文件所在目录的绝对路径（原有注释保留）
# __file__：当前文件（rag_system.py）的路径；os.path.abspath()：转为绝对路径；os.path.dirname()：获取所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# print(f'current_dir--》{current_dir}')  # 调试代码：打印当前目录路径（注释保留）
# 获取core文件所在的目录的绝对路径（原有注释保留）
# rag_qa_path：core目录的上级目录（即rag_qa目录），用于导入同级模块
rag_qa_path = os.path.dirname(current_dir)
# print(f'rag_qa_path--》{rag_qa_path}')  # 调试代码：打印rag_qa目录路径（注释保留）
# 将rag_qa目录加入Python系统路径，确保能导入该目录下的模块（新增注释）
sys.path.insert(0, rag_qa_path)
# 获取根目录文件所在的绝对位置（原有注释保留）
# project_root：rag_qa目录的上级目录（项目根目录），用于导入根目录模块
project_root = os.path.dirname(rag_qa_path)
# 将项目根目录加入Python系统路径（新增注释）
sys.path.insert(0, project_root)
# 导入RAG提示模板类，用于生成各类检索/回答的Prompt（新增注释）
from prompts import RAGPrompts
#   导入 time 模块，用于计算时间（原有注释保留）
# time：用于记录RAG流程耗时，监控性能
import time
# 导入全局日志对象和配置类（新增注释）
# logger：全局日志工具，记录系统运行信息；Config：全局配置类，加载系统参数（如API Key、检索条数）
from base import logger, Config
# 导入查询分类器（原有注释保留）
# QueryClassifier：基于BERT的查询分类器，将查询分为“通用知识/专业咨询”
from query_classifier import QueryClassifier
# 导入策略选择器（原有注释保留）
# StrategySelector：检索策略选择器，自动为查询匹配最优检索策略
from strategy_selector import StrategySelector
# 导入向量数据库对象（原有注释保留）
# VectorStore：向量库（Milvus）操作类，提供混合检索、重排序等功能
from vector_store import VectorStore

# 创建Config实例，加载全局配置（如RETRIEVAL_K、CANDIDATE_M、客服电话等）（新增注释）
conf = Config()

# ======================== 板块2：定义RAGSystem核心类 ========================
#   定义 RAGSystem 类，封装 RAG 系统的核心逻辑（原有注释保留）
class RAGSystem:
    #   初始化方法，设置 RAG 系统的基本参数（原有注释保留）
    def __init__(self, vector_store, llm):
        #   设置向量数据库对象（原有注释保留）
        # 将传入的VectorStore实例绑定到类属性，用于后续检索操作
        self.vector_store = vector_store
        #   设置大语言模型调用函数（原有注释保留）
        # 将传入的LLM调用函数（如call_dashscope）绑定到类属性，用于生成文本/答案
        self.llm = llm
        #   获取 RAG 提示模板（原有注释保留）
        # 加载RAG回答的Prompt模板（包含上下文、问题、历史、客服电话占位符）
        self.rag_prompt = RAGPrompts.rag_prompt()
        #   初始化查询分类器（原有注释保留）
        # 拼接查询分类器模型路径（rag_qa/core/bert_query_classifier）
        classifier_path = os.path.join(rag_qa_path, 'core', 'bert_query_classifier')
        # 创建QueryClassifier实例，加载分类模型
        self.query_classifier = QueryClassifier(model_path=classifier_path)
        #   初始化策略选择器（原有注释保留）
        # 创建StrategySelector实例，用于自动选择检索策略
        self.strategy_selector = StrategySelector()
        #   定义方法，生成答案（原有注释，此处为代码结构注释，无实际代码）

    # ======================== 板块3：定义智能检索策略方法 ========================
    #   定义类似私有方法，使用回溯问题进行检索 （注意讲义中没有加source_filter参数，这里补齐了）（原有注释保留）
    def _retrieve_with_backtracking(self, query, source_filter):
        # 记录INFO级日志，提示当前使用回溯问题策略检索（新增注释）
        logger.info(f"使用回溯问题策略进行检索 (查询: '{query}')")
        #   获取回溯问题生成的 Prompt 模板（原有注释保留）
        # 加载生成回溯问题的Prompt模板（将复杂查询简化为核心回溯问题）
        backtrack_prompt_template = RAGPrompts.backtracking_prompt()  # 使用 template 后缀区分
        try:
            #   调用大语言模型生成回溯问题（原有注释保留）
            # 格式化Prompt模板，传入用户查询；调用LLM生成回溯问题；strip()去除首尾空格
            simplified_query = self.llm(backtrack_prompt_template.format(query=query)).strip()
            # 记录生成的回溯问题（新增注释）
            logger.info(f"生成的回溯问题: '{simplified_query}'")
            #   使用回溯问题进行检索，并返回检索结果（原有注释保留）
            # 调用向量库的混合检索+重排序方法，传入回溯问题、检索条数、来源过滤
            return self.vector_store.hybrid_search_with_rerank(
                simplified_query, k=conf.RETRIEVAL_K, source_filter=source_filter  # 使用 K
            )
        except Exception as e:
            # 捕获异常，记录ERROR级日志（新增注释）
            logger.error(f"回溯问题策略执行失败: {e}")
            # 异常时返回空列表，避免后续代码报错（新增注释）
            return []

    #   定义类似私有方法，使用子查询进行检索（注意讲义中没有加source_filter参数，这里补齐了）（原有注释保留）
    def _retrieve_with_subqueries(self, query, source_filter):
        # 记录INFO级日志，提示当前使用子查询策略检索（新增注释）
        logger.info(f"使用子查询策略进行检索 (查询: '{query}')")
        #   获取子查询生成的 Prompt 模板（原有注释保留）
        # 加载生成子查询的Prompt模板（将复杂查询拆分为多个子查询）
        subquery_prompt_template = RAGPrompts.subquery_prompt()  # 使用 template 后缀区分
        try:
            #   调用大语言模型生成子查询列表（原有注释保留）
            # 格式化Prompt模板，传入用户查询；调用LLM生成子查询文本；strip()去除首尾空格
            subqueries_text = self.llm(subquery_prompt_template.format(query=query)).strip()
            # print(f'subqueries_text--》{subqueries_text}')  # 调试代码：打印生成的子查询文本（注释保留）
            # 将子查询文本按换行分割，过滤空值，去除每个子查询首尾空格（新增注释）
            subqueries = [q.strip() for q in subqueries_text.split("\n") if q.strip()]
            # 记录生成的子查询列表（新增注释）
            logger.info(f"生成的子查询: {subqueries}")
            # 若未生成有效子查询，记录警告日志（新增注释）
            if not subqueries:
                logger.warning("未能生成有效的子查询")
                return []
            #   初始化空列表，用于存储所有子查询的检索结果（原有注释保留）
            all_docs = []
            #   遍历每个子查询（原有注释保留）
            for sub_q in subqueries:
                #   使用子查询进行检索，并将结果添加到列表中（原有注释保留）
                #   这里对每个子查询都执行了 hybrid search + rerank，开销可能较大（原有注释保留）
                # 这里面的k是conf.CANDIDATE_M//2 onf.CANDIDATE_M是它的一半（原有注释保留）
                # 调用向量库混合检索+重排序，传入子查询、检索条数（CANDIDATE_M/2）、来源过滤
                docs = self.vector_store.hybrid_search_with_rerank(
                    sub_q, k=conf.CANDIDATE_M // 2, source_filter=source_filter  # 使用 K
                )
                # 将当前子查询的检索结果添加到总列表（新增注释）
                all_docs.extend(docs)
                # 记录当前子查询的检索结果数量（新增注释）
                logger.info(f"子查询 '{sub_q}' 检索到 {len(docs)} 个文档")
            # print(f'all_docs-->{len(all_docs)}')  # 调试代码：打印总检索文档数（注释保留）
            # print(f'all_docs[0]-->{all_docs[0]}')  # 调试代码：打印第一个文档内容（注释保留）
            #   对所有检索结果进行去重 (基于对象内存地址，如果 Document 内容相同但对象不同则无法去重)（原有注释保留）
            #   更可靠的去重方式是基于文档内容或 ID（原有注释保留）
            # 以文档内容为键、文档对象为值，创建字典实现去重（新增注释）
            unique_docs_dict = {doc.page_content: doc for doc in all_docs}  # 基于内容去重
            # 将去重后的字典值转为列表（新增注释）
            unique_docs = list(unique_docs_dict.values())
            # 记录去重前后的文档数量（新增注释）
            logger.info(f"所有子查询共检索到 {len(all_docs)} 个文档, 去重后剩 {len(unique_docs)} 个")
            # 返回所有唯一文档，让 retrieve_and_merge 处理数量（原有注释保留）
            return unique_docs
        except Exception as e:
            # 捕获异常，记录ERROR级日志（新增注释）
            logger.error(f'子查询存在错误：{e}')
            # 异常时返回空列表（新增注释）
            return []

    #   定义私有方法，使用假设文档进行检索（HyDE）（原有注释保留）
    def _retrieve_with_hyde(self, query, source_filter):
        # 记录INFO级日志，提示当前使用HyDE策略检索（新增注释）
        logger.info(f"使用 HyDE 策略进行检索 (查询: '{query}')")
        #   获取假设问题生成的 Prompt 模板（原有注释保留）
        # 加载HyDE策略的Prompt模板（生成查询的假设答案）
        hyde_prompt_template = RAGPrompts.hyde_prompt()  # 使用 template 后缀区分
        #   调用大语言模型生成假设答案（原有注释保留）
        try:
            # 格式化Prompt模板，传入用户查询；调用LLM生成假设答案；strip()去除首尾空格
            hypo_answer = self.llm(hyde_prompt_template.format(query=query)).strip()
            # 记录生成的假设答案（新增注释）
            logger.info(f"HyDE 生成的假设答案: '{hypo_answer}'")
            #   使用假设答案进行检索，并返回检索结果（原有注释保留）
            # 调用向量库混合检索+重排序，传入假设答案、检索条数、来源过滤
            return self.vector_store.hybrid_search_with_rerank(
                hypo_answer, k=conf.RETRIEVAL_K, source_filter=source_filter  # 使用 K 而非 M
            )
        except Exception as e:
            # 捕获异常，记录ERROR级日志（新增注释）
            logger.error(f"HyDE 策略执行失败: {e}")
            # 异常时返回空列表（新增注释）
            return []

    # ======================== 板块4：检索策略选择与结果合并方法 ========================
    def retrieve_and_merge(self, query, source_filter=None, strategy=None):
        #   如果未指定检索策略，则使用策略选择器选择（原有注释保留）
        if not strategy:
            # 调用策略选择器，为当前查询自动选择最优检索策略
            strategy = self.strategy_selector.select_strategy(query)
        # 根据检索策略选择不同的检索方式（原有注释保留）
        ranked_chunks = []  # 初始化检索结果列表（新增注释）
        # 若策略为“回溯问题检索”，调用对应方法（新增注释）
        if strategy == "回溯问题检索":
            ranked_chunks = self._retrieve_with_backtracking(query, source_filter)
        # 若策略为“子查询检索”，调用对应方法（新增注释）
        elif strategy == '子查询检索':
            ranked_chunks = self._retrieve_with_subqueries(query, source_filter)
        # 若策略为“假设问题检索”，调用对应方法（新增注释）
        elif strategy == "假设问题检索":
            ranked_chunks = self._retrieve_with_hyde(query, source_filter)
        else:
            # 直接检索：（原有注释保留）
            # 记录INFO级日志，提示使用直接检索策略（新增注释）
            logger.info(f"使用直接检索策略 (查询: '{query}')")
            # 调用向量库混合检索+重排序，传入原查询、检索条数、来源过滤
            ranked_chunks = self.vector_store.hybrid_search_with_rerank(
                query, k=conf.RETRIEVAL_K, source_filter=source_filter
            )  # 注意 hybrid_search_with_rerank 返回的是 rerank 后的父文档（原有注释保留）
            # print(f'ranked_chunks--》{ranked_chunks}')  # 调试代码：打印直接检索结果（注释保留）

        # 记录当前策略检索到的候选文档数量（新增注释）
        logger.info(f"策略 '{strategy}' 检索到 {len(ranked_chunks)} 个候选文档 (可能已是父文档)")
        # 截断检索结果，仅保留前CANDIDATE_M个文档作为最终上下文（新增注释）
        final_context_docs = ranked_chunks[:conf.CANDIDATE_M]
        # 记录最终选取的文档数量（新增注释）
        logger.info(f"最终选取 {len(final_context_docs)} 个文档作为上下文")
        # 返回最终上下文文档列表（新增注释）
        return final_context_docs

    # ======================== 板块5：核心答案生成方法（整合历史+流式输出） ========================
    def generate_answer(self, query, source_filter=None, history=None):
        #   记录查询开始时间（原有注释保留）
        # 记录RAG流程开始时间，用于计算总耗时
        start_time = time.time()
        # 记录INFO级日志，提示开始处理查询，包含查询内容和来源过滤（新增注释）
        logger.info(f"开始处理查询: '{query}', 学科过滤: {source_filter}")
        # 验证历史（新增注释，原有逻辑注释）
        # 若历史不为None且不是列表，记录警告日志，重置为空列表
        if history is not None and not isinstance(history, list):
            logger.warning(f'无效的历史格式：{type(history)},忽略历史')
            history = []
        # 若历史有效，仅保留最近5轮对话（新增注释）
        elif history:
            history = history[-5:] # 严格只取出最近5轮对话（原有注释保留）
        # 构造历史的上下文：（原有注释保留）
        history_context = ''  # 初始化历史上下文字符串（新增注释）
        # 若有有效历史对话（新增注释）
        if history:
            # 将历史对话列表转为字符串：每行格式为“Q:问题\nA:答案”，换行分隔
            history_context ="\n".join([f"Q:{h['question']}\nA:{h['answer']}" for h in history])
            # 记录使用的历史上下文（仅打印前50字符，避免日志过长）（新增注释）
            logger.info(f'使用对话历史：{history_context[:50]}')

        #   判断查询类型（原有注释保留）
        # 调用查询分类器，预测当前查询的类别（通用知识/专业咨询）
        query_category = self.query_classifier.predict_category(query)
        # 记录查询分类结果（新增注释）
        logger.info(f"查询分类结果：{query_category} (查询: '{query}')")
        #   如果查询属于“通用知识”类别，则直接使用 LLM 回答（原有注释保留）
        if query_category == "通用知识":
            # 记录INFO级日志，提示直接调用LLM（新增注释）
            logger.info("查询为通用知识，直接调用 LLM")
            # 通用知识无需上下文，设为空字符串（新增注释）
            context = ''
        else:
            # 记录INFO级日志，提示执行完整RAG流程（新增注释）
            logger.info("查询为专业咨询，执行 RAG 流程")
            #   选择检索策略（原有注释保留）
            # 调用策略选择器，为当前查询选择检索策略
            strategy = self.strategy_selector.select_strategy(query)
            # 调用检索合并方法，获取最终上下文文档列表
            context_docs = self.retrieve_and_merge(query, source_filter=source_filter, strategy=strategy)
            # 若检索到有效文档（新增注释）
            if context_docs:
                # 将文档列表转为字符串：每个文档内容用两个换行分隔
                context = "\n\n".join([doc.page_content for doc in context_docs])
                # 记录构建的上下文文档数量（新增注释）
                logger.info(f"构建上下文完成，包含 {len(context_docs)} 个文档块")
                # logger.debug(f"上下文内容:\n{context[:500]}...") # Debug 日志可以打印部分上下文（原有注释保留）
            else:
                # 未检索到文档，上下文设为空字符串（新增注释）
                context = ""
                # 记录INFO级日志，提示未检索到相关文档（新增注释）
                logger.info("未检索到相关文档，上下文为空")

        # 格式化RAG Prompt模板：填充上下文、问题、历史、客服电话占位符（新增注释）
        prompt_input = self.rag_prompt.format(context=context,
                                              question=query,
                                              history=history_context,
                                              phone=conf.CUSTOMER_SERVICE_PHONE)
        try:
            # 使用大模型获得输出结果：（原有注释保留）
            # 调用LLM函数（流式输出），遍历每个token并yield返回（实现流式输出）
            for token in self.llm(prompt_input):
                yield token
            # 计算RAG流程总耗时（新增注释）
            process_time = time.time() - start_time
            # 记录INFO级日志，提示LLM查询完成，包含耗时和查询内容（新增注释）
            logger.info(f'LLM查询处理完成（耗时：{process_time:.2f}s, 查询：{query})')
        except Exception as e:
            # 捕获异常，记录ERROR级日志（新增注释）
            logger.error(f'调用LLM失败:{e}')
            # 生成器返回错误提示，包含客服电话（新增注释）
            yield f'抱歉，处理问题时出错，请你联系人工客服：{conf.CUSTOMER_SERVICE_PHONE}'

# ======================== 板块6：程序入口测试代码 ========================
if __name__ == '__main__':
    # 创建VectorStore实例，用于测试（新增注释）
    vector_store = VectorStore()
    # 定义测试用的LLM调用函数（模拟call_dashscope）（新增注释）
    def call_dashscope(prompt):
        # 创建OpenAI客户端实例，配置API Key和DashScope Base URL
        client = OpenAI(api_key= Config().DASHSCOPE_API_KEY,
                        base_url=Config().DASHSCOPE_BASE_URL)
        """调用DashScope API生成答案（流式输出）"""  # 函数功能说明文档字符串
        try:
            # 创建聊天完成请求，启用流式输出（原有注释保留）
            completion = client.chat.completions.create(
                model= Config().LLM_MODEL,  # 使用配置中的语言模型（原有注释保留）
                messages=[
                    {"role": "system", "content": "你是一个有用的助手。"},  # 系统提示（原有注释保留）
                    {"role": "user", "content": prompt},  # 用户输入的提示（原有注释保留）
                ],
                timeout=30,  # 设置 30 秒超时（原有注释保留）
                stream=True  # 启用流式输出（原有注释保留）
            )
            # 遍历流式输出的每个 chunk（原有注释保留）
            for chunk in completion:
                # print(f'chunk--》{chunk}')  # 调试代码：打印原始chunk（注释保留）
                # print("*"*80)  # 调试代码：分隔符（注释保留）
                # 若chunk包含有效内容（新增注释）
                if chunk.choices and chunk.choices[0].delta.content:
                    #         # 获取当前 chunk 的内容（原有注释保留）
                    # 提取当前chunk的文本内容（单token/短句）
                    content = chunk.choices[0].delta.content
                    # 生成器返回当前内容（实现流式输出）
                    yield content
        except Exception as e:
            # 记录 API 调用失败的错误日志（原有注释保留）
            logger.error(f"LLM调用失败: {e}")
            # 返回错误信息（原有注释保留）
            return f"错误：LLM调用失败 - {e}"
    # print(llm(prompt="什么是AI"))  # 调试代码：测试LLM调用（注释保留）
    # 创建RAGSystem实例，传入VectorStore和LLM调用函数（新增注释）
    rag_system = RAGSystem(vector_store, call_dashscope)
    # 调用generate_answer方法，查询AI课程大纲，来源过滤为ai（新增注释）
    answer = rag_system.generate_answer(query="AI学科的课程大纲内容有什么", source_filter="ai")
    # 遍历流式输出的每个token并打印（新增注释）
    for vlaue in answer:
        print(vlaue)
    # rag_system._retrieve_with_subqueries(query="AI和JAVA的区别是什么？", source_filter="ai")  # 调试代码：测试子查询检索（注释保留）
    # result = rag_system._retrieve_with_hyde(query="AI课程的NLP的技术有哪些?",source_filter="ai")  # 调试代码：测试HyDE检索（注释保留）
    # print(result)  # 调试代码：打印HyDE检索结果（注释保留）
    # print(len(result))  # 调试代码：打印HyDE检索结果数量（注释保留）