# -*-coding:utf-8-*-
import sys, os
current_dir = os.path.dirname(os.path.abspath(__file__))
rag_qa_path = os.path.dirname(current_dir)
sys.path.insert(0, rag_qa_path)
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

from prompts import RAGPrompts
import time
from base import logger, Config
from query_classifier import QueryClassifier
from strategy_selector import StrategySelector
from vector_store import VectorStore

conf = Config()

class RAGSystem:
    """医疗 RAG 系统核心类"""
    
    def __init__(self, vector_store, llm):
        self.vector_store = vector_store
        self.llm = llm
        self.rag_prompt = RAGPrompts.rag_prompt()
        
        # 查询分类器路径
        classifier_path = os.path.join(rag_qa_path, 'core', 'bert_query_classifier')
        self.query_classifier = QueryClassifier(model_path=classifier_path)
        self.strategy_selector = StrategySelector()
        
        # ⭐ 新增：急诊关键词检测
        self.emergency_keywords = [
            "胸痛", "胸闷", "呼吸困难", "气喘",
            "昏迷", "意识不清", "晕倒", "休克",
            "大出血", "呕血", "咯血", "便血",
            "剧烈头痛", "爆炸样头痛",
            "抽搐", "癫痫发作",
            "急性腹痛", "刀割样腹痛",
            "中毒", "药物过量",
            "自杀", "轻生"
        ]
    
    def _is_emergency(self, query: str) -> bool:
        """判断是否为急诊情况"""
        query_lower = query.lower()
        for keyword in self.emergency_keywords:
            if keyword in query_lower:
                return True
        return False
    
    def generate_answer(self, query, source_filter=None):
        """生成医疗回答（含急诊检测）"""
        start_time = time.time()
        logger.info(f"开始处理医疗查询：'{query}', 学科过滤：{source_filter}")
        
        # ⭐ Step 0: 急诊检测（最高优先级）
        if self._is_emergency(query):
            logger.warning(f"检测到急诊关键词，触发急诊预案 (查询：'{query}')")
            return RAGPrompts.emergency_response()
        
        # Step 1: 查询分类
        query_category = self.query_classifier.predict_category(query)
        logger.info(f"查询分类结果：{query_category} (查询：'{query}')")
        
        # Step 2: 通用知识直接回答
        if query_category == "通用知识":
            logger.info("查询为通用医疗知识，直接调用 LLM")
            prompt_input = self.rag_prompt.format(
                context="", 
                question=query, 
                phone=conf.CUSTOMER_SERVICE_PHONE
            )
            try:
                answer = self.llm(prompt_input)
            except Exception as e:
                logger.error(f"直接调用 LLM 失败：{e}")
                answer = f"抱歉，处理您的健康问题时出错。请联系医疗热线：{conf.CUSTOMER_SERVICE_PHONE}"
            
            processing_time = time.time() - start_time
            logger.info(f"通用医疗问题处理完成 (耗时：{processing_time:.2f}s)")
            return answer
        
        # Step 3: 专业医疗咨询 - RAG 流程
        logger.info("查询为专业医疗咨询，执行 RAG 流程")
        strategy = self.strategy_selector.select_strategy(query)
        logger.info(f"选择检索策略：{strategy}")
        
        context_docs = self.retrieve_and_merge(
            query, 
            source_filter=source_filter, 
            strategy=strategy
        )
        
        # ⭐ 简化版兜底机制
        if not context_docs or len(context_docs) == 0:
            logger.warning(f"未检索到相关医疗文献 (查询：'{query}')")
            return self._simple_fallback(query)
        
        # Step 4: 构建上下文
        if context_docs:
            context = "\n\n".join([doc.page_content for doc in context_docs])
            logger.info(f"构建医疗上下文完成，包含 {len(context_docs)} 个文档块")
        else:
            context = ""
            logger.info("未检索到相关文档，上下文为空")
        
        # Step 5: 生成答案
        prompt_input = self.rag_prompt.format(
            context=context, 
            question=query, 
            phone=conf.CUSTOMER_SERVICE_PHONE
        )
        
        try:
            answer = self.llm(prompt_input)
        except Exception as e:
            logger.error(f"调用 LLM 生成医疗答案失败：{e}")
            answer = f"抱歉，生成医疗建议时出错。请咨询执业医师。联系电话：{conf.CUSTOMER_SERVICE_PHONE}"
        
        processing_time = time.time() - start_time
        logger.info(f"医疗查询处理完成 (耗时：{processing_time:.2f}s, 查询：'{query}')")
        return answer
    
    def _simple_fallback(self, query):
        """⭐ 简化版统一兜底回答"""
        return f"""抱歉，我在医疗知识库中未找到关于"{query}"的相关信息。

这可能意味着：
1. 该医疗问题较为前沿或罕见，我的知识库尚未收录
2. 问题的表述方式可能不够清晰

💡 健康建议：
- 尝试换一种问法重新提问
- **如需专业医疗建议，请咨询执业医师**
- 拨打健康咨询热线：{conf.CUSTOMER_SERVICE_PHONE}

⚠️ 重要提示：AI 回答仅供参考，不能替代专业医疗诊断和治疗。
"""

    def retrieve_and_merge(self, query, source_filter=None, strategy=None):
        """检索相关医疗文档"""
        if not strategy:
            strategy = self.strategy_selector.select_strategy(query)
        
        ranked_chunks = []
        if strategy == "回溯问题检索":
            ranked_chunks = self._retrieve_with_backtracking(query, source_filter)
        elif strategy == '子查询检索':
            ranked_chunks = self._retrieve_with_subqueries(query, source_filter)
        elif strategy == "假设问题检索":
            ranked_chunks = self._retrieve_with_hyde(query, source_filter)
        else:
            logger.info(f"使用直接检索策略 (查询：'{query}')")
            ranked_chunks = self.vector_store.hybrid_search_with_rerank(
                query, k=conf.RETRIEVAL_K, source_filter=source_filter
            )
        
        logger.info(f"策略 '{strategy}' 检索到 {len(ranked_chunks)} 个候选医疗文献")
        final_context_docs = ranked_chunks[:conf.CANDIDATE_M]
        logger.info(f"最终选取 {len(final_context_docs)} 个文档作为医疗上下文")
        return final_context_docs

    def _retrieve_with_backtracking(self, query, source_filter):
        """回溯问题检索（医疗场景）"""
        logger.info(f"使用回溯问题策略进行医疗检索 (查询：'{query}')")
        backtrack_prompt_template = RAGPrompts.backtracking_prompt()
        try:
            simplified_query = self.llm(backtrack_prompt_template.format(query=query)).strip()
            logger.info(f"生成的回溯问题：'{simplified_query}'")
            return self.vector_store.hybrid_search_with_rerank(
                simplified_query, k=conf.RETRIEVAL_K, source_filter=source_filter
            )
        except Exception as e:
            logger.error(f"回溯问题策略执行失败：{e}")
            return []

    def _retrieve_with_subqueries(self, query, source_filter):
        """子查询检索（医疗场景）"""
        logger.info(f"使用子查询策略进行医疗检索 (查询：'{query}')")
        subquery_prompt_template = RAGPrompts.subquery_prompt()
        try:
            subqueries_text = self.llm(subquery_prompt_template.format(query=query)).strip()
            subqueries = [q.strip() for q in subqueries_text.split("\n") if q.strip()]
            logger.info(f"生成的子查询：{subqueries}")
            
            if not subqueries:
                logger.warning("未能生成有效的医疗子查询")
                return []
            
            all_docs = []
            for sub_q in subqueries:
                docs = self.vector_store.hybrid_search_with_rerank(
                    sub_q, k=conf.CANDIDATE_M//2, source_filter=source_filter
                )
                all_docs.extend(docs)
                logger.info(f"子查询 '{sub_q}' 检索到 {len(docs)} 个医疗文献")
            
            unique_docs_dict = {doc.page_content: doc for doc in all_docs}
            unique_docs = list(unique_docs_dict.values())
            logger.info(f"所有子查询共检索到 {len(all_docs)} 个文献，去重后剩 {len(unique_docs)} 个")
            return unique_docs
        except Exception as e:
            logger.error(f'子查询策略存在错误：{e}')
            return []

    def _retrieve_with_hyde(self, query, source_filter):
        """HyDE 假设答案检索（医疗场景）"""
        logger.info(f"使用 HyDE 策略进行医疗检索 (查询：'{query}')")
        hyde_prompt_template = RAGPrompts.hyde_prompt()
        try:
            hypo_answer = self.llm(hyde_prompt_template.format(query=query)).strip()
            logger.info(f"HyDE 生成的假设答案：'{hypo_answer}'")
            return self.vector_store.hybrid_search_with_rerank(
                hypo_answer, k=conf.RETRIEVAL_K, source_filter=source_filter
            )
        except Exception as e:
            logger.error(f"HyDE 策略执行失败：{e}")
            return []

if __name__ == '__main__':
    vector_store = VectorStore()
    llm = StrategySelector().call_dashscope
    rag_system = RAGSystem(vector_store, llm)
    answer = rag_system.generate_answer(query="AI学科的课程大纲内容有什么",source_filter="ai")
    print(answer)
