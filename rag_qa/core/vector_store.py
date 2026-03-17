# -*- coding:utf-8 -*-
# 导入 BGE-M3 嵌入函数，用于生成文档和查询的向量表示

# ======================== 板块1：导入依赖与路径配置 ========================
# 导入torch.cuda模块，用于检测CUDA是否可用（判断是否使用GPU）
import torch.cuda
# 从milvus_model导入BGE-M3嵌入函数，核心用于生成稠密+稀疏混合向量
from milvus_model.hybrid import BGEM3EmbeddingFunction
# 导入Milvus相关类：MilvusClient（数据库连接）、DataType（字段类型）、AnnSearchRequest（检索请求）、WeightedRanker（加权排序器）
from pymilvus import MilvusClient, DataType, AnnSearchRequest, WeightedRanker
# 导入langchain的Document类，用于封装检索结果为统一的文档对象
from langchain.docstore.document import Document
# 导入CrossEncoder（交叉编码器），用于检索结果重排序和语义匹配
from sentence_transformers import CrossEncoder
# 导入hashlib模块，用于生成文档内容的哈希值（作为Milvus主键ID）
import hashlib
# 导入sys、os模块，用于修改Python模块搜索路径、处理文件路径
import sys, os
# 获取当前脚本文件的绝对路径（__file__表示当前文件路径，os.path.abspath()转为绝对路径）
current_dir = os.path.dirname(os.path.abspath(__file__))
# print(f'current_dir--》{current_dir}')
# 获取当前目录的上级目录路径（rag_qa目录）
rag_qa_path = os.path.dirname(current_dir)
# print(f'rag_qa_path--》{rag_qa_path}')
# 拼接core目录的完整路径（rag_qa/core），确保能导入document_processor模块
core_path = os.path.join(rag_qa_path, 'core')
# 将core目录添加到Python模块搜索路径首位
sys.path.insert(0, core_path)
# 将rag_qa目录添加到模块搜索路径
sys.path.insert(0, rag_qa_path)
# 获取项目根目录路径（rag_qa的上级目录）
project_root = os.path.dirname(rag_qa_path)
# 将项目根目录添加到模块搜索路径，兜底确保所有自定义模块可导入
sys.path.insert(0, project_root)
# 从core目录导入document_processor的所有内容（文档预处理函数）
from document_processor import *
# 从基础模块导入日志器（logger）和配置类（Config），用于日志输出和参数读取
from base import logger, Config

# 实例化配置类，加载Milvus、检索、重排序相关的预设参数（如集合名、主机地址、检索top-k等）
conf = Config()

"""
该代码是RAG（检索增强生成）系统的核心向量存储模块，基于 Milvus 向量数据库封装了VectorStore类，完整实现 “多模态文档向量化存储 + 混合检索 + 重排序” 的全流程：
1. 环境与模型初始化：自动检测 CUDA 设备，加载 BGE-M3 混合嵌入模型（生成稠密 + 稀疏向量）、BGE-Reranker 重排序模型，建立 Milvus 数据库连接；
2. 集合管理：自动创建 / 加载 Milvus 集合，定义包含稠密向量、稀疏向量、元数据的 Schema 和索引（适配混合检索）；
3. 向量入库：将预处理后的文档子块转换为 BGE-M3 混合向量，批量插入 / 更新到 Milvus，并保留父块 ID、学科来源等元数据；
4. 混合检索 + 重排序：对用户查询生成混合向量，执行稠密 + 稀疏向量的加权混合检索（支持学科过滤），通过重排序模型提升检索精度，最终返回去重后的父文档（保证语义完整性）。
该模块是 RAG 系统的 “检索核心”，衔接文档预处理模块和大模型问答模块，解决了纯文本检索精度低、长文本检索碎片化的问题。
"""
# core/vector_store.py
# ======================== 板块2：定义VectorStore核心类（封装向量存储/检索功能） ========================
# 定义VectorStore类，封装Milvus向量数据库的存储、检索、重排序等核心功能
class VectorStore:
    # 初始化方法：创建VectorStore实例时执行，初始化数据库连接、模型、集合等
    # 参数说明：
    # - collection_name：Milvus集合名（默认从配置类读取）
    # - host：Milvus主机地址（默认从配置类读取）
    # - port：Milvus端口号（默认从配置类读取）
    # - database：Milvus数据库名（默认从配置类读取）
    def __init__(self,
                 collection_name=conf.MILVUS_COLLECTION_NAME,
                 host=conf.MILVUS_HOST,
                 port=conf.MILVUS_PORT,
                 database=conf.MILVUS_DATABASE_NAME):
        # 赋值 Milvus 集合名到实例属性
        self.collection_name = collection_name
        # 赋值 Milvus 主机地址到实例属性
        self.host = host
        # 赋值 Milvus 端口号到实例属性
        self.port = port
        # 赋值 Milvus 数据库名到实例属性
        self.database = database
        # 赋值日志器到实例属性，用于类内记录日志
        self.logger = logger
        # 检查 CUDA 是否可用：可用则用 cuda（GPU），否则用 cpu
        self.device ='cuda' if torch.cuda.is_available() else 'cpu'
        # 记录 INFO 级日志：输出当前使用的设备（GPU/CPU）
        self.logger.info(f"使用设置：{self.device}")
        
        # 添加调试信息，定位崩溃点
        self.logger.info("正在初始化 CrossEncoder...")
        try:
            # 拼接 BGE-Reranker 重排序模型的本地路径（rag_qa/models/bge-reranker-large）
            reranker_path = os.path.join(rag_qa_path, 'models', 'bge-reranker-large')
            # print(f'reranker_path--》{reranker_path}')
            # 初始化重排序模型：加载本地模型，指定运行设备（GPU/CPU）
            self.reranker = CrossEncoder(reranker_path, device=self.device)
            self.logger.info("CrossEncoder 初始化成功")
        except Exception as e:
            self.logger.error(f"CrossEncoder 初始化失败：{e}")
            raise
        
        self.logger.info("正在初始化 BGE-M3 嵌入函数...")
        try:
            # 拼接 BGE-M3 嵌入模型的本地路径（rag_qa/models/bge-m3）
            m3_path = os.path.join(rag_qa_path, 'models', 'bge-m3')
            # 初始化 BGE-M3 嵌入函数：
            # - model_name_or_path：本地模型路径
            # - use_fp16：仅当使用 GPU 时启用（提升推理速度）
            # - device：运行设备（GPU/CPU）
            self.embedding_function = BGEM3EmbeddingFunction(model_name_or_path=m3_path, use_fp16=(self.device == 'cuda'), device=self.device)
            self.logger.info("BGE-M3 初始化成功")
        except Exception as e:
            self.logger.error(f"BGE-M3 初始化失败：{e}")
            raise
        
        # print(f'self.dense_dim--》{self.embedding_function.dim}')
        # self.dense_dim--》{'dense': 1024, 'colbert_vecs': 1024, 'sparse': 250002}
        # 获取 BGE-M3 稠密向量的维度（默认 1024），用于 Milvus 集合 Schema 定义
        self.dense_dim = self.embedding_function.dim["dense"]
        # 初始化 Milvus 客户端：连接到指定的 Milvus 服务（http://host:port），指定数据库名
        self.client = MilvusClient(uri=f"http://{self.host}:{self.port}", db_name=self.database)
        # 调用私有化方法，创建（不存在时）或加载（已存在时）Milvus 集合
        self._create_or_load_collection()



    # ======================== 板块3：私有化方法-创建/加载Milvus集合 ========================
    # 类私有化方法（仅内部调用）：创建Milvus集合（不存在时）或加载集合（已存在时）
    def _create_or_load_collection(self):
        # 检查指定名称的集合是否已存在
        if not self.client.has_collection(self.collection_name):
            # 创建集合Schema（数据结构）：
            # - auto_id=False：禁用自动生成ID（使用自定义哈希ID）
            # - enable_dynamic_field=True：启用动态字段（兼容额外元数据）
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            # 为Schema添加ID字段：
            # - field_name="id"：字段名
            # - datatype=DataType.VARCHAR：字符串类型
            # - is_primary=True：设为主键（唯一标识）
            # - max_length=100：最大长度100
            schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=100)
            # 添加text字段：存储文档子块的文本内容，VARCHAR类型，最大长度65535（适配长文本）
            schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
            # 添加dense_vector字段：存储稠密向量，FLOAT_VECTOR类型，维度为BGE-M3的稠密向量维度
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=self.dense_dim)
            # 添加sparse_vector字段：存储稀疏向量，SPARSE_FLOAT_VECTOR类型（Milvus专用稀疏向量类型）
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
            # 添加parent_id字段：存储父块ID，VARCHAR类型，最大长度100
            schema.add_field(field_name="parent_id", datatype=DataType.VARCHAR, max_length=100)
            # 添加parent_content字段：存储父块完整内容，VARCHAR类型，最大长度65535
            schema.add_field(field_name="parent_content", datatype=DataType.VARCHAR, max_length=65535)
            # 添加source字段：存储学科类别（如ai），VARCHAR类型，最大长度50
            schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=50)
            # 添加timestamp字段：存储文档加载时间戳，VARCHAR类型，最大长度50
            schema.add_field(field_name="timestamp", datatype=DataType.VARCHAR, max_length=50)

            # 创建索引参数对象：为向量字段配置检索索引（提升检索速度）
            index_params = self.client.prepare_index_params()
            # 为稠密向量字段添加索引：
            # - field_name="dense_vector"：目标字段
            # - index_name="dense_index"：索引名
            # - index_type="IVF_FLAT"：索引类型（适合中小规模数据，检索精度高）
            # - metric_type="IP"：度量类型（内积，适配向量相似度计算）
            # - params={"nlist": 128}：索引参数（聚类数，平衡检索速度/精度）
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_index",
                index_type="IVF_FLAT",
                metric_type="IP",
                params={"nlist": 128}
            )
            # 为稀疏向量字段添加索引：
            # - field_name="sparse_vector"：目标字段
            # - index_name="sparse_index"：索引名
            # - index_type="SPARSE_INVERTED_INDEX"：稀疏向量专用索引
            # - metric_type="IP"：度量类型（内积）
            # - params={"drop_ratio_build": 0.2}：构建时丢弃20%低权重特征，减小索引体积
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_index",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={"drop_ratio_build": 0.2}
            )

            # 创建Milvus集合：应用定义的Schema和索引参数
            self.client.create_collection(collection_name=self.collection_name, schema=schema,
                                          index_params=index_params)
            # 记录INFO级日志：提示集合创建成功
            logger.info(f"已创建集合 {self.collection_name}")
        # 如果集合已存在
        else:
            # 记录INFO级日志：提示集合加载成功
            logger.info(f"已加载集合 {self.collection_name}")
        # 将集合加载到Milvus内存中，确保检索时无需额外加载，提升查询速度
        self.client.load_collection(self.collection_name)





    # ======================== 板块4：添加文档到向量库方法 ========================
    # 定义公有方法：将预处理后的文档列表转换为混合向量，批量插入/更新到Milvus
    def add_documents(self, documents):
        # print(f'documents--》{documents[0]}')
        # 提取所有文档的文本内容列表（page_content是Document对象的核心文本属性）
        texts = [doc.page_content for doc in documents]

        # 使用BGE-M3嵌入函数生成文本的混合向量（返回字典：dense-稠密向量，sparse-稀疏向量）
        embeddings = self.embedding_function(texts)
        # print(f'embeddings--》{embeddings}')
        # print(f'embeddings--》{embeddings.keys()}')
        # 初始化空列表：存储待插入Milvus的结构化数据
        data = []
        # 遍历文档列表，enumerate返回索引i和文档对象doc（i用于匹配对应向量）
        for i, doc in enumerate(documents):
            # 生成文档文本的MD5哈希值：作为唯一ID（避免重复插入），编码为utf-8
            text_hash = hashlib.md5(doc.page_content.encode('utf-8')).hexdigest()
            print(f'text_hash--》{text_hash}')
            print(f'text_hash--》{type(text_hash)}')
            # 初始化空字典：存储稀疏向量（Milvus要求的键值对格式）
            sparse_vector = {}
            # 获取第i个文档对应的稀疏向量行数据（scipy.sparse格式）
            row = embeddings["sparse"]._getrow(i)
            # row = embeddings["sparse"][i]:新版本milvus-model，支持这种获取稀疏向量的形式
            # indics = row.row
            # print(f'row--》{row}')
            # print(f'row--》{row.shape}')
            # 获取稀疏向量非零值的索引（仅存储非零值，节省空间）
            indics = row.indices
            # print(f'indics--》{indics}')
            # 获取稀疏向量非零值的具体数值
            values = row.data
            # 遍历索引和值，填充稀疏向量字典（索引为键，值为向量值）
            for idx, value in zip(indics, values):
                sparse_vector[idx] = value
            # print(f'sparse_vector--》{sparse_vector}')
            # print(f'sparse_vector--》{len(sparse_vector)}')
            # print(embeddings["dense"][i])
            # print(embeddings["dense"][i].shape)
            # 构造单条插入数据：包含所有字段的字典
            data.append({
                "id": text_hash,          # 主键：文本哈希值
                "text": doc.page_content, # 文档子块文本
                "dense_vector": embeddings["dense"][i].astype('float32'), # 稠密向量 (转换为 float32)
                "sparse_vector": sparse_vector, # 稀疏向量
                "parent_id": doc.metadata["parent_id"], # 父块 ID（从元数据读取）
                "parent_content": doc.metadata["parent_content"], # 父块内容（从元数据读取）
                "source": doc.metadata.get("source", "unknown"), # 学科来源（默认 unknown）
                "timestamp": doc.metadata.get("timestamp", "unknown") # 时间戳（默认 unknown）
            })
        # 检查是否有数据需要插入（避免空数据插入）
        if data:
            # 执行upsert操作：插入新数据，若ID重复则更新（覆盖旧数据）
            self.client.upsert(collection_name=self.collection_name, data=data)
            # 记录INFO级日志：输出插入/更新的文档数量
            logger.info(f"已插入或更新 {len(data)} 个文档")

    # ======================== 板块5：混合检索+重排序核心方法 ========================
    # 定义公有方法：执行稠密+稀疏混合检索，并重排序返回Top-M父文档
    # 参数说明：
    # - query：用户查询文本
    # - k：检索的Top-K数量（默认从配置类读取）
    # - source_filter：学科过滤条件（如'ai'，默认None不过滤）
    def hybrid_search_with_rerank(self, query, k=conf.RETRIEVAL_K, source_filter=None):
        # 为用户查询生成混合向量（传入列表格式，因为 embedding_function 要求批量输入）
        query_embeddings = self.embedding_function([query])
        # 提取查询的稠密向量（取第 0 个，因为仅输入 1 条查询）
        # print(f'query_embeddings---》{query_embeddings}')
        dense_query_vector = query_embeddings["dense"][0].astype('float32')
        # print(f'dense_query_vector--》{dense_query_vector.shape}')
        # 初始化空字典：存储查询的稀疏向量（Milvus检索格式）
        sparse_query_vector = {}
        # 获取查询稀疏向量的第0行数据（scipy.sparse格式）
        row = query_embeddings["sparse"]._getrow(0)
        # 获取稀疏向量非零值的索引
        indices = row.indices
        # 获取稀疏向量非零值的具体数值
        values = row.data
        # 填充查询稀疏向量字典（索引为键，值为向量值）
        for idx, value in zip(indices, values):
            sparse_query_vector[idx] = value
        # print(f'sparse_query_vector-->{sparse_query_vector}')
        # 构建过滤表达式：若指定source_filter，则过滤出对应学科的文档（如source == 'ai'）；否则为空（不过滤）
        filter_expr = f"source == '{source_filter}'" if source_filter else ""
        # print(f'filter_expr--》{filter_expr}')
        # 创建稠密向量检索请求：
        # - data：查询稠密向量（列表格式）
        # - anns_field：目标向量字段（dense_vector）
        # - param：检索参数（度量类型IP，nprobe=10：检索10个聚类，平衡速度/精度）
        # - limit：返回Top-K结果
        # - expr：过滤表达式（学科过滤）
        dense_request = AnnSearchRequest(
            data=[dense_query_vector],
            anns_field="dense_vector",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=k,
            expr=filter_expr
        )
        # 创建稀疏向量检索请求：
        # - data：查询稀疏向量（列表格式）
        # - anns_field：目标向量字段（sparse_vector）
        # - param：检索参数（度量类型IP，无额外参数）
        # - limit：返回Top-K结果
        # - expr：过滤表达式（学科过滤）
        sparse_request = AnnSearchRequest(
            data=[sparse_query_vector],
            anns_field="sparse_vector",
            param={"metric_type": "IP", "params": {}},
            limit=k,
            expr=filter_expr
        )

        # 创建加权排序器：稠密向量权重1.0，稀疏向量权重0.7（可根据效果调整）
        ranker = WeightedRanker(1.0, 0.7)
        # 执行混合检索：
        # - collection_name：目标集合
        # - reqs：稠密+稀疏检索请求列表
        # - ranker：加权排序器（融合两种检索结果）
        # - limit：最终返回Top-K结果
        # - output_fields：需要返回的字段（文本、父块ID、父块内容等）
        # - [0]：取第0个结果（因为仅输入1条查询）
        results = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_request, sparse_request],
            ranker=ranker,
            limit=k,
            output_fields=["text", "parent_id", "parent_content", "source", "timestamp"]
        )[0]
        # print(f'results--》{results}')
        # print(f'results--》{type(results)}')
        # print(f'results--》{len(results)}') # K个结果
        # _doc_from_hit方法将Milvus检索结果转换为Document对象列表：遍历每个结果，调用_doc_from_hit方法封装
        sub_chunks = [self._doc_from_hit(hit["entity"])for hit in results]
        # print(f'sub_chunks--》{len(sub_chunks)}')
        # 从子块列表中提取去重的父文档（避免重复返回同一父块的多个子块）
        parent_docs = self._get_unique_parent_docs(sub_chunks)
        # print(f'parent_docs--》{parent_docs}')
        # print(f'parent_docs--》{len(parent_docs)}')
        # 如果父文档数量小于2（1个或0个），跳过重排序，直接返回前CANDIDATE_M个
        if len(parent_docs) < 2:
            return parent_docs[:conf.CANDIDATE_M]
            # 如果有父文档（数量≥2），执行重排序

        if parent_docs:
            # 构建查询与父文档的配对列表：格式为[[查询文本, 父文档内容], ...]（重排序模型要求的输入格式）
            pairs = [[query, doc.page_content] for doc in parent_docs]
            # 使用BGE-Reranker模型计算每个配对的语义相似度得分（得分越高，匹配度越高）
            scores = self.reranker.predict(pairs)
            # print(f'scores--》{scores}')
            # 根据得分从高到低排序父文档：将得分与文档配对，排序后提取文档列表
            ranked_parent_docs = [doc for _, doc in sorted(zip(scores, parent_docs), reverse=True)]
        # 如果没有父文档，返回空列表
        else:
            ranked_parent_docs = []

        # 返回重排序后的前CANDIDATE_M个父文档（CANDIDATE_M为配置的最终返回数量）
        return ranked_parent_docs[:conf.CANDIDATE_M]

    # ======================== 板块6：私有化方法-父文档去重 ========================
    # 类私有化方法：从子块列表中提取去重的父文档（避免同一父块的多个子块重复返回）
    def _get_unique_parent_docs(self, sub_chunks):
        # 初始化空集合：存储已处理的父块内容（利用集合的唯一性去重）
        parent_contents = set()
        # 初始化空列表：存储去重后的父文档
        unique_docs = []
        # 遍历所有子块Document对象
        for chunk in sub_chunks:
            # 从子块元数据中获取父块内容，若不存在则使用子块自身内容
            parent_content = chunk.metadata.get("parent_content", chunk.page_content)
            # 子块的 metadata 中缺少 parent_content 这个键，或该键对应的值为空 —— 本质是文档「切分 / 入库环节」
            # 的边界场景或配置问题导致，而非代码逻辑错误（这也是为什么要用 get 方法加兜底逻辑）
            # 检查父块内容非空且未在去重集合中
            if parent_content and parent_content not in parent_contents:
                # 创建新的Document对象：内容为父块内容，元数据复用子块的元数据
                unique_docs.append(Document(page_content=parent_content, metadata=chunk.metadata))
                # 将父块内容添加到去重集合，避免重复
                parent_contents.add(parent_content)
            # 返回去重后的父文档列表
        return unique_docs

    # ======================== 板块7：私有化方法-结果转Document对象 ========================
    # 类私有化方法：将Milvus检索结果（hit）转换为langchain的Document对象（统一格式）
    def _doc_from_hit(self, hit):
        # 创建并返回Document对象：
        # - page_content：检索结果的文本内容
        # - metadata：包含父块ID、父块内容、学科来源、时间戳等元数据
        return Document(
            page_content=hit.get("text"),
            metadata={
                "parent_id": hit.get("parent_id"),
                "parent_content": hit.get("parent_content"),
                "source": hit.get("source"),
                "timestamp": hit.get("timestamp")
            }
        )

# ======================== 板块8：主函数执行入口 ========================
# 判断当前脚本是否为直接运行（而非被导入），若是则执行测试逻辑
if __name__ == "__main__":
    # 实例化VectorStore类（使用配置类的默认参数）
    vector_store = VectorStore()
    # 测试用：指定文档目录（注释状态）
    directory_path = r'C:\Users\L9090\PycharmProjects\LLM\Edu\rag_qa\data\ai_data'
    # 测试用：打印BGE-M3向量维度（注释状态）
    # print(f"embedding_function.dim--》{vector_store.embedding_function.dim}")
    # 测试用：预处理文档并插入向量库（注释状态）
    # documents = process_documents(directory_path)
    # vector_store.add_documents(documents)
    # 定义测试查询文本
    query = "AI学科的课程内容是什么"
    # 执行混合检索+重排序：指定查询、学科过滤为'ai'
    vector_store.hybrid_search_with_rerank(query, source_filter='ai')
    # results = vector_store.hybrid_search_with_rerank(query, source_filter='ai')
    # 打印检索结果（Document对象列表）
    # print(f'results-->{results}')
    # 打印检索结果数量
    # print(f'results-->{len(results)}')