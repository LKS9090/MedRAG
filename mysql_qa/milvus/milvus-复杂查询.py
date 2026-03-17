import random
from pymilvus import MilvusClient, DataType, AnnSearchRequest
import json


from pymilvus import RRFRanker
ranker = RRFRanker(100)
client = MilvusClient(uri="http://192.168.100.128:19530")

def complex_query():
    # # 定义schema
    client.use_database(db_name="milvus_demo")
    schema = client.create_schema(enable_dynamic_field=False)
    schema.add_field(field_name='film_id', datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name='filmVector', datatype=DataType.FLOAT_VECTOR, dim=5) # 向量字段
    schema.add_field(field_name="posterVector", datatype=DataType.FLOAT_VECTOR, dim=5) # 向量字段

    # 定义索引
    index_params = client.prepare_index_params()# 创建标准化的索引配置容器，用于存放后续多个字段的索引规则（支持给多向量字段分别配索引）
    # 给filmVector字段配置IVF_FLAT索引（L2相似度）
    index_params.add_index(
        field_name='filmVector',  # 要建索引的字段名（对应Schema中的filmVector）
        index_type="IVF_FLAT",  # 索引类型：IVF_FLAT（聚类分桶+暴力检索，准确率100%）
        metric_type="L2",  # 相似度规则：欧式距离（值越小越相似）
        params={"nlist": 128}  # IVF_FLAT的核心参数：分桶数=128（数据量10万级推荐值）
    )
    # 给posterVector字段配置自动索引（余弦相似度）
    index_params.add_index(
        field_name='posterVector',  # 要建索引的字段名（对应Schema中的posterVector）
        index_type="",  # 索引类型留空 → Milvus自动选最优索引
        metric_type="COSINE"  # 相似度规则：余弦相似度（值越大越相似）
    )

    # 创建集合
    # client.create_collection(collection_name='demo_v3', schema=schema, index_params=index_params)

    # 向量库中插入实体
    # entities = []
    # for  _ in range(1000):
    #     # 构造实体
    #     film_id = random.randint(1, 10000) # 左闭右闭
    #     film_vector = [random.random() for _ in range(5)]
    #     poster_vector = [random.random() for _ in range(5)]
    #     entity = {"film_id": film_id, "filmVector": film_vector, "posterVector": poster_vector}
    #     entities.append(entity)
    # print(entities)
    # client.insert(collection_name='demo_v3', data=entities)


    # 多向量查询（注意和批量向量查询不同）
    # 多向量搜索使用 hybrid_search() API 在一次调用中执行多个 ANN 搜索请求。每个 AnnSearchRequest 代表特定矢量场上的单个搜索请求。
    # 示例创建两个 AnnSearchRequest 实例以对两个向量字段执行单独的相似性搜索。
    # 创建多搜索请求 filmVector
    """
    检索类型	                     核心本质	                                通俗理解
    批量向量查询（Batch Search）	「单字段 + 多个查询向量」的检索	            用 10 个不同的"参考样本"，在「同一个特征维度」（比如电影内容向量）里分别找相似
    多向量查询（Hybrid Search）	    「多个字段 + 单个 / 多个查询向量」的检索	用 1 个 / 多个"参考样本"，在「多个特征维度」（比如电影内容向量 + 海报向量）里分别找相似，再融合结果
    """
    query_filmVector = [[0.8896863042430693, 0.370613100114602, 0.23779315077113428, 0.38227915951132996, 0.5997064603128835]]
    dense_search_params = {"data": query_filmVector,
                           "anns_field": "filmVector",# anns_field 是多向量字段检索的核心，指定要检索的向量字段 该参数值必须与集合模式中使用的值相同
                           "param": {"metric_type": "L2", "nprobe": 10},# nprobe 代表针对 IVF_FLAT 索引的检索参数--访问簇的数量
                           # 在检索 filmVector 字段时，Milvus 会先找到和查询向量最相似的 10 个桶，然后只在这 10 个桶里找相似向量，其他 118 个桶直接跳过
                           "limit": 2}
    
    request_1 = AnnSearchRequest(**dense_search_params)

    # 创建多搜索请求 posterVector
    query_posterVector = [[0.02550758562349764, 0.006085637357292062, 0.5325251250159071, 0.7676432650114147, 0.5521074424751443]]
    sparse_search_params = {"data": query_posterVector,
                            "anns_field": "posterVector",
                            # 该参数值必须与集合模式中使用的值相同。
                            "param": {"metric_type": "COSINE"},
                            "limit": 2
                            }
    request_2 = AnnSearchRequest(**sparse_search_params)

    reqs = [request_1, request_2]
    ranker = RRFRanker(100)# RRFR 算法的平滑系数 k=100

    res = client.hybrid_search(
        collection_name="demo_v3",
        reqs=reqs,
        ranker=ranker,
        limit=2,
        output_fields=["film_id", "filmVector", "posterVector"]
    )
    print( res)
    for hits in res:
        print("TopK results:")
        for hit in hits:
            print(hit)

if __name__ == '__main__':
    complex_query()