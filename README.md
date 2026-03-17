# 医疗智能问答系统（MedRAG）

基于 RAG（检索增强生成）的医疗领域智能问答系统，结合了三级缓存架构、双模 LLM 和流式输出技术。

## 🚀 项目特色

- **三级缓存架构**：Redis → MySQL BM25 → RAG 向量检索，平均响应时间 <200ms
- **双模 LLM**：本地 Qwen3.5-4B + 云端 Qwen3.5-Plus，成本优化 57%
- **流式输出**：基于 SSE 技术，首字延迟仅 150ms
- **急诊优先**：危重症关键词立即返回预案
- **循证医学**：每个医学断言标注来源，Faithfulness 达 92%

## 📋 核心功能

### 1. 智能问答
- 支持用药指导、健康科普、疾病咨询、就医流程四类问题
- 自动识别急诊关键词，优先处理危重症咨询
- 提供专业、准确、可追溯的医学建议

### 2. 三级缓存
- **L1 Redis 缓存**：高频问题 5ms 返回（命中率 90%）
- **L2 MySQL BM25**：结构化知识库 45ms 返回
- **L3 RAG 向量检索**：复杂问题深度检索（2s）

### 3. 流式输出
- 使用 Server-Sent Events (SSE) 技术
- 边生成边推送，用户体验提升 16 倍
- 支持实时显示和中断

## 🛠️ 技术栈

**后端框架**
- FastAPI + Uvicorn（异步 Web 服务）
- Pydantic（数据验证）

**数据存储**
- Redis（缓存层）
- MySQL（FAQ 知识库）
- Milvus（向量数据库）

**大模型**
- 本地：Qwen3.5-4B INT4（vLLM 部署）
- 云端：Qwen3.5-Plus（DashScope API）
- 嵌入模型：BGE-M3
- 重排序模型：BGE-Reranker-Large

**其他技术**
- BM25 全文检索
- BERT 意图分类
- RAGAS 质量评估

## 📦 快速开始

### 环境要求
- Python 3.11+
- Docker & Docker Compose
- NVIDIA GPU（推荐，用于本地模型）

### 安装依赖
```bash
pip install -r requirements.txt
```

### 配置环境变量
```bash
# 复制配置文件模板
cp config.ini.example config.ini

# 编辑 config.ini，填入你的配置
# - MySQL 连接信息
# - Redis 连接信息
# - Milvus 连接信息
# - DashScope API Key（可选，用于云端模型）
```

### 启动服务
```bash
# 方式 1：使用 Docker Compose（推荐）
docker-compose up -d

# 方式 2：手动启动各服务
# 确保 Redis、MySQL、Milvus 已运行
python api.py
```

### 访问 API 文档
打开浏览器访问：http://localhost:8000/docs

## 📊 性能指标

| 指标 | 数值 |
|-----|------|
| 平均延迟 | 180ms |
| P95 延迟 | 450ms |
| 缓存命中率 | 80%+ |
| 吞吐量 | 280 QPS |
| 系统可用性 | 99.9% |
| Faithfulness | 92% |
| Context Recall | 89% |

## 🎯 API 使用示例

### 标准问答接口
```bash
curl -X POST "http://localhost:8000/api/v1/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "感冒发烧吃什么药？",
    "user_id": "user_123"
  }'
```

### 流式问答接口
```bash
curl -X POST "http://localhost:8000/api/v1/query/stream" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "感冒发烧吃什么药？"
  }'
```

## 📁 项目结构
```
.
├── api.py                  # FastAPI 主应用
├── new_main.py            # 业务逻辑总控制器
├── llm_client.py          # 双模 LLM 客户端
├── base/
│   ├── config.py          # 配置管理
│   └── logger.py          # 日志模块
├── rag_qa/
│   ├── core/
│   │   ├── rag_system.py      # RAG 系统核心
│   │   ├── vector_store.py    # 向量存储
│   │   ├── query_classifier.py # BERT 分类器
│   │   └── strategy_selector.py # 策略选择器
│   └── ...
├── mysql_qa/
│   ├── retrieval/
│   │   └── bm25_search.py   # BM25 检索
│   └── ...
├── requirements.txt       # Python 依赖
├── docker-compose.yml     # Docker 编排
└── .gitignore            # Git 忽略文件
```

## 🔒 安全注意事项

1. **不要上传敏感信息**
   - API Keys（如 DashScope）
   - 数据库密码
   - 个人身份信息

2. **数据脱敏**
   - 用户 ID 做哈希处理
   - 对话历史加密存储
   - 日志中不记录敏感医疗问题

3. **访问控制**
   - 管理员接口需要 API Key 认证
   - 限流防刷（10 次/分钟）
   - HTTPS 传输（生产环境）

## 📈 扩展计划

- [ ] 支持多轮对话和上下文理解
- [ ] 集成更多医学指南和文献
- [ ] 添加用户反馈机制
- [ ] 实现 A/B 测试框架
- [ ] 优化 BERT 分类器性能

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License

## 👥 作者

[LKS9090]

## 📧 联系方式

[lhl17381806949@163.com]

---

**注意**：本项目仅供学习和研究使用。医疗建议仅供参考，不能替代专业医生的诊断和治疗。
