# -*-coding:utf-8-*-
import datetime

import pandas as pd
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
from datasets import Dataset
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
import json, os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

# 1. 加载医疗评估数据集
with open("rag_evaluate_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(f'医疗测试题数量：{len(data)}')

# 2. 转换为 RAGAS 格式
eval_data = {
    "question": [item["question"] for item in data],
    "answer": [item["answer"] for item in data],
    "contexts": [item["context"] for item in data],
    "ground_truth": [item["ground_truth"] for item in data]
}

dataset = Dataset.from_dict(eval_data)
print(f'评估数据集：{dataset}')

# 3. 配置医疗评估环境
llm = ChatOllama(model="qwen2.5:7b", base_url='http://localhost:11434')
embeddings = OllamaEmbeddings(model="mxbai-embed-large", base_url='http://localhost:11434')

# 4. 执行医疗 RAG 评估
result = evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,       # 忠实度：医疗答案是否基于检索内容
        answer_relevancy,   # 相关性：答案与问题的匹配度
        context_precision,  # 精确率：检索的医学文献质量
        context_recall      # 召回率：是否找到关键医学证据
    ],
    llm=llm,
    embeddings=embeddings
)

# 5. 输出并保存医疗评估结果
print("\n" + "="*60)
print("医疗 RAG 系统评估报告")
print("="*60)
print(result)

# 6. 生成详细报告
report_df = pd.DataFrame({
    '指标': ['忠实度', '相关性', '精确率', '召回率'],
    '得分': [
        result['faithfulness'],
        result['answer_relevancy'],
        result['context_precision'],
        result['context_recall']
    ],
    '医疗标准': ['≥0.90', '≥0.90', '≥0.85', '≥0.85']
})

print("\n详细评估报告:")
print(report_df.to_string(index=False))

# 7. 保存结果
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_file = f"medical_rag_evaluation_{timestamp}.csv"
report_df.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"\n评估报告已保存至：{output_file}")

# 8. 性能分析
avg_score = sum([result[metric] for metric in ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']]) / 4
print(f"\n综合得分：{avg_score:.3f}")

if avg_score >= 0.90:
    print("评级：⭐⭐⭐⭐⭐ 优秀（可上线）")
elif avg_score >= 0.85:
    print("评级：⭐⭐⭐⭐ 良好（建议优化）")
else:
    print("评级：⭐⭐⭐ 需改进（暂不上线）")







