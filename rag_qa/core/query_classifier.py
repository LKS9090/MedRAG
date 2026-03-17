# -*- coding:utf-8-*-
# ======================== 板块1：导入依赖库与路径配置 ========================
# 导入标准库：json用于解析数据集文件，os用于路径/文件操作
import json
import os
# 导入 PyTorch：深度学习框架核心库，用于模型构建和张量运算
import torch
# 导入sys：用于修改Python解释器的模块搜索路径
import sys
# 获取当前文件所在目录的绝对路径：__file__是当前脚本路径，abspath转绝对路径，dirname取目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 打印当前目录（注释保留）
# print(f'current_dir--》{current_dir}')
# 获取core文件所在的目录的绝对路径：当前目录的上一级（假设当前文件在rag_qa/core下）
rag_qa_path = os.path.dirname(current_dir)
# 获取根目录文件所在的绝对位置：rag_qa目录的上一级（项目根目录）
project_root = os.path.dirname(rag_qa_path)
# 将项目根目录添加到Python模块搜索路径的首位：确保导入base等自定义模块
sys.path.insert(0, project_root)
# 导入日志模块：自定义日志工具，用于记录运行信息/错误
from base import logger
# 导入numpy：数值计算库，用于评估指标的数组运算
import numpy as np
# 导入 Transformers 库：BERT分词器、分类模型、训练器、训练参数
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments
# 导入train_test_split：从sklearn导入，用于划分训练集/验证集
from sklearn.model_selection import train_test_split
# 导入分类评估指标：classification_report生成分类报告，confusion_matrix生成混淆矩阵
from sklearn.metrics import classification_report, confusion_matrix
"""
该代码实现了一个基于中文 BERT（bert-base-chinese）的用户查询文本二分类器，核心功能是将用户输入的查询（query）分为 “通用知识” 和 “专业咨询” 两类：
1. 核心能力：包含模型初始化 / 加载 / 保存、数据集加载与预处理、模型训练、性能评估、单条查询预测等完整流程；
2. 技术栈：基于transformers库实现 BERT 模型的训练与推理，sklearn完成数据划分和评估指标计算，PyTorch作为底层框架，支持 GPU/CPU 自动适配；
3. 应用场景：可集成到 RAG 系统中，根据查询类型调整检索策略（如专业咨询增强稀疏向量权重，通用知识侧重稠密向量）。
"""

# ======================== 板块2：定义QueryClassifier核心类 ========================
# 定义查询分类器类：封装BERT分类模型的所有功能（初始化、加载、训练、评估、预测）
class QueryClassifier:
    # ======================== 板块3：类初始化方法（__init__） ========================
    def __init__(self, model_path="bert_query_classifier"):
        # 初始化模型保存/加载路径：默认值为"bert_query_classifier"
        self.model_path = model_path
        # 拼接BERT预训练模型的路径：rag_qa_path下的models/bert-base-chinese
        bert_path = os.path.join(rag_qa_path, 'models', 'bert-base-chinese')
        # 注释保留：原硬编码路径（已替换为动态路径）
        # self.tokenizer = BertTokenizer.from_pretrained("../models/bert-base-chinese")
        # 加载中文BERT分词器：从指定路径加载预训练分词器
        self.tokenizer = BertTokenizer.from_pretrained(bert_path)
        # 初始化模型变量：初始为None，后续在load_model中赋值
        self.model = None
        # 确定计算设备：优先使用GPU（CUDA），无则使用CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 记录设备信息：写入日志，方便排查环境问题
        logger.info(f"使用设备: {self.device}")
        # 定义标签映射：将文本标签（通用知识/专业咨询）转为数字标签（0/1），适配BERT分类输出
        self.label_map = {"通用知识": 0, "专业咨询": 1}
        # 加载模型：调用load_model方法，初始化/加载模型
        self.load_model()

    # ======================== 板块4：模型加载方法（load_model） ========================
    def load_model(self):
        # 检查模型路径是否存在：判断是否有已训练的模型文件
        if os.path.exists(self.model_path):
            # 加载预训练模型：从指定路径加载已训练的BERT分类模型
            self.model = BertForSequenceClassification.from_pretrained(self.model_path)
            # 将模型移到指定设备（GPU/CPU）：保证模型在指定硬件上运行
            self.model.to(self.device)
            # 记录加载成功的日志：便于追踪模型加载状态
            logger.info(f"加载模型: {self.model_path}")
        else:
            # 初始化新模型：若无已训练模型，加载bert-base-chinese并初始化二分类头（num_labels=2）
            self.model = BertForSequenceClassification.from_pretrained("../models/bert-base-chinese", num_labels=2)
            # 打印模型（注释保留）
            # print(f'self.model--》{self.model}')
            # 将新模型移到指定设备
            self.model.to(self.device)
            # 记录初始化模型的日志：提示用户当前使用全新模型
            logger.info("初始化新 BERT 模型")



    # ======================== 板块5：模型保存方法（save_model） ========================
    def save_model(self):
        """保存模型"""  # 方法文档字符串：说明方法功能
        # 保存模型权重和配置：将模型保存到self.model_path路径
        self.model.save_pretrained(self.model_path)
        # 保存分词器：保证后续预测时使用相同的分词规则
        self.tokenizer.save_pretrained(self.model_path)
        # 记录保存成功的日志：提示模型保存路径
        logger.info(f"模型保存至: {self.model_path}")




    # ======================== 板块6：模型训练方法（train_model） ========================
    def train_model(self, data_file="training_dataset_hybrid_5000.json"):
        """训练 BERT 分类模型"""  # 方法文档字符串：说明方法功能
        # 加载数据集
        # 检查数据集文件是否存在（注释保留）
        # print(f'os.path.exists(data_file)---》{os.path.exists(data_file)}')
        if not os.path.exists(data_file):
            # 记录错误日志：数据集不存在时输出错误信息
            logger.error(f"数据集文件 {data_file} 不存在")
            # 抛出文件未找到异常：终止训练流程，提示用户
            raise FileNotFoundError(f"数据集文件 {data_file} 不存在")

        # 以UTF-8编码打开数据集文件：读取JSON格式的训练数据
        with open(data_file, "r", encoding="utf-8") as f:
            # 打印文件行内容（注释保留）
            # print(f'f.readlines()--》{f.readlines()}')
            # 逐行解析JSON数据：将每行字符串转为字典，组成数据集列表
            data = [json.loads(value) for value in f.readlines()]
            # 打印数据集内容/类型（注释保留）
            # print(f'data--》{data}')
            # print(f'data--》{type(data[0])}')

        # 提取所有查询文本：从数据字典中取出"query"字段，组成文本列表
        texts = [item["query"] for item in data]
        # 打印前2条文本/样本个数（注释保留）
        # print(f'texts--》{texts[:2]}')
        # print(f'样本个数texts--》{len(texts)}')
        # 提取所有标签：从数据字典中取出"label"字段，组成标签列表
        labels = [item["label"] for item in data]
        # 打印前2条标签（注释保留）
        # print(f'labels--》{labels[:2]}')
        # 数据划分：将文本和标签按8:2划分为训练集和验证集，random_state=42保证划分结果可复现
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42
        )
        # 打印训练集/验证集文本数量（注释保留）
        # print(f'train_texts--》{len(train_texts)}')
        # print(f'val_texts--》{len(val_texts)}')
        # 数据预处理：将训练/验证文本和标签转为BERT可接受的输入格式
        train_encodings, train_labels = self.preprocess_data(train_texts, train_labels)
        val_encodings, val_labels = self.preprocess_data(val_texts, val_labels)
        # 得到dataset对象：将编码和标签封装为PyTorch Dataset
        train_dataset = self.create_dataset(train_encodings, train_labels)
        val_dataset = self.create_dataset(val_encodings, val_labels)
        # 打印数据集样本/数量（注释保留）
        # print('取出一个样本', train_dataset[1])
        # print(f'验证集样本的个数--》{len(train_dataset)}')
        # 设置训练参数：配置 Trainer 的训练超参数
        training_args = TrainingArguments(
            output_dir="./bert_results",# 模型（检查点）以及日志保存的路径等，（原有注释保留）
            num_train_epochs=3, # 训练的轮次（原有注释保留）
            per_device_train_batch_size=8, # 训练的批次（原有注释保留）
            per_device_eval_batch_size=8, # 验证批次（原有注释保留）
            warmup_steps=20, # 学习率预热的步数（原有注释保留）：前 20 步学习率从 0 线性提升到设定值
            weight_decay=0.01, # 权重衰减系数（原有注释保留）：防止模型过拟合
            logging_dir="./bert_logs", # 日志保存路径：如果想生成这个文件夹，需要安装tensorboard（原有注释保留）
            logging_steps=10, # 每隔多少步打印日志（原有注释保留）
            eval_strategy="epoch", # 每轮都进行评估（原有注释保留）
            save_strategy="epoch", # 每轮都进行检查点的模型保存（原有注释保留）
            load_best_model_at_end=True, # Trainer 训练完成后，因 load_best_model_at_end=True，会自动把 ./bert_results 里的 “最优检查点权重” 加载到 self.model 中
            save_total_limit=1,  # 只保存一个检查点，其他被覆盖（原有注释保留）
            metric_for_best_model="eval_loss", # 评估最优模型的指标（验证集损失）（原有注释保留）
            fp16=True,  # 禁用混合精度（原有注释保留）：避免 GPU 不支持的情况
        )

        # 打印训练参数（注释保留）
        # print(f'training_args--》{training_args}')
        # 初始化Trainer：封装模型、训练参数、训练/验证集、评估指标计算函数
        trainer = Trainer(model=self.model, args=training_args,
                          train_dataset=train_dataset, eval_dataset=val_dataset,
                          compute_metrics=self.compute_metrics)
        # 开始训练模型：记录训练开始日志
        logger.info("开始训练BERT模型")
        # 执行训练：Trainer的核心训练方法
        trainer.train()
        # 保存训练好的模型：训练完成后保存模型和分词器
        self.save_model()

        # 对验证集进行训练好的模型验证：调用evaluate_model方法评估性能
        # val_texts-->原始的文本；val_labels--是标签数字（原有注释保留）
        self.evaluate_model(val_texts, val_labels)



    # ======================== 板块7：数据预处理方法（preprocess_data） ========================
    def preprocess_data(self, texts, labels):
        """预处理数据为 BERT 输入格式"""  # 方法文档字符串：说明方法功能
        # 对文本进行分词编码：
        # truncation=True：截断超过max_length的文本
        # padding='max_length'：不足max_length的文本补0到指定长度
        # max_length=128：文本最大长度为128（BERT常用值）
        # return_tensors="pt"：返回PyTorch张量格式
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding='max_length',
            max_length=128,
            return_tensors="pt"
        )
        # 将文本标签转为数字标签：通过label_map映射（通用知识→0，专业咨询→1）
        labels = [self.label_map[label] for label in labels]
        # 打印编码结果/形状、标签（注释保留）
        # print(f'encodings--》{encodings}')
        # print(f'encodings--》{encodings["input_ids"].shape}')
        # print(f'labels--》{labels}')
        # 返回编码后的张量和数字标签：供create_dataset使用
        return encodings, labels




    # ======================== 板块8：数据集创建方法（create_dataset） ========================
    def create_dataset(self, encodings, labels):
        # 自定义Dataset类：继承PyTorch的Dataset，实现数据封装
        class Dataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                # 调用父类初始化方法
                super().__init__()
                # 保存编码数据：BERT的输入（input_ids/attention_mask等）
                self.encodings = encodings
                # 保存数字标签
                self.labels = labels

            def __len__(self):
                # 返回数据集长度：标签列表的长度
                return len(self.labels)

            def __getitem__(self, idx): # 获取单个样本的张量
                # 按索引取单条数据：将编码的每个张量取第idx个元素，组成字典
                dicts = {key: value[idx] for key, value in self.encodings.items()}
                # 添加标签字段：将数字标签转为PyTorch张量，加入字典
                dicts["labels"] = torch.tensor(self.labels[idx])
                # 返回单条数据字典：适配Trainer的输入格式
                return dicts

        # 创建并返回Dataset实例：封装编码和标签
        return Dataset(encodings, labels)




    # ======================== 板块9：评估指标计算方法（compute_metrics） ========================
    def compute_metrics(self, eval_pred):
        """计算评估指标"""  # 方法文档字符串：说明方法功能
        # 解析评估预测结果：eval_pred包含模型输出（logits）和真实标签（labels）
        logits, labels = eval_pred
        # 计算预测标签：对logits取argmax（最大概率对应的类别）
        predictions = np.argmax(logits, axis=-1)
        # 计算准确率：预测标签与真实标签一致的比例
        accuracy = (predictions == labels).mean()
        # 返回准确率：Trainer会使用该指标监控训练
        return {"accuracy": accuracy}



    # ======================== 板块10：模型评估方法（evaluate_model） ========================
    def evaluate_model(self, texts, labels):
        """评估模型性能"""  # 方法文档字符串：说明方法功能
        # 仅对 texts 进行分词，labels 已为数字（原有注释保留）
        # 对验证集文本进行编码：参数与preprocess_data一致，保证格式统一
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )
        # 创建验证集Dataset对象
        dataset = self.create_dataset(encodings, labels)
        # 打印数据集长度/第一条样本（注释保留）
        print(f'len(dataset)-->{len(dataset)}')
        print(f'dataset[0]--->{dataset[0]}')
        # 初始化Trainer：仅加载模型，用于预测
        trainer = Trainer(model=self.model)
        # 对验证集进行预测：返回预测结果（predictions/logits、label_ids等）
        predictions = trainer.predict(dataset)
        # 打印预测结果（注释保留）
        print(f'predictions--》{predictions}')
        # 计算预测标签：对logits取argmax得到最终分类结果
        pred_labels = np.argmax(predictions.predictions, axis=-1)
        # 打印预测标签类型/真实标签（注释保留）
        # print(f'pred_labels--》{type(pred_labels)}')
        # print(f'predictions.label_ids--》{predictions.label_ids}')
        # 真实标签：验证集的数字标签
        true_labels = labels

        # 记录分类报告：写入日志，包含精确率、召回率、F1值等
        logger.info("分类报告:")
        logger.info(classification_report(
            true_labels,
            pred_labels,
            target_names=["通用知识", "专业咨询"]  # 映射数字标签为文本，便于阅读
        ))
        # 记录混淆矩阵：写入日志，展示分类错误情况
        logger.info("混淆矩阵:")
        logger.info(confusion_matrix(true_labels, pred_labels))



    # ======================== 板块11：单条查询预测方法（predict_category） ========================
    def predict_category(self, query):
        # 检查模型是否加载：防止未训练/加载模型时调用预测
        if self.model is None:
            # 模型未加载，记录错误：写入日志提示用户
            logger.error("模型未训练或加载")
            # 默认返回通用知识：兜底策略，避免程序崩溃
            return "通用知识"
        # 对查询进行编码：单条文本分词，padding=True自动补全，返回PyTorch张量
        encoding = self.tokenizer(query, truncation=True, padding=True, max_length=128, return_tensors="pt")
        # 将编码移到指定设备：保证模型和输入在同一设备（GPU/CPU）
        encoding = {k: v.to(self.device) for k, v in encoding.items()}
        # 不计算梯度，进行预测：torch.no_grad()禁用梯度计算，提升预测速度，节省内存
        with torch.no_grad():
            # 获取模型输出：将编码输入模型，得到logits（未归一化的概率）
            outputs = self.model(**encoding)
            # 打印输出/logits（注释保留）
            # print(f'outputs--》{outputs}')
            # logits = outputs.logits
            # print(f'logits--》{logits}')
            # # 获取预测结果：对logits取argmax，转为Python数值（item()）
            prediction = torch.argmax(outputs.logits, dim=1).item()
        # 根据预测结果返回类别：1→专业咨询，0→通用知识
        return "专业咨询" if prediction == 1 else "通用知识"




# ======================== 板块12：主函数（测试分类器） ========================
if __name__ == '__main__':
    # 实例化查询分类器：使用默认模型路径
    query_classify = QueryClassifier()
    # 训练模型（注释保留：可取消注释执行训练）
    # data_file = '../classify_data/model_generic_5000.json'
    # query_classify.train_model(data_file)
    # 测试预测功能：对"AI的课程大纲是什么"进行分类预测
    result = query_classify.predict_category(query="AI的课程大纲是什么")
    # 打印预测结果：验证分类器是否正常工作
    print(result)