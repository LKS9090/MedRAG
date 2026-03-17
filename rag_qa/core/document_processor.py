# 这个脚本讲义的代码架构图没有体现，需要进行补充

# ======================== 板块1：导入依赖与路径配置 ========================
# 导入操作系统相关模块，用于路径处理、目录遍历等
import os
# 从langchain社区库导入文本文件加载器，用于加载TXT文本
from langchain_community.document_loaders import TextLoader
# 从langchain社区库导入Markdown文件加载器，用于加载MD格式文件
from langchain_community.document_loaders.markdown import UnstructuredMarkdownLoader
# 从langchain导入Markdown专用文本切分器，适配MD的标题/列表等结构
from langchain.text_splitter import MarkdownTextSplitter
# 导入datetime模块，用于生成时间戳元数据
from datetime import datetime
# 导入sys模块，用于修改Python的模块搜索路径
import sys

# 获取当前文件的绝对路径（__file__表示当前脚本文件路径，os.path.abspath()转换为绝对路径）
path1 = os.path.abspath(__file__)# 当前绝对路径
# print(f'path1--》{path1}')
# 获取当前文件所在的目录路径（os.path.dirname()提取路径中的目录部分）
path2 = os.path.dirname(__file__)# 当前文件所在目录
# print(f'path2--》{path2}')
# 等价于path2，重新赋值为current_dir，语义更清晰，后续统一使用该变量
current_dir = os.path.dirname(os.path.abspath(__file__))# 当前文件所在目录
# print(f'current_dir--》{current_dir}')

# 获取core目录的上级目录（rag_qa目录）路径，因为current_dir是core目录
rag_qa_path = os.path.dirname(current_dir)
# print(f'rag_qa_path--》{rag_qa_path}')
# 将rag_qa目录添加到Python的模块搜索路径首位，确保能导入edu_document_loaders等自定义模块
sys.path.insert(0, rag_qa_path)

# 获取项目根目录（rag_qa的上级目录）路径
project_root = os.path.dirname(rag_qa_path)
# 将项目根目录添加到模块搜索路径，兜底确保所有自定义模块可导入
sys.path.insert(0, project_root)

# 从自定义模块导入多模态文件加载器（OCR解析PDF/Word/PPT/图片）
from edu_document_loaders import OCRPDFLoader, OCRDOCLoader, OCRPPTLoader, OCRIMGLoader
# 从自定义模块导入中文递归文本切分器（规则驱动，适配中文文本切分）
from edu_text_spliter import ChineseRecursiveTextSplitter
# 从基础模块导入日志器和配置类，用于日志输出和参数配置
from base import logger, Config


"""
该代码是一个多模态文档预处理核心模块，面向 RAG（检索增强生成）问答系统设计，核心实现三大功能：
1.多类型文件加载：支持加载 TXT、PDF、Word、PPT、图片（JPG/PNG）、Markdown 等多模态文件，通过 OCR 解析图片 / PDF 中的文本，自动过滤不支持的文件类型；
2.元数据增强：为加载的文档添加学科来源、文件路径、时间戳等元数据，便于后续检索溯源；
3.分层文本切分：对加载的文档按 “父块 - 子块” 两级切分，Markdown 文件用专用切分器，其他文件用中文递归切分器，精准控制切分长度和重叠度，生成带唯一 ID、父块关联信息的文本子块，适配大模型上下文窗口和向量检索要求。
"""
# 实例化配置类，加载预设的切分参数（如父块/子块长度、重叠度）
conf = Config()

# ======================== 板块2：定义文件加载器映射字典 ========================
# 定义支持的文件扩展名与对应加载器的映射字典，实现“扩展名→加载器”的快速匹配
document_loaders = {
    # 文本文件（.txt）：使用langchain原生TextLoader加载
    ".txt": TextLoader,
    # PDF文件（.pdf）：使用自定义OCRPDFLoader加载（含OCR解析图片/表格）
    ".pdf": OCRPDFLoader,
    # Word文件（.docx）：使用自定义OCRDOCLoader加载（OCR解析文档内容）
    ".docx": OCRDOCLoader,
    # PPT文件（.ppt）：使用自定义OCRPPTLoader加载（OCR解析幻灯片内容）
    ".ppt": OCRPPTLoader,
    # PPTX文件（.pptx）：复用OCRPPTLoader加载
    ".pptx": OCRPPTLoader,
    # JPG图片（.jpg）：使用自定义OCRIMGLoader加载（OCR提取图片文本）
    ".jpg": OCRIMGLoader,
    # PNG图片（.png）：复用OCRIMGLoader加载
    ".png": OCRIMGLoader,
    # Markdown文件（.md）：使用langchain原生UnstructuredMarkdownLoader加载
    ".md": UnstructuredMarkdownLoader
}

# ======================== 板块3：定义多类型文档加载函数 ========================
# 定义函数：从指定目录加载所有支持类型的文件，并为文档添加元数据
# 参数directory_path：待加载文件的根目录路径
def load_documents_from_directory(directory_path):
    # 初始化空列表，用于存储所有加载成功的文档对象
    documents = []
    # 获取支持的文件扩展名集合（从document_loaders字典的键中提取）
    supported_extensions = document_loaders.keys()
    # print(f'supported_extensions--》{supported_extensions}')
    # 从目录名提取学科类别：如目录名"ai_data"→替换"_data"为空→得到"ai"
    # print(f'1---》{os.path.basename(directory_path)}')
    source = os.path.basename(directory_path).replace("_data", "")
    # print(f'source-->{source}')
    # 递归遍历指定目录及其所有子目录（os.walk()自动处理多层子目录）
    # root：当前遍历到的目录路径；_：当前目录下的子目录列表（忽略）；files：当前目录下的文件列表
    for root, _, files in os.walk(directory_path):
        # os.walk()是「封装好的递归目录遍历工具」自动递归遍历指定目录及其所有子目录，每次迭代返回三个值
        # print(f'root---》{root}')
        # print(f'files---》{files}')
        # 遍历当前目录下的所有文件
        for file in files:
            # 拼接文件的完整绝对路径（根目录+文件名）
            file_path = os.path.join(root, file)
            # print(f'file_path--》{file_path}')
            # print(os.path.splitext(file_path))
            # 拆分文件路径为“文件名+扩展名”，取扩展名并转换为小写（统一格式，避免大小写问题）
            file_extension = os.path.splitext(file_path)[1].lower()
            # print(f'file_extension--》{file_extension}')
            # 检查当前文件的扩展名是否在支持的列表中
            if file_extension in supported_extensions:
                # 使用try-except捕获文件加载过程中的异常（如文件损坏、权限不足）
                try:
                    # 根据扩展名从字典中获取对应的加载器类（如.txt→TextLoader）
                    loader_class = document_loaders[file_extension]
                    # 实例化加载器对象：TXT文件指定UTF-8编码，避免中文乱码；其他文件直接传路径
                    if file_extension == ".txt":
                        loader = loader_class(file_path, encoding="utf-8")
                    else:
                        loader = loader_class(file_path)
                    # 调用加载器的load()方法加载文件，返回文档对象列表（每个对象含内容和元数据）
                    loaded_docs = loader.load()
                    # print(f'\nloaded_docs--》{loaded_docs}')
                    # print(f'\nloaded_docs--》{len(loaded_docs)}')
                    # 遍历加载的每个文档对象，添加自定义元数据
                    for doc in loaded_docs:
                        # 添加学科来源元数据（如"ai"）
                        doc.metadata["source"] = source
                        # 添加文件完整路径元数据，便于溯源
                        doc.metadata["file_path"] = file_path
                        # 添加当前时间戳元数据（ISO格式），记录加载时间
                        doc.metadata["timestamp"] = datetime.now().isoformat()
                    # print(f'loaded_docs111--》{loaded_docs}')
                    # 将当前文件加载的文档列表合并到总列表中
                    documents.extend(loaded_docs)
                    # 记录INFO级日志：成功加载文件
                    logger.info(f"成功加载文件: {file_path}")
                # 捕获所有加载异常（如OCR解析失败、文件不存在）
                except Exception as e:
                    # 记录ERROR级日志：加载失败，包含文件路径和错误信息
                    logger.error(f"加载文件 {file_path} 失败: {str(e)}")
            # 如果文件扩展名不在支持列表中
            else:
                # 记录WARNING级日志：提示不支持的文件类型
                logger.warning(f"不支持的文件类型: {file_path}")
    # 函数返回：所有加载成功且添加元数据的文档列表
    return documents

# ======================== 板块4：定义文档分层切分核心函数 ========================
# 定义函数：处理加载的文档，按“父块-子块”两级切分，返回最终子块列表
# 参数说明：
# - directory_path：文档根目录路径
# - parent_chunk_size：父块切分长度（默认从配置类读取）
# - child_chunk_size：子块切分长度（默认从配置类读取）
# - chunk_overlap：切分块的重叠长度（默认从配置类读取）
def process_documents(directory_path, parent_chunk_size=conf.PARENT_CHUNK_SIZE,
                     child_chunk_size=conf.CHILD_CHUNK_SIZE,
                     chunk_overlap=conf.CHUNK_OVERLAP):
    # 调用加载函数，获取指定目录下所有加载完成的文档列表
    documents = load_documents_from_directory(directory_path)
    # 记录INFO级日志：加载的文档总数
    logger.info(f"加载的文档数量: {len(documents)}")

    # 初始化通用父块切分器：使用中文递归切分器，按父块长度和重叠度配置
    parent_splitter = ChineseRecursiveTextSplitter(chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap)
    # 初始化通用子块切分器：使用中文递归切分器，按子块长度和重叠度配置
    child_splitter = ChineseRecursiveTextSplitter(chunk_size=child_chunk_size, chunk_overlap=chunk_overlap)
    # 初始化Markdown专用父块切分器：适配MD的结构（标题、列表等）
    markdown_parent_splitter = MarkdownTextSplitter(chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap)
    # 初始化Markdown专用子块切分器：复用MD切分逻辑，适配子块长度
    markdown_child_splitter = MarkdownTextSplitter(chunk_size=child_chunk_size, chunk_overlap=chunk_overlap)

    # 初始化空列表，用于存储最终生成的所有子块
    child_chunks = []
    # 遍历所有加载的文档，enumerate返回索引i和文档对象doc（i用于生成唯一ID）
    for i, doc in enumerate(documents):
        # print(f'doc--》{doc}')
        # print(doc.metadata.get("file_path", ''))
        # # 获取文件的扩展名
        # print(os.path.splitext(doc.metadata.get("file_path", '')))
        # 从文档元数据中获取文件路径，拆分扩展名并转小写（判断是否为MD文件）
        file_extension = os.path.splitext(doc.metadata.get("file_path", ''))[1].lower()
        # print(f'file_extension--》{file_extension}')
        # 判断当前文档是否为Markdown文件（扩展名是否为.md）
        is_markdown = (file_extension == '.md')
        # print(f'is_markdown--》{is_markdown}')
        # 选择父块切分器：MD文件用专用切分器，其他用通用中文切分器
        parent_splitter_to_use = markdown_parent_splitter if is_markdown else parent_splitter
        print(f'parent_splitter_to_use-->{parent_splitter_to_use}')
        # 选择子块切分器：MD文件用专用切分器，其他用通用中文切分器
        child_splitter_to_use = markdown_child_splitter if is_markdown else child_splitter
        # 记录INFO级日志：当前处理的文件路径和使用的切分器类型
        logger.info(f"处理文档: {doc.metadata['file_path']}, 使用切分器: {'Markdown' if is_markdown else 'ChineseRecursive'}")
        # 使用选定的父块切分器切分当前文档（传入列表格式，因为split_documents要求入参为列表）
        parent_docs = parent_splitter_to_use.split_documents([doc])
        # print(f'parent_docs--》{parent_docs}')
        print(f'parent_docs--》{len(parent_docs)}')
        # 遍历切分后的父块，enumerate返回索引j和父块文档parent_doc（j用于生成唯一ID）
        for j, parent_doc in enumerate(parent_docs):
            # 为父块生成唯一ID：格式为“doc_文档索引_父块索引”（如doc_0_parent_1）
            parent_id = f"doc_{i}_parent_{j}"
            # # 将父块 ID 添加到元数据
            # parent_doc.metadata["parent_id"] = parent_id
            # # 将父块内容存储到元数据
            # parent_doc.metadata["parent_content"] = parent_doc.page_content

            # 使用选定的子块切分器切分当前父块，生成更细粒度的子块
            sub_chunks = child_splitter_to_use.split_documents([parent_doc])
            # print(f'sub_chunks--》{sub_chunks}')
            # print(f'sub_chunks--》{len(sub_chunks)}')
            # 遍历切分后的子块，enumerate返回索引k和子块文档sub_chunk（k用于生成唯一ID）
            for k, sub_chunk in enumerate(sub_chunks):
                # print(f'原始的sub_chunk--》{sub_chunk}')
                # 为子块添加父块ID元数据，建立父子关联
                sub_chunk.metadata["parent_id"] = parent_id
                # 为子块添加父块完整内容元数据，保留上下文
                sub_chunk.metadata["parent_content"] = parent_doc.page_content
                # 为子块生成唯一ID：格式为“父块ID_child_子块索引”（如doc_0_parent_1_child_0）
                sub_chunk.metadata["id"] = f"{parent_id}_child_{k}"
                # print(f'修改后的sub_chunk--》{sub_chunk}')
                # 将当前子块添加到总子块列表中
                child_chunks.append(sub_chunk)

    # 记录INFO级日志：最终生成的子块总数
    logger.info(f"子块数量: {len(child_chunks)}")
    # 函数返回：所有带唯一ID、父子关联元数据的子块列表
    return child_chunks

# ======================== 板块5：主函数执行入口 ========================
# 判断当前脚本是否为直接运行（而非被导入），若是则执行以下逻辑
if __name__ == '__main__':
    # 定义待处理的文档目录路径（r前缀表示原始字符串，避免Windows路径反斜杠转义）
    directory_path = r'C:\Users\L9090\PycharmProjects\LLM\Edu\rag_qa\data\ai_data'
    # 可选：单独调用加载函数，查看加载的文档列表
    # documents = load_documents_from_directory(directory_path)
    # print(documents)
    # 调用核心处理函数，传入目录路径，获取切分后的子块列表
    child_chunks = process_documents(directory_path)
    # 可选：打印第一个子块，验证切分结果
    # print(f'child_chunks--》{child_chunks[0]}')