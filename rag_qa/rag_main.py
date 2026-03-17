# -*-coding:utf-8-*-
# ======================== 板块1：导入依赖库与路径配置 ========================
# 导入os库：用于处理文件/目录路径
import os
# 导入sys库：用于修改Python模块搜索路径，确保能导入项目内的自定义模块
import sys
# 获取当前文件所在目录的绝对路径：__file__是当前脚本路径，abspath转绝对路径，dirname取目录（即rag_qa目录）
rag_qa_path  = os.path.dirname(os.path.abspath(__file__))
# 打印当前目录路径（注释保留，用于调试）
# print(f'current_dir--》{rag_qa_path }')
# 将rag_qa目录添加到Python模块搜索路径首位：确保导入core、base等子模块
sys.path.insert(0, rag_qa_path)
# 拼接core目录路径：rag_qa目录下的core子目录（存放核心功能模块）
core_path = os.path.join(rag_qa_path, 'core')
# 将core目录添加到模块搜索路径：确保直接导入core下的模块（如document_processor）
sys.path.insert(0, core_path)
# 获取根目录文件所在的绝对位置：rag_qa目录的上一级（项目根目录）
project_root = os.path.dirname(rag_qa_path)
# 将项目根目录添加到模块搜索路径：进一步确保所有自定义模块可导入
sys.path.insert(0, project_root)

# 导入项目配置类和日志工具：Config读取全局配置（如API Key、Milvus地址），logger记录运行日志
from base import Config, logger
from core.document_processor import process_documents # 导入处理文档的函数（原有注释保留）：用于解析、切分文档
from core.vector_store import VectorStore # 导入向量数据库操作类：用于文档入库和检索
from core.rag_system import RAGSystem # 导入RAG系统核心类：封装检索+生成答案逻辑
from openai import OpenAI # 使用 OpenAI 接口（原有注释保留）：适配DashScope API的OpenAI兼容接口

"""
该代码是 EduRAG 系统的主入口脚本，核心支持两种运行模式：
1.数据处理模式：解析指定目录下的文档（如课程资料），将文档切分、处理后存入 Milvus 向量数据库，为后续检索提供知识库；
2.交互式查询模式：启动交互式问答界面，接收用户的学科问题和类别过滤条件，调用 RAG 系统（结合向量数据库检索 + 通义千问大模型）生成精准答案。
整体实现了 “文档入库→交互式问答” 的全流程封装，支持通过命令行参数切换运行模式，具备完善的异常处理和日志记录能力。
"""


# ======================== 板块2：全局配置初始化 ========================
# 创建Config实例：读取项目全局配置文件（如API Key、Milvus配置、文档切分参数等）
conf = Config()

# ======================== 板块3：定义主函数（系统核心逻辑） ========================
# 定义主函数：接收两个参数，query_mode控制运行模式（True=查询模式，False=数据处理模式），directory_path指定文档目录
def main(query_mode=True, directory_path="data"):

    #   初始化 DashScope API 客户端 (通过 OpenAI 接口)（原有注释保留）
    #   确保环境变量 DASHSCOPE_API_KEY 和 DASHSCOPE_BASE_URL 已设置（原有注释保留）
    # ======================== 3.1 初始化DashScope/OpenAI客户端 ========================
    try:
        # 创建OpenAI客户端实例：适配DashScope API，使用配置文件中的API Key和Base URL
        client = OpenAI(api_key=conf.DASHSCOPE_API_KEY,
                        base_url=conf.DASHSCOPE_BASE_URL)

    except Exception as e:
        # 记录客户端初始化失败日志：包含具体异常信息，便于排查（如API Key无效）
        logger.error(f"初始化 OpenAI 客户端失败 (请检查 API Key 和 Base URL): {e}")
        # 如果客户端初始化失败，可能无法继续，取决于模式（原有注释保留）
        if query_mode: # 查询模式下必须要有 LLM 生成答案，因此直接退出
             print("错误：无法初始化语言模型客户端，无法进入查询模式。")
             return
        # 数据处理模式可能不需要 LLM，可以继续，但最好记录错误（原有注释保留）
        client = None # 标记客户端不可用，避免后续调用报错

    # ======================== 3.2 定义LLM调用函数（统一封装DashScope调用） ========================
    # 定义 LLM 调用函数 (仅在需要时定义和使用)（原有注释保留）
    def call_dashscope(prompt):
        if not client: # 检查客户端是否可用（初始化失败则为None）
            logger.error("LLM 客户端未初始化，无法调用 call_dashscope")
            return f"错误: LLM客户端不可用" # 返回错误提示，避免程序崩溃
        try:
            # 调用Chat Completions API：传入模型名称、消息列表（system+user）
            completion = client.chat.completions.create(
                model=conf.LLM_MODEL, # 使用配置文件中的模型名称（如qwen3.5-plus）
                messages=[
                    {"role": "system", "content": "你是一个有用的助手."}, # 系统提示词，定义模型行为
                    {"role": "user", "content": prompt}, # 用户提示词，传入待处理的文本
                ]
                # 可以添加 temperature 等参数（原有注释保留）：可扩展生成参数，如temperature=0.1
            )
            # 打印API返回结果（注释保留，用于调试）
            # print(f'completion--》{completion}')
            # 判断返回结果是否有效：有choices且第一个choice有message
            if completion.choices and completion.choices[0].message:
                 # 返回大模型生成的文本内容
                 return completion.choices[0].message.content
            else:
                 # 记录无效响应日志：无choices或无message时
                 logger.error("LLM API 调用返回无效响应或空消息")
                 return "错误: LLM返回无效响应" # 返回兜底错误提示
        except Exception as e:
            # 记录API调用失败日志：包含具体异常信息
            logger.error(f"LLM API (call_dashscope) 调用失败: {e}")
            return f"错误: 调用LLM失败 - {e}" # 返回含异常信息的错误提示

    # 测试LLM调用函数（注释保留，用于调试）
    # print(call_dashscope(prompt='你是谁'))

    # ======================== 3.3 初始化向量数据库VectorStore ========================
    try:
        # 创建VectorStore实例：连接Milvus向量数据库，使用配置文件中的参数
        vector_store = VectorStore(
            collection_name=conf.MILVUS_COLLECTION_NAME, # Milvus集合名称
            host=conf.MILVUS_HOST, # Milvus服务器地址
            port=conf.MILVUS_PORT, # Milvus端口号
            database=conf.MILVUS_DATABASE_NAME, # Milvus数据库名称
        )
    except Exception as e:
        # 记录向量数据库初始化失败日志：包含具体异常信息
        logger.error(f"初始化 VectorStore 失败 (请检查 Milvus 连接配置): {e}")
        # 打印错误提示，直接退出程序（向量数据库是核心依赖）
        print("错误：无法连接到向量数据库，程序无法继续。")
        return

    # ======================== 3.4 模式分支：数据处理模式/查询模式 ========================
    # 根据模式执行不同操作（原有注释保留）
    if not query_mode:
        # --- 数据处理模式 ---（原有注释保留）
        logger.info("进入数据处理模式...") # 记录进入数据处理模式的日志
        total_chunks_added = 0 # 初始化计数器：统计总共添加的文档块数量
        # 遍历配置文件中定义的有效学科来源（如ai、java等）
        for source_dir in conf.VALID_SOURCES:
            # 拼接文档目录路径：指定的根目录 + 学科目录（如data/ai_data）
            dir_path = os.path.join(directory_path, f"{source_dir}_data")
            # 判断该学科目录是否存在
            if os.path.exists(dir_path):
                logger.info(f"开始处理目录: {dir_path}") # 记录开始处理该目录的日志
                try:
                    # 调用文档处理函数：解析目录下的文档，切分为父/子文档块
                    chunks = process_documents(
                        dir_path, # 文档目录
                        conf.PARENT_CHUNK_SIZE, # 父文档块大小（配置文件定义）
                        conf.CHILD_CHUNK_SIZE, # 子文档块大小（配置文件定义）
                        conf.CHUNK_OVERLAP, # 文档块重叠长度（配置文件定义）
                    )
                    # 如果处理后有文档块
                    if chunks:
                        # 将文档块添加到向量数据库
                        vector_store.add_documents(chunks)
                        # 累加文档块数量
                        total_chunks_added += len(chunks)
                        # 记录处理成功的日志：包含该目录添加的文档块数量
                        logger.info(f"成功处理目录 {dir_path}，添加了 {len(chunks)} 个文档块")
                    else:
                        # 记录无有效文档的日志
                        logger.info(f"目录 {dir_path} 未发现有效文档或处理结果为空")
                except Exception as e:
                    # 记录处理目录失败的日志：包含具体异常信息
                    logger.error(f"处理目录 {dir_path} 时出错: {e}")
            else:
                # 记录目录不存在的警告日志
                logger.warning(f"目录 {dir_path} 不存在，跳过处理")
        # 记录数据处理完成的日志：包含总添加的文档块数量
        logger.info(f"数据处理完成，共添加了 {total_chunks_added} 个文档块到向量存储")
    else:
        # --- 交互式查询模式 ---（原有注释保留）
        # 再次检查LLM客户端是否可用（查询模式必须依赖LLM）
        if not client: # 再次检查 LLM 客户端是否必须且可用（原有注释保留）
            print("错误：查询模式需要语言模型客户端，但初始化失败。")
            return # 退出程序

        logger.info("进入交互式查询模式...") # 记录进入查询模式的日志
        try:
            # 创建RAGSystem实例：传入向量数据库和LLM调用函数，初始化RAG系统
            rag_system = RAGSystem(vector_store, call_dashscope)
        except Exception as e:
             # 记录RAG系统初始化失败的日志
             logger.error(f"初始化 RAGSystem 失败: {e}")
             # 打印错误提示，退出程序
             print("错误：无法初始化 RAG 系统，无法进入查询模式。")
             return

        # 获取配置文件中的有效学科来源（如ai、java），用于提示用户
        valid_sources = conf.VALID_SOURCES
        # 打印欢迎信息，提示支持的学科类别
        print("\n欢迎使用 EduRAG 交互式查询系统！")
        print(f"支持的学科类别：{valid_sources}")
        print("输入您的问题，或输入 'exit' 退出。")
        # 启动无限循环，接收用户输入
        while True:
            # 获取用户输入的问题
            query = input("\n请输入您的问题：")
            # 如果用户输入exit（不区分大小写），退出循环
            if query.lower() == "exit":
                logger.info("用户退出查询模式") # 记录用户退出的日志
                print("再见！") # 打印退出提示
                break # 终止循环

            # 获取用户输入的学科过滤条件，去除首尾空格
            source_filter_input = input(f"请输入学科类别 ({'/'.join(valid_sources)}) (直接回车默认不过滤)：").strip()
            source_filter = None  # 默认不过滤（原有注释保留）
            # 打印用户输入/过滤条件（注释保留，用于调试）
            # print(f'source_filter_input-->{source_filter_input}')
            # print(f'source_filter-->{source_filter}')
            # 如果用户输入了过滤条件
            if source_filter_input:
                # 检查输入的类别是否在有效列表中
                if source_filter_input in valid_sources:
                    source_filter = source_filter_input # 设置过滤条件
                    logger.info(f"用户选择了学科过滤: {source_filter}") # 记录用户选择的过滤条件
                else:
                    # 记录无效类别警告日志
                    logger.warning(
                        f"无效的学科类别 '{source_filter_input}'，将不过滤"
                    )
                    # 打印提示信息，告知用户输入无效
                    print(f"提示：输入的学科 '{source_filter_input}' 无效，将不过滤。")

            try:
                # 打印生成答案的提示
                print("正在生成答案，请稍候...")
                # 调用RAG系统生成答案：传入用户问题和学科过滤条件
                answer = rag_system.generate_answer(query, source_filter=source_filter)
                # 打印分隔线，美化输出
                print("-" * 30)
                print(f"问题: {query}") # 打印用户问题
                print(f"回答: {answer}") # 打印生成的答案
                print("-" * 30) # 打印分隔线
            except Exception as e:
                # 记录处理查询失败的日志：包含具体异常信息
                logger.error(f"处理查询 '{query}' 时失败: {str(e)}")
                # 打印友好的错误提示
                print(f"抱歉，处理您的问题时遇到了错误，请稍后重试或联系管理员。\n")

# ======================== 板块4：主程序入口与命令行参数解析 ========================
if __name__ == '__main__':
    # 测试数据处理模式的示例（注释保留，用于调试）
    # main(query_mode=False, directory_path="/Users/ligang/Desktop/EduRAG课堂资料/codes/integrated_qa_system/rag_qa/data")
    # 或者通过命令行参数控制（原有注释保留）
    # 导入argparse库：用于解析命令行参数
    import argparse  # 导入Python内置的argparse库：专门用于解析命令行参数，替代手动处理sys.argv，是脚本标准化的核心工具

    # 创建参数解析器：描述脚本功能（原有注释保留）
    # 创建ArgumentParser实例（参数解析器核心对象）：
    # - description参数：用户输入`-h/--help`时，会显示该描述文本，说明脚本的核心作用（EduRAG系统主入口）
    parser = argparse.ArgumentParser(description="EduRAG System Main Entry Point")

    # 添加数据处理模式参数：--data-processing，传入则启用数据处理模式（原有注释保留）
    # 定义「开关型可选参数」--data-processing：
    # - --前缀：标识是“可选参数”（用户可传可不传）；
    # - action='store_true'：核心属性，意为“传入该参数则值为True，不传则为False”（无需跟值，仅作为开关）；
    # - help参数：-h/--help时显示的说明，告知用户该参数的作用（启用数据处理模式，替代默认的查询模式）
    parser.add_argument('--data-processing', action='store_true',
                        help='Run in data processing mode instead of query mode.')

    # 添加文档目录参数：--data-dir，指定文档目录，默认值为./data（原有注释保留）
    # 定义「值型可选参数」--data-dir：
    # - type=str：限定参数值的类型为字符串（因为是目录路径，必须是字符串）；
    # - default='./data'：默认值，用户不传该参数时，自动使用./data作为文档目录；
    # - help参数：说明该参数用于指定文档目录的路径
    parser.add_argument('--data-dir', type=str, default='./data', help='Path to the data directory.')

    # 解析命令行参数（原有注释保留）
    # 读取用户在终端输入的命令行内容，按上面定义的规则解析为Namespace对象：
    # - 该对象可通过`args.参数名`访问解析后的参数值（如args.data_processing、args.data_dir）
    args = parser.parse_args()

    # 调用main函数：query_mode = 非数据处理模式（即--data-processing为True时，query_mode=False），传入文档目录（原有注释保留）
    # 核心逻辑：
    # 1. query_mode=(not args.data_processing)：
    #    - 若用户传入--data-processing → args.data_processing=True → query_mode=False（数据处理模式）；
    #    - 若用户不传 → args.data_processing=False → query_mode=True（默认的交互式查询模式）；
    # 2. directory_path=args.data_dir：将解析后的文档目录参数传递给main函数（用户传了--data-dir就用指定路径，没传就用默认./data）
    main(query_mode=(not args.data_processing), directory_path=args.data_dir)