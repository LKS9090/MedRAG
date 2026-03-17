# -*- coding: utf-8 -*-  # 编码声明：指定文件编码为UTF-8，确保中文正常处理
# ======================== 板块1：导入核心依赖库 ========================
# 导入 FastAPI 核心类：用于创建 API 应用、处理请求、返回错误（原有注释保留）
# FastAPI：轻量级高性能的Python Web框架，专为API开发设计；
# HTTPException：FastAPI内置的异常类，用于返回标准HTTP错误（如400/500）；
# Request：封装HTTP请求的对象，用于获取请求体、请求头等信息
from fastapi import FastAPI, HTTPException, Request
# 导入 StreamingResponse，用于支持流式响应（逐字返回答案）（原有注释保留）
# StreamingResponse：FastAPI的响应类，支持"流式输出"（不是一次性返回所有数据，而是逐块返回），适配SSE场景
from fastapi.responses import StreamingResponse
# 导入 json 模块，用于将字典转换为 JSON 字符串（如返回给前端的数据）（原有注释保留）
# json：Python内置模块，处理JSON格式的序列化/反序列化，确保返回给前端的数据是标准JSON
import json
# 导入 uuid 模块，用于生成唯一的会话 ID（session_id）（原有注释保留）
# uuid：生成全局唯一标识符（UUID），用于区分不同用户/会话的对话历史
import uuid
# 导入自定义的集成问答系统核心类（之前实现的MySQL+RAG问答系统）
from new_main import IntegratedQASystem

# ======================== 板块2：初始化FastAPI应用与问答系统 ========================
# 创建一个 FastAPI 应用实例（原有注释保留）
# title/description：API文档的标题和描述（FastAPI自动生成Swagger文档，访问http://localhost:8000/docs可查看）
app = FastAPI(title="集成问答系统 API", description="基于 RAG + MySQL + Redis 的问答系统 FastAPI 接口")

# 全局初始化一个问答系统实例（原有注释保留）
# 只初始化一次，避免每次请求都创建实例（节省资源，复用数据库连接/模型）
qa_system = IntegratedQASystem()


"""
这段代码是基于 FastAPI 框架搭建的集成问答系统 HTTP 接口服务（你是 FastAPI 新手，我会把核心概念讲透），核心作用是将之前实现的IntegratedQASystem（MySQL+RAG + 对话历史的问答系统）封装成可通过网络调用的 API 接口，关键特性：
1.接口类型：POST 请求接口（路径/query），接收 JSON 格式的查询参数；
2.核心能力：支持流式返回答案（SSE/Server-Sent Events），前端可实时接收每一个 token（逐字 / 逐词显示答案）；
3.参数处理：自动验证请求合法性（JSON 格式、查询非空、学科过滤有效），无会话 ID 时自动生成唯一 ID；
4.异常处理：规范的 HTTP 错误码返回（如 400），捕获内部异常并返回友好提示；
5.部署便捷：直接运行脚本即可启动 Uvicorn 服务器，监听 8000 端口提供 API 服务。
"""
# ======================== 板块3：定义核心API接口（POST /query） ========================
# 使用 @app.post 装饰器，将下面的函数注册为 POST 请求接口，路径为 /query（原有注释保留）
# @app.post("/query")：FastAPI的路由装饰器，指定接口路径和请求方法（POST）；
# 客户端通过 POST http://localhost:8000/query 调用此接口
@app.post("/query")
# async：异步函数（FastAPI基于异步IO，提升并发性能）；
# handle_query：接口处理函数，参数Request是FastAPI封装的请求对象，用于获取请求体
async def handle_query(request: Request):
    """
    接收客户端发送的 JSON 请求，支持流式返回答案。（原有注释保留）
    请求体示例：（原有注释保留）
    {
        "query": "什么是人工智能？",
        "source_filter": "ai",  // 可选，用于学科过滤
        "session_id": "a1b2c3d4-..."   // 可选，用于维护对话历史
    }
    响应为 SSE（Server-Sent Events）流式格式，前端可实时接收每个 token。（原有注释保留）
    """

    # ======================== 子板块3.1：解析并验证请求体 ========================
    # 尝试解析请求体中的 JSON 数据（原有注释保留）
    try:
        # await：异步等待请求体解析完成；request.json()：将HTTP请求体的二进制数据转为Python字典
        body = await request.json()
    # 如果 JSON 格式不合法（如缺少引号、语法错误），抛出 400 错误（原有注释保留）
    except Exception:
        # HTTPException：FastAPI内置异常，返回指定状态码（400=请求错误）和错误信息
        # 前端接收到的响应：状态码400，响应体{"detail":"无效的 JSON 数据"}
        raise HTTPException(status_code=400, detail="无效的 JSON 数据")

    # 从 JSON 中获取用户问题，去除首尾空格，若无则为空字符串（原有注释保留）
    # body.get("query", "")：字典的get方法，取"query"键的值，不存在则返回空字符串；strip()去除首尾空格
    query = body.get("query", "").strip()
    # 获取学科过滤条件（可选），若未提供则为 None（原有注释保留）
    source_filter = body.get("source_filter", None)
    # 获取会话 ID（可选），用于维护多轮对话历史（原有注释保留）
    session_id = body.get("session_id", None)

    # 如果用户没有输入问题，返回 400 错误（原有注释保留）
    if not query:
        raise HTTPException(status_code=400, detail="查询内容不能为空")

    # 如果客户端未提供 session_id，则自动生成一个全局唯一 ID（原有注释保留）
    # uuid.uuid4()：生成随机UUID（如603db0cf-cfa0-4433-9078-f37f3b29fd7c），转为字符串供前端使用
    if not session_id:
        session_id = str(uuid.uuid4())

    # 从配置中获取支持的学科类别列表（如 ['ai', 'java']）（原有注释保留）
    # qa_system.config：集成问答系统的配置对象，VALID_SOURCES是配置的合法学科列表
    valid_sources = qa_system.config.VALID_SOURCES
    # 如果提供了 source_filter 但不在合法范围内，返回 400 错误（原有注释保留）
    if source_filter and source_filter not in valid_sources:
        raise HTTPException(
            status_code=400,
            # 拼接错误信息，告诉前端支持的学科类别
            detail=f"无效的学科类别。支持: {valid_sources}"
        )

    # ======================== 子板块3.2：定义流式响应生成器 ========================
    # 定义一个生成器函数，用于流式返回答案（逐 token 输出）（原有注释保留）
    # 生成器（yield）是实现流式输出的核心：每次yield返回一小块数据，而非一次性返回所有
    def generate_response():
        try:
            # 调用问答系统的核心 query 方法，返回生成器（每次产出一个 token）（原有注释保留）
            # qa_system.query()：之前实现的核心方法，返回生成器，每次yield (token, is_complete)
            for token, is_complete in qa_system.query(
                query=query,
                source_filter=source_filter,
                session_id=session_id
            ):
                # 构造要返回的 JSON 消息，包含当前文本片段和状态（原有注释保留）
                message = {
                    "token": token,           # 当前生成的文本（如一个字/一个词）
                    "is_complete": is_complete,     # 是否是最后一个 token（True=流结束）
                    "session_id": session_id        # 返回会话 ID，便于前端维护
                }
                # 使用 SSE 格式：data: {json}\n\n（原有注释保留）
                # SSE（Server-Sent Events）是前端接收流式数据的标准格式，必须以"data: "开头，"\n\n"结尾
                # json.dumps()：将Python字典转为JSON字符串；ensure_ascii=False：确保中文不被转义（如"人工智能"不变成"\u4eba\u5de5\u667a\u80fd"）
                yield f"data: {json.dumps(message, ensure_ascii=False)}\n\n"

        # 捕获问答系统内部任何异常（如数据库错误、LLM 调用失败）（原有注释保留）
        except Exception as e:
            # 记录错误日志（原有注释保留）
            error_msg = f"处理查询时发生错误: {str(e)}"
            qa_system.logger.error(error_msg)
            # 构造错误消息，标记流结束（原有注释保留）
            message = {
                "error": error_msg,          # 错误信息
                "is_complete": True          # 表示流已结束
            }
            # 同样以 SSE 格式返回错误（原有注释保留）
            yield f"data: {json.dumps(message, ensure_ascii=False)}\n\n"

    # ======================== 子板块3.3：返回流式响应 ========================
    # 返回流式响应，媒体类型为 text/event-stream（SSE 标准）（原有注释保留）
    # StreamingResponse：FastAPI的流式响应类，接收生成器函数和媒体类型；
    # media_type="text/event-stream"：告诉前端这是SSE流式数据，前端可通过EventSource接收
    return StreamingResponse(
        generate_response(),           # 传入生成器函数（核心：逐次yield数据）
        media_type="text/event-stream" # SSE的标准媒体类型，前端能识别并实时接收
    )

# ======================== 板块4：启动FastAPI服务器 ========================
# 当直接运行此脚本时（python main.py），启动 Uvicorn 服务器（原有注释保留）
# __name__ == '__main__'：Python脚本入口，只有直接运行此文件时才执行下面的代码
if __name__ == '__main__':
    # 导入 Uvicorn（用于运行 FastAPI）（原有注释保留）
    # Uvicorn是FastAPI的官方ASGI服务器（处理异步请求），必须安装（pip install uvicorn）
    import uvicorn
    # 启动服务器，监听所有 IP 地址的 8000端口（原有注释保留）
    # host="0.0.0.0"：监听本机所有网络接口（局域网/外网都能访问）；port=8000：监听8000端口；
    # 可通过 http://localhost:8000 访问 API（原有注释保留）
    # 访问 http://localhost:8000/docs 可打开自动生成的API调试文档
    uvicorn.run(app, host="0.0.0.0", port=8000)