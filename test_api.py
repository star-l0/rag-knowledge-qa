# -*- coding: utf-8 -*-
"""验证两个 API 能否正常调用：DeepSeek(大模型) 和 硅基流动(向量化)"""
import os
from dotenv import load_dotenv

# 1. 读取 .env 文件里的密钥
#    为什么这么做？因为 key 绝对不能写死在代码里（代码会上传 GitHub，key 会泄露）
#    load_dotenv() 会把 .env 里的内容读成"环境变量"，之后用 os.getenv() 取出来
load_dotenv()

print("=" * 40)
print("测试 1：DeepSeek 大模型")
print("=" * 40)
from langchain_openai import ChatOpenAI

# ChatOpenAI 是"调用大模型的客户端"。DeepSeek 的接口是 OpenAI 兼容的，
# 所以只要把 base_url 指到 DeepSeek，就能用这套标准客户端调用它
llm = ChatOpenAI(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)
reply = llm.invoke("请用一句话介绍你自己")
print("DeepSeek 回复：", reply.content)
print("✅ 测试 1 通过\n")

print("=" * 40)
print("测试 2：硅基流动 Embedding（向量化）")
print("=" * 40)
from langchain_openai import OpenAIEmbeddings

# OpenAIEmbeddings 是"把文字变成向量"的客户端。向量 = 一串数字，
# 它是 RAG 的核心，后面写代码时会详细讲，这里先确认能用
embeddings = OpenAIEmbeddings(
    model=os.getenv("SILICONFLOW_EMBEDDING_MODEL", "BAAI/bge-m3"),
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url=os.getenv("SILICONFLOW_BASE_URL"),
)
vec = embeddings.embed_query("你好，世界")
print("向量维度：", len(vec), "（BGE-M3 应该是 1024）")
print("✅ 测试 2 通过")
