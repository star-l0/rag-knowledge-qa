# rag-knowledge-qa

基于 RAG（检索增强生成）的中文文档知识库问答助手。

上传 PDF / TXT / Markdown 文档后，即可针对文档内容提问。答案会**标注引用来源**（可追溯、抑制幻觉），支持**多轮对话**，并配有**聊天式界面**。

## 功能特点

- 完整 RAG 流水线：加载 → 切块 → 向量化 → 检索 → 生成
- 答案标注引用来源（抑制幻觉、可追溯）
- 多轮对话记忆
- 中文文档友好（BGE-M3 向量化）
- 聊天式网页界面

## 技术栈

| 组件 | 选型 |
|---|---|
| 框架 | LangChain |
| 向量库 | Chroma（本地，零配置） |
| Embedding | BAAI/bge-m3（硅基流动 SiliconFlow，免费） |
| LLM | DeepSeek（deepseek-chat） |
| 界面 | Streamlit |

## 快速开始

1. 克隆仓库：`git clone https://github.com/star-l0/rag-knowledge-qa.git`
2. 安装依赖：`pip install -r requirements.txt`
3. 配置密钥：复制 `.env.example` 为 `.env`，填入 DeepSeek 和硅基流动的 API Key
4. 启动：`streamlit run app.py`

> 建议使用 Python 3.12（3.14 太新，部分依赖可能不兼容）。
> 项目自带测试文档 `sample_data/handbook.txt`，可直接上传体验。

## 开发进度

- [x] 基础 RAG 问答
- [x] 引用溯源（答案标注来源）
- [x] 聊天式网页界面
- [x] 多轮对话
- [ ] Agent 扩展
