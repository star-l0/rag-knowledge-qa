# rag-knowledge-qa

基于 RAG（检索增强生成）的中文文档知识库问答助手。

上传 PDF / TXT / Markdown 文档后，即可针对文档内容提问。答案会**标注引用来源**（可追溯、抑制幻觉），并支持**多轮对话**。

## 技术栈

| 组件 | 选型 |
|---|---|
| 框架 | LangChain |
| 向量库 | Chroma（本地，零配置） |
| Embedding | BAAI/bge-m3（硅基流动 SiliconFlow，免费） |
| LLM | DeepSeek（deepseek-chat） |
| 界面 | Streamlit |

## 快速开始

（待补充）

## 开发进度

- [x] 环境搭建
- [ ] 基础 RAG 问答
- [ ] 引用溯源
- [ ] 多轮对话
- [ ] Agent 扩展
