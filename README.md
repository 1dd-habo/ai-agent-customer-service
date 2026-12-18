# AI Agent Customer Service System · 跨境电商多智能体客服

基于 **FastAPI、LangGraph 和 RAG** 的中文客服后端。系统按意图选择一个业务 Agent，支持普通 JSON 和 SSE 流式响应。售前分支可在商品说明书、规格表和采购政策中检索证据，返回可核对的原文来源。

个人独立开发的求职演示项目。商品、订单场景与认证代号均为虚构数据，不包含企业交付代码或真实客户资料。

[查看工作流](app/graph/workflow.py) · [商品检索工具](app/rag/sales_tool.py) · [实测结果](evaluation/results.json) · [快速运行](#快速运行)

## 四个 Agent 的实际表现

| Agent | 业务处理 | 真实接口截图 |
|---|---|---|
| [售前问答](app/agents/sales.py) | 按需查商品库，核对型号和参数，证据不足时拒答 | [标准版 MOQ 与文档来源](docs/images/sales.png) |
| [询盘报价](app/agents/inquiry.py) | 提取价格、数量、交期、物流方式，列出缺项供人工核价 | [采购 500 件，仍缺三项](docs/images/inquiry.png) |
| [售后工单](app/agents/after_sales.py) | 根据客户描述识别问题类型、风险等级和处理建议 | [订单超时，高风险](docs/images/after_sales.png) |
| [上架合规](app/agents/compliance.py) | 本地规则检查类目、参数、宣传和认证，返回评分、问题和整改建议 | [夸大宣传与认证缺失](docs/images/compliance.png) |

**示例：蓝牙耳机 MOQ 是多少？** 下图来自真实 Swagger 响应。标准版起订量为 100 件，引用可回查到 [采购政策第一节](data/knowledge/x1-policy.txt)。[查看蓝牙版本查询的完整 SSE 事件截图](docs/images/stream.png)，包含检索状态、模型正文增量和最终引用。

![Sales 回答与标注到子块的来源](docs/images/sales.png)

## 系统架构

Python 3.11 + FastAPI / Pydantic 负责 HTTP 接口和参数校验。LangGraph StateGraph 通过规则和条件边完成单轮路由。LangChain 复用 OpenAI 兼容客户端调用 DeepSeek。SSE 仅转发模型实际返回的正文增量。

![FastAPI、LangGraph 和四个业务分支](docs/images/architecture.svg)

- [路由规则](app/graph/router.py)决定每次请求执行哪个节点。相同 `session_id` 不会自动保留对话历史。
- [模型服务](app/llm/service.py)处理超时和输出校验，[事件服务](app/services/chat.py)负责流式状态、结束、异常与断开处理。
- 售后只提供建议，没有连接订单系统。合规评分由演示规则计算，不能替代真实平台审核。

## RAG 检索流程

![商品入库、双路召回、重排、证据检查与引用](docs/images/rag.svg)

1. **入库**：解析 PDF、DOCX 和 TXT，按约 1024 / 256 字符切分父子块。BGE-M3 为子块生成 1024 维稠密向量和原生稀疏表示，连同父块正文和来源写入 Milvus Lite。
2. **检索**：[双路召回](app/rag/retrieval.py)分别使用 COSINE 和 IP，各取 5 条。Milvus 原生 WeightedRanker 等权融合后取 3 条，[BGE-Reranker](app/rag/reranker.py)再按问题与候选正文打分，默认阈值为 0.01。
3. **回答**：回查命中子块并按父块去重，核对型号、版本与字段值。证据充分时由 DeepSeek 在原文支持的候选表述中选择，服务端校验输出、绑定引用。价格和质保未收录，直接返回资料不足。

## 快速运行

安装 Python 3.11 和 uv。在仓库根目录执行以下命令。默认 Mock 模式无需密钥、GPU 或 Docker，可直接体验四个业务分支。

```bash
uv sync --locked
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

打开 [Swagger UI](http://127.0.0.1:8000/docs)，展开 `POST /api/v1/chat`，点击 **Try it out**，从下拉菜单选择示例或输入以下内容，再点击 **Execute**。

```json
{"session_id":"demo","message":"我想采购 500 件商品，请帮我检查询盘信息。"}
```

| 接口 | 用途 |
|---|---|
| `GET /health` | 查看应用存活状态和版本 |
| `POST /api/v1/chat` | 返回 agent、answer、details、sources 和状态 |
| `POST /api/v1/chat/stream` | 同一请求体，按 SSE 接收 status、route、token、done 或 error。Mock 无 token |
| `GET /api/v1/knowledge/preview/{sample}` | 预览内置文档的父子块，例如 `x1-manual.pdf`，不写库 |

<details>
<summary>查看本地 Swagger 接口截图</summary>

![Swagger 接口列表](docs/images/swagger.png)

</details>

<details>
<summary>可选：启用 DeepSeek 和本地商品知识库</summary>

复制 [.env.example](.env.example) 为本地 `.env`，已有配置时直接编辑。设置 `LLM_MODE=real`，填写自己的 `LLM_API_KEY`，确认 `LLM_BASE_URL` 和 `LLM_MODEL`。单独使用 DeepSeek 时保留 `RAG_ENABLED=false`。真实模式可能产生费用，开启 RAG 后会将问题和相关商品上下文发给模型服务。

**完整 RAG** 还需将 `RAG_ENABLED=true`，并准备独立的 NVIDIA CUDA 推理环境和本地 [BGE-M3](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181) 与 [BGE-Reranker-Large](https://huggingface.co/BAAI/bge-reranker-large/tree/55611d7bca2a7133960a6d3b71e083071bbfc312) 权重。主服务的 uv 环境不包含 GPU 工作者。实测工作者为 Python 3.10、PyTorch 2.5.1+cu121、FlagEmbedding 1.3.5、Transformers 4.45.0、sentence-transformers 3.0.1、NumPy 2.2.6、psutil 7.2.2。

在根目录创建 `.env.bge`，将示例路径替换为实际位置。工作进程离线加载权重。

```dotenv
BGE_PYTHON=C:/AI/worker/python.exe
BGE_MODEL_PATH=C:/AI/models/bge-m3
BGE_RERANKER_PATH=C:/AI/models/bge-reranker-large
BGE_RERANKER_TOP_N=3
BGE_RERANKER_THRESHOLD=0.01
```

先停止占用同一个 Lite 数据库的服务。首次使用时导入[自建商品资料](data/knowledge)，已有库可跳过 import。验证后单进程启动。

```bash
uv run --locked python -m scripts.index_products import
uv run --locked python -m scripts.index_products verify
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

分别询问“蓝牙版本是多少？”和“星桥 X1 的质保期限是几年？”，对比有引用的回答和空引用的拒答。PDF 保留页码，TXT 和 DOCX 的页码为 null。

</details>

## 测试与评测

```bash
uv run --locked pytest -q -W error
```

**136 项测试通过**，覆盖路由、接口、流式异常、文档处理、向量存储、证据检查和评测回放。常规测试无需外部模型。真实评测需按上文准备模型与数据库，停止本地服务后运行 `uv run --locked python -m scripts.evaluate_rag`。该命令调用付费接口并更新结果文件。

2026-12-18 使用 **3 份文档、10 个子块、20 个问题**实测。模型为 BGE-M3、BGE-Reranker-Large 和 deepseek-flash。[逐题标注](evaluation/cases.json) · [计分代码](scripts/rag_metrics.py) · [真实回答与排名](evaluation/results.json)

| 指标 | 结果 |
|---|---|
| 15 道可答题的子块 Recall@5 / MRR@5 | 100% / 0.8667 |
| 答案符合参考文本 / 应拒答且正确拒答 | 14/15 · 5/5 |
| 已返回引用有效 / 可答题引用完整 | 15/15 · 14/15 |
| 正文、行为和来源均符合预期 | **19/20** |
| 平均检索工具耗时 / 完整 ASGI 响应耗时 | 19.76 秒 / 20.37 秒 |

**为什么检索命中仍然漏答？** 单只耳机重量在规格表中为约 4.2 克，正确子块在融合和精排中都排第一。字段规则未覆盖重量，最终误拒答。系统目前仅覆盖 X1 的部分字段，未知型号测试只验证拒答。两款 GPU 模型串行加载以控制显存，冷启动开销较高。

这是小样本回归评测，部分问法与开发用例重合。检索按独立 Top‑5 诊断计分，业务链沿用融合 Top‑3。答案去除可选开头后严格匹配参考文本，结果不代表生产准确率。
