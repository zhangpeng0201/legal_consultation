# 法询 · 法律法规智能问答

**在线体验**：<https://zhangpeng0201-legal-consultation.ms.show>

用日常语言描述问题，系统从 **309 部现行法律法规、22,260 条法条**中检索依据，并标注法规全称与条号；依据不足以回答时明确拒答。

> 系统约束为仅依据检索到的条文作答；该约束是设计目标，不构成对生成内容绝对正确的保证。

## 项目背景

项目源于实施运维中大量重复咨询与工单。为验证 AI 辅助答疑的可行性，在缺少可用工单问答数据的情况下，以公开法律条文作为替代场景，独立构建 RAG 原型。

个人项目，独立完成开发、评测与部署。

## 功能

- **自然语言问答**：支持口语描述和法条名称、条号查询。
- **多轮追问**：结合会话历史补全省略的问题。
- **带依据回答**：返回结论、法规全称、条号及条文原文。
- **证据不足拒答**：检索结果不能直接支持问题时，不生成结论。
- **流式输出**：通过 SSE 返回会话标识、回答增量与最终结果。
- **Web 界面**：内置单文件前端，无需外链资源。

## 评测结果

### 独立集泛化结果

独立集未参与提示词或检索参数调整。表中口语描述和条号直查统计的是**正确条文进入最终参与生成的 Top-5 的比例（Hit@5）**，不是答案正确率；应拒答统计的是系统正确拒答的比例：

| 评测集 | 口语描述 | 条号直查 | 应拒答 |
|---|---:|---:|---:|
| 独立集 A | 10/12 | 4/4 | 5/6 正确拒答 |
| 独立集 B | 7/8 | 2/2 | 2/4 正确拒答 |
| **合计** | **17/20 = 85%** | **6/6 = 100%** | **7/10 = 70%** |

原始题目、标准答案与逐条输出已放在 `data/eval/`：

- `holdout_a_22.json` / `holdout_a_22_result.json`
- `holdout_b_14.json` / `holdout_b_14_result.json`

独立集 B 的 `b11`、`b12` 被判为可答，但评测集将其标为应拒答；原始输出按实际情况保留，未修改结果。开发集用于迭代定位问题，不代表泛化结果。

### 开发集端到端结果

开发集共 60 条，包括条号直查、口语描述和应拒答各 20 条：

| 指标 | 结果 |
|---|---:|
| 正例可答判定 | 40/40 = 100% |
| 证据命中标注条文 | 40/40 = 100% |
| 答案正文写出标注条号 | 40/40 = 100% |
| 负例正确拒答 | 19–20/20 = 95–100% |
| 整体判定准确率 | 59–60/60 = 98.3–100% |

区间来自同一开发集多次端到端运行中边界负例的判定波动；该表用于展示开发集调试结果，不代表独立数据上的泛化表现。

### 性能

本地 CPU、单轮问答实测：

| 指标 | 结果 |
|---|---:|
| 单轮平均耗时 | 4.6 秒 |
| 单轮耗时中位数 | 4.2 秒 |
| 冷启动首轮 | 约 9 秒 |

## 系统架构

```text
用户提问
   │
   ├─ 条号查询：直接进入精确匹配
   └─ 普通问题：生成「条文用词」与「口语保守」两路改写查询
   │
   ▼
三路召回（每个查询分别执行）
   ├─ 精确匹配：法规名称 + 条号
   ├─ BM25：jieba 分词 + 倒排索引
   └─ 向量检索：bge-small-zh-v1.5
   │
   ▼
二级 RRF 融合
   ├─ 一级：融合每个查询的三路召回排名
   └─ 二级：融合原句与改写查询的结果
   │
   ▼
宽召回 Top-15
   │
   ▼
LLM 证据判定与排序
   ├─ 不可答：返回拒答原因
   └─ 可答：选取前 5 条证据生成回答
   │
   ▼
结论 + 法律依据（法规全称、条号、原文）
   │
   ▼
JSON / SSE 返回
```

### RRF 融合

三路召回的分数量纲不同，系统使用倒数排名融合，只利用排名而非原始分数：

```text
score(条文) = Σ weight / (60 + rank)
```

- 精确匹配权重：3.0
- BM25 权重：1.0
- 向量检索权重：1.0

多查询先在各查询内部完成三路融合，再融合原句与两路改写查询的结果，兼顾原始表达与法条措辞。

### 判定与生成分离

判定阶段输出 `answerable`、`evidence`、`reason`、`order`，只有确认存在直接支撑的条文时才进入生成阶段。该阶段同时完成证据排序，避免仅根据词面相似度选择依据。

## 快速开始

### 1. 安装依赖

Python 3.11：

```bash
python -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. 准备向量模型

将 `BAAI/bge-small-zh-v1.5` 下载到仓库根目录：

```text
bge-small-zh-v1.5/
```

也可从 ModelScope 获取 `AI-ModelScope/bge-small-zh-v1.5`。仓库不包含模型权重。

### 3. 构建索引

```bash
cd src

# BM25 倒排索引：首次检索自动构建，也可手动预热
python -c "from bm25_search import load_or_build; load_or_build()"

# 向量索引：在 BM25 索引之后构建，复用其行号顺序
python -c "from embedding_search import embed_documents, save_embeddings; save_embeddings(embed_documents())"

cd ..
```

索引输出到 `output/`，该目录不纳入版本控制，可按上述命令重新生成。

### 4. 配置环境变量

在仓库根目录复制 `.env.example` 为 `.env`：

```bash
# Windows PowerShell
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

填写自己的 API Key：

```env
DEEPSEEK_API_KEY=your_api_key
DEEPSEEK_URL=https://api.deepseek.com
DEEPSEEK_NAME=deepseek-v4-pro
```

项目通过统一请求参数关闭模型思考模式。也可将 `DEEPSEEK_NAME` 配置为服务商当前提供的其他兼容模型。

### 5. 启动服务

在仓库根目录执行：

```bash
uvicorn service:app --app-dir src --host 127.0.0.1 --port 8000
```

- Web 页面：<http://127.0.0.1:8000/html/index.html>
- 接口文档：<http://127.0.0.1:8000/docs>

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/ask` | 单轮问答，返回结构化结果 |
| POST | `/ask/stream` | 多轮流式问答，SSE 推送 |
| GET | `/html/index.html` | Web 页面 |
| GET | `/docs` | OpenAPI 文档 |

单轮请求示例：

```json
{
  "query": "高空抛物砸伤人谁负责",
  "session_id": null
}
```

流式接口在 `session_id` 为 `null` 时创建新会话，并通过首个事件返回标识。事件类型包括 `session`、`delta`、`done`，使用 `\n\n` 分帧。

## 评测

评测集位于 `data/eval/golden_set.json`，共 60 条，三类各 20 条。

```bash
cd src

# 检索层评测
python eval_run.py

# 端到端评测：判定、证据与回答
python eval_run_e2e.py

# 指定样本或限制数量
python eval_run_e2e.py --limit 10 --ids z01,s11
```

评测结果默认输出到 `output/eval_retrieval_<时间戳>.json` 和 `output/eval_e2e_<时间戳>.json`，包含逐条明细与配置指纹；也可通过 `--out` 指定输出路径。证据比对采用子集判定：证据集合包含标注条文即视为命中。

独立集原始输出来自多查询检索与证据判定链路。仓库中的 `eval_run.py` 是单查询离线评测脚本，两者检索口径不同，不能用它直接复算上表的独立集结果。

## 目录结构

```text
legal_consultation/
├── src/
│   ├── config.py            路径与语料加载
│   ├── acc_index.py         条号解析与精确索引
│   ├── acc_search.py        法规名称与条号精确匹配
│   ├── bm25_search.py       BM25 稀疏检索
│   ├── embedding_search.py  向量语义检索
│   ├── rrf_search.py        单查询与多查询 RRF 融合
│   ├── llm.py               证据判定、排序与回答生成
│   ├── session.py           会话管理与查询改写
│   ├── service.py           FastAPI 服务
│   ├── eval_run.py          检索层评测
│   └── eval_run_e2e.py      端到端评测
├── data/
│   ├── jsonl/law_corpus.jsonl   22,260 条条文语料
│   ├── json/law_name_map.json   法规简称与全称映射
│   └── eval/
│       ├── golden_set.json           60 条开发评测集
│       ├── holdout_a_22.json         独立集 A（22 条）
│       ├── holdout_a_22_result.json  独立集 A 逐条输出
│       ├── holdout_b_14.json         独立集 B（14 条）
│       └── holdout_b_14_result.json  独立集 B 逐条输出
├── html/index.html          单文件 Web 前端
├── output/                  索引与评测产物，不入库
├── requirements.txt
├── .env.example
├── .gitignore
└── .gitattributes
```

## 已知限制

- **评测集覆盖面有限**：现有评测集由 AI 辅助生成，后续需补充真实咨询样例进行交叉验证，提升评测贴近度与结论可信度。
- **语料范围有限**：收录 309 部常用法律，未覆盖地方性法规、司法解释和部门规章。
- **复杂口语召回仍有不足**：独立集口语描述正确条文进入 Top-5 的比例为 85%，带有场景限制的表达可能影响检索。
- **拒答存在误差**：复杂问题可能因条文覆盖不足被误拒，也可能将相关但不足以直接支撑的条文误判为证据。
- **会话不持久化**：历史保存在进程内存中，重启清空，多实例部署需要引入 Redis 等共享存储。
- **串行处理**：判定与生成串行执行，尚未实现缓存或并行优化。
- **需模型服务**：查询改写、证据判定和回答生成依赖外部大模型 API。

## 免责声明

本项目为技术演示，输出内容不构成法律意见。实际法律问题请咨询具备资质的专业人士。
