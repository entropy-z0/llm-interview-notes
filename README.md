# LLM 应用面试速查｜碰到什么问题，用什么

第一次练习，从 Zoomcamp 的 `01-agentic-rag` 跑通一个小型 FAQ 问答。做面试模拟时，用 Studio65 的日程题练「自然语言 → 业务操作」，用 RunLLM 练「接手已有代码」。写代码卡在模型输出或工具调用时，直接查 OpenAI 官方示例。

## 按问题找知识点

| 碰到的问题 | 先用什么 |
| --- | --- |
| 要让模型根据一批文档回答问题 | [01. 搭最小 RAG](#01-搭最小-rag) |
| 同义词和改写一多，关键词就搜不到 | [02. 比较关键词和向量检索](#02-比较关键词和向量检索) |
| 要把一句话转成 Python 能读的字段 | [03. 用 Structured Outputs 提取字段](#03-用-structured-outputs-提取字段) |
| 要让模型决定何时查资料或调函数 | [04. 用 Function Calling 执行工具](#04-用-function-calling-执行工具) |
| 模型反复调工具，程序迟迟不结束 | [05. 给工具循环设退出条件](#05-给工具循环设退出条件) |
| 用户说「明天下午」，或者预约时间冲突 | [06. 用 Python 校验日历规则](#06-用-python-校验日历规则) |
| 要写日程、总结今天，或给别人推荐空档 | [07. 练习读写日历](#07-练习读写日历) |
| 拿到已有仓库，不知道从哪个文件看起 | [08. 从入口和测试读代码](#08-从入口和测试读代码) |
| 本地服务起不来，手头也没有专用 API key | [09. 拆开检查依赖](#09-拆开检查依赖) |
| RAG 答错了，不知道是检索还是生成出了问题 | [10. 分别评估检索和回答](#10-分别评估检索和回答) |
| 要在两小时里交付一个可演示的版本 | [两小时模拟题](#两小时模拟题) |

### 01. 搭最小 RAG

- **用什么**　关键词检索、Top-k 和带上下文的提示词。先把流程拆成 `search(query)`、`build_prompt(question, docs)` 和模型调用。[Zoomcamp 01 Agentic RAG](https://github.com/DataTalksClub/llm-zoomcamp/tree/main/01-agentic-rag)
- **怎么练**　用课程 FAQ 或 5–10 条自建 FAQ 给每条资料分配 ID。用 Python 找出相关资料，把问题和命中的内容一起交给模型，要求回答附上资料 ID。再问一个资料里没有的问题，确认程序能明确说明证据不足。跑通后换成长文档，按作业练习切分文本，比较命中内容和输入 token 数。[2026 年第一课作业](https://github.com/DataTalksClub/llm-zoomcamp/blob/main/cohorts/2026/homework/01-agentic-rag/homework.md)

### 02. 比较关键词和向量检索

- **用什么**　课程里的 `minsearch` 关键词示例和向量示例。课程编号、报错码等精确词先试关键词，意思相同但措辞变化大的查询试 embedding 向量检索。[Zoomcamp 02 Vector Search](https://github.com/DataTalksClub/llm-zoomcamp/tree/main/02-vector-search)
- **怎么练**　给同一条 FAQ 写一个含原词的问题和一个同义改写，分别记录两种方法的前三条结果。看正确文档在哪一名，再决定是否需要更换检索方法。

### 03. 用 Structured Outputs 提取字段

- **用什么**　Pydantic `BaseModel` 和 `client.responses.parse(..., text_format=...)`。用 `intent`、`title`、`date_text`、`duration_minutes` 等字段表示日程请求。用枚举约束意图，用允许 `None` 的字段表示用户没提供的信息。[OpenAI Python SDK 示例](https://github.com/openai/openai-python/blob/main/examples/responses/structured_outputs.py)
- **怎么练**　输入「明天跟小林做代码评审」，确认程序能保留标题和日期线索，并对缺失的具体时间发起追问。再覆盖模型拒绝、响应未完成和 API 报错，只有得到有效字段才进入业务校验。[OpenAI Structured Outputs 指南](https://developers.openai.com/api/docs/guides/structured-outputs)

### 04. 用 Function Calling 执行工具

- **用什么**　在模型请求中注册 `search_faq(query)` 等工具，给出清晰的参数类型和描述。用 Responses API 读出 `function_call`，由 Python 校验参数、执行函数，再把 `function_call_output` 和对应的 `call_id` 发回模型。[OpenAI Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)
- **怎么练**　跑通「用户提问 → 模型请求检索 → Python 执行检索 → 模型根据结果作答」。先只接一个 FAQ 工具，打印工具名、查询词、命中文档 ID，确认最终回答确实来自这次检索。[Zoomcamp Function Calling 课节](https://github.com/DataTalksClub/llm-zoomcamp/blob/main/01-agentic-rag/13-function-calling.md)

### 05. 给工具循环设退出条件

- **用什么**　循环处理响应里的工具调用。收到最终回答时结束，触及轮数上限或服务超时时返回明确状态。工具无结果时返回空结果，方便模型说明缺少依据。[Zoomcamp Agentic Loop 课节](https://github.com/DataTalksClub/llm-zoomcamp/blob/main/01-agentic-rag/14-agentic-loop.md)
- **怎么练**　用固定响应模拟三条路径。一次查询成功、无结果后换关键词、工具持续失败。给练习设置 3 轮上限，确认每条路径都能结束。

### 06. 用 Python 校验日历规则

- **用什么**　带时区的 `datetime` 和纯 Python 校验函数。用固定的当前时间与用户时区解析「明天」，缺少具体时刻时追问，再检查时长、时间是否已过去、是否重叠。[Studio65 日程助手题面](https://github.com/Studio65-AI/interview-assignment#1-the-challenge-build-an-ai-scheduling-assistant)
- **怎么练**　把日历区间当成 `[start, end)`，用 `new_start < old_end and old_start < new_end` 判断冲突。已有 10:00–10:30 的会议时，验证 10:15 开始会冲突，10:30 开始可以排入。若练原题的外部预约模块，先按题意对已有会议前后各加 15 分钟缓冲，再判断重叠。[Studio65 外部预约模块](https://github.com/Studio65-AI/interview-assignment#part-2-the-public-meeting-booker-telegram-bot)

### 07. 练习读写日历

- **用什么**　本地 `calendar.json`、命令行和两个 Python 函数 `list_events(day)`、`create_event(event)`。查询时先在代码里筛出当天事件，再交给模型概括。创建时先校验，写入成功后再回复用户。[Studio65 日程助手题面](https://github.com/Studio65-AI/interview-assignment)
- **怎么练**　演示今日总结、成功预约、时间冲突三条流程。加练对外预约时，从工作时间里扣掉已占用和缓冲时段，回复可预约时段即可。原题还包含 Google Calendar、网页和 Telegram 接入，题面预计 3–5 小时完成。[Studio65 原题要求](https://github.com/Studio65-AI/interview-assignment)

### 08. 从入口和测试读代码

- **用什么**　RunLLM 提供的起始代码。按 `README.md` → `Makefile` → `server/` 中的 `/api/chat` → `tests/` → `examples/` 和 `data/` 的顺序看，边读边标出数据在哪里被找到、传给模型、写入响应。[RunLLM Take-Home](https://github.com/RunLLM/runllm-take-home)
- **怎么练**　沿着一次请求记录入参 `message` 和返回的 `message`、`data_source_ids`。找出一个测试断言，说明它约束了哪段行为，再定位相应实现。[RunLLM 测试目录](https://github.com/RunLLM/runllm-take-home/tree/main/tests)

### 09. 拆开检查依赖

- **用什么**　看 RunLLM 的启动说明和 `setup/`。原题要求 RunLLM 提供 API key，启动脚本会拉起 Elasticsearch 和 Ollama，README 给出了 `make server` 和测试 `/api/chat` 的例子。[RunLLM 启动说明](https://github.com/RunLLM/runllm-take-home#development)
- **怎么练**　有依赖时，先看服务日志、再按 README 验证 `/api/chat` 和模型客户端。没有专用 key 时，先读示例和测试，再用固定的检索结果和模拟模型响应练本地数据流。

### 10. 分别评估检索和回答

- **用什么**　一小组典型问题、期望命中的文档 ID，以及答案应包含的事实。用 Hit Rate@k 看前 k 条有没有命中，用 MRR 看第一个相关结果排得多靠前，再独立核对答案和引用。[Zoomcamp 04 Evaluation](https://github.com/DataTalksClub/llm-zoomcamp/tree/main/04-evaluation)
- **怎么练**　给 FAQ 写 5 个问题和预期文档 ID，另加 1 个无答案问题检验兜底。正确资料没进 Top-k 时先看查询、数据和排序。正确资料已经传给模型却仍答错时，检查提示词和上下文拼接。

## 两小时模拟题

用 Studio65 题面做一个 Python 命令行日程助手，固定时区和一份本地 JSON 日历。[Studio65 原题](https://github.com/Studio65-AI/interview-assignment)

| 时间 | 实现内容 | 验收 |
| --- | --- | --- |
| 0–20 分钟 | 准备 JSON、事件字段、命令行入口 | 能读出当天事件 |
| 20–50 分钟 | 用 Structured Outputs 解析意图和字段 | 能区分「总结今天」和「明天约 30 分钟」，缺具体时间会追问 |
| 50–90 分钟 | 实现时间校验、冲突检测和写入 | 合法事件写入后可查到，冲突时文件内容不变 |
| 90–120 分钟 | 补总结、测试和演示说明 | 能演示正常写入、冲突、缺字段和空日程 |

## 原始资料入口

- 系统练习 RAG 和工具调用。[DataTalksClub / LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp) · [课程资源](https://datatalksclub.github.io/docs/courses/llm-zoomcamp/resources/) · [2026 年作业](https://github.com/DataTalksClub/llm-zoomcamp/tree/main/cohorts/2026)
- 做两小时日程助手模拟。[Studio65-AI / interview-assignment](https://github.com/Studio65-AI/interview-assignment)
- 练习接手 RAG 仓库。[RunLLM / runllm-take-home](https://github.com/RunLLM/runllm-take-home)
- 写代码时查输出格式和工具交互。[OpenAI Python SDK / Structured Outputs 示例](https://github.com/openai/openai-python/blob/main/examples/responses/structured_outputs.py) · [OpenAI Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)
