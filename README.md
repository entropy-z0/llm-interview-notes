# Python 大模型应用笔试代码速查

按题目里的关键词找对应实现。每节给出思路、要写的 Python 函数和可运行示例。示例来自公开资料，使用虚构的 FAQ 和日历数据。

| 看到什么题 | 用什么知识点 | 先打开哪段代码 |
| --- | --- | --- |
| 给一批资料，返回最相关的几条 | 关键词索引、Top-k、稳定排序 | [A 固定 RAG 与接手已有代码](#a-固定-rag-与接手已有代码) · [search](examples/starter_rag.py#L40) |
| 第二题要把检索接到现有 `/api/chat`，还要返回来源 ID | 复用第一题函数、依赖注入、兼容响应结构 | [chat](examples/starter_rag.py#L54) · [make_openai_generator](examples/starter_rag.py#L74) |
| 要让 GPT 决定何时搜、搜什么 | Function Calling、schema、工具分发 | [B 工具调用与 Agentic RAG](#b-工具调用与-agentic-rag) · [工具 schema](examples/rag_tools.py#L12) · [dispatch](examples/rag_tools.py#L33) |
| API 返回 `function_call`，怎么把结果交回去 | `call_id`、`function_call_output`、保留历史、循环上限 | [ask_with_tools](examples/rag_tools.py#L49) |
| 自然语言要变成意图、名称、日期和时长 | Structured Outputs、Pydantic、缺失字段追问 | [C 日程助手与业务校验](#c-日程助手与业务校验) · [parse_request](examples/calendar_cli.py#L35) |
| 时间过去了、约重了、恰好接上一场会议 | 时区、UTC、半开区间、先校验再写 | [resolve_local](examples/calendar_cli.py#L73) · [build_event](examples/calendar_cli.py#L97) · [apply_draft](examples/calendar_cli.py#L181) |
| 只显示空闲时间，或总结今天的会议 | 工作时间差集、15 分钟缓冲、按本地日期读日历 | [available_slots](examples/calendar_cli.py#L127) · [describe_events](examples/calendar_cli.py#L194) |
| 把客服请求分类，再查订单、算价格或追问 | 结构化抽取、意图路由、SQL 参数绑定、`Decimal` | [D 客服分类查单与报价](#d-客服分类查单与报价) · [route_request](examples/service_workflow.py#L92) |
| 第二轮只回复「3 个」，怎么保留之前的服务类型 | 多轮状态、同意图下合并缺失字段 | [merge_turn](examples/service_workflow.py#L65) |
| 读取 Markdown 或文本做检索，比较不同切块规则 | 滑窗切块、来源去重、Hit Rate、Recall、MRR | [E 文档切块与检索评估](#e-文档切块与检索评估) · [chunk_text](examples/document_search.py#L31) · [measure](examples/document_search.py#L77) |
| 批量调用模型，一个请求失败也要保留其他结果 | 并发、按原顺序组装、逐条错误、有限重试 | [F 批量调用与故障处理](#f-批量调用与故障处理) · [process_batch](examples/batch_records.py#L57) · [call_with_retry](examples/batch_records.py#L25) |
| 用户确认后才能写入，重复提交只能记一笔 | 状态机、幂等键、唯一约束、事务 | [G 确认后写入与幂等](#g-确认后写入与幂等) · [prepare_action](examples/action_queue.py#L47) · [transition_action](examples/action_queue.py#L67) |
| 没有 API key，或只想先验证业务逻辑 | 假模型、临时 JSON、断言接口和结果 | [运行和自测](#运行和自测) · [测试入口](tests/test_examples.py#L17) |

## A 固定 RAG 与接手已有代码

**题目**　已有一批服务 FAQ。第一步返回匹配的文档，第二步让模型用这些文档回答，并保留原接口里的 `message` 和 `data_source_ids`。

**怎么想**　先确定样例输入、返回类型和资料 ID。最快的落点是让第一题产出可独立测的 `list[Passage]`。第二题只接上生成和响应组装，仍使用同一个检索函数。这个模式也适用于第一题解析订单、第二题在解析结果上执行业务操作。

**怎么写**

1. 找入口。若题目提供 starter repo，先读 `README.md`、`Makefile` 和现有测试，再定位路由及调用链。RunLLM 原题的示例是 `POST /api/chat`，入参含 `message`，响应含 `message`、`data_source_ids`。在实际代码里可先搜路由或返回字段。
2. 实现检索。[search](examples/starter_rag.py#L40) 把文本转成词或字符片段，按重叠数量打分，用文档 ID 给同分结果固定顺序，只返回正分的前 k 条。
3. 保住契约。[chat](examples/starter_rag.py#L54) 把查询、检索、生成接起来。没有候选时走固定兜底，省掉模型调用。生成后只接受本轮候选中的来源 ID。ID 校验能排除编造的 ID，答案事实仍要对照原文。
4. 接模型。[make_openai_generator](examples/starter_rag.py#L74) 用 `responses.parse()` 解析 `message` 和 `data_source_ids`。本地默认使用确定性的 `extractive_demo`，所以可以先验证检索、返回字段和兜底。

```powershell
rg -n '/api/chat|data_source_ids|def chat' README.md Makefile server tests
python -B -m examples.starter_rag 'How do I cancel a booking?'
python -B -m examples.starter_rag 'volcano'
```

第一条应返回来源 `["cancel"]`。第二条没有候选，来源应是 `[]`。第一行定位命令用于 RunLLM 原仓库，后两行用于本仓库。RunLLM 原版启动说明还涉及专用 API key、Elasticsearch 和 Ollama；本例用自带的三条 FAQ 来展示同一种接口改法。[RunLLM 原题和启动说明](https://github.com/RunLLM/runllm-take-home)

## B 工具调用与 Agentic RAG

**题目**　用户问服务条款，GPT 可以自行决定调用 FAQ 搜索工具，应用要读取参数、执行真实检索，并用结果继续生成。

**怎么想**　把搜索写成普通 Python 函数，再给模型一份工具说明。模型输出的参数交给 Python 校验。搜索返回空列表时，模型可以换较短的关键词。程序控制最大工具轮数，完全没有证据时返回固定兜底。

**怎么写**

1. 声明 [工具 schema](examples/rag_tools.py#L12)。例子用一个只读工具 `search_faq(query)`，把 `query` 标记成必填字符串。真实题里工具名、参数和现有函数对齐。
2. 实现 [dispatch](examples/rag_tools.py#L33)。检查工具名、`json.loads(call.arguments)` 的类型、字段和长度，再调用 A 节的 [search](examples/starter_rag.py#L40)。对于非法参数返回结构化错误。
3. 串起 [ask_with_tools](examples/rag_tools.py#L49)。把本轮 `response.output` 追加到历史。对每项 `function_call`，执行 Python 并写入一条结果。同一轮有多个调用时逐个配对。最后允许模型总结，工具轮数由代码限制。
4. 调试时分别看「模型有没有请求工具」「工具拿到什么」「结果有没有用同一个 `call_id` 回传」。检索为空时直接用相同查询测试 Python 函数，优先确认数据、分词和排序。

```python
history.extend(response.output)
for call in calls:
    history.append({
        "type": "function_call_output",
        "call_id": call.call_id,
        "output": json.dumps(dispatch(call), ensure_ascii=False),
    })
```

```powershell
python -B -m examples.rag_tools 'How do I cancel a booking?'
```

离线命令会模拟模型发起一次工具调用，真实执行 Python 检索，再显示命中的 FAQ 和 `[cancel]`。用 `--model` 可以接入真实 Responses API。若 starter code 用 Chat Completions，沿用该接口的消息格式，按 `tool_call_id` 回传。[Zoomcamp Agentic RAG](https://github.com/DataTalksClub/llm-zoomcamp/tree/main/01-agentic-rag) · [2026 第一课作业](https://github.com/DataTalksClub/llm-zoomcamp/blob/main/cohorts/2026/homework/01-agentic-rag/homework.md) · [OpenAI Function Calling](https://developers.openai.com/api/docs/guides/function-calling)

## C 日程助手与业务校验

**题目**　处理「明天上午 10 点安排 30 分钟代码评审」「总结今天」「明天下午安排评审」，以及外部预约时只显示可用时间。这个示例实现创建、今日总结和空档计算。遇到含糊时间，先追问再写入。

**怎么想**　拆成两条路径。创建先抽取 `Draft`，再计算与校验，最后写 JSON。总结先查到当天事件，再让模型概括。例子里创建路径只让模型产出字段，真正发生了哪些操作从文件写入结果确认。

**怎么写**

1. 字段抽取。[parse_request](examples/calendar_cli.py#L35) 定义 `intent / title / day / clock / minutes`，用 `None` 表示缺失。比如「明天下午」没有确切时刻，`clock` 应为 `null`，创建函数会追问。
2. 确定时间。[resolve_local](examples/calendar_cli.py#L73) 用 IANA 时区解析本地钟点，再转成 UTC。相对日期由 Python 按当前时区算。双重时间或不存在的夏令时钟点会要求换一个明确时间。
3. 程序校验。[build_event](examples/calendar_cli.py#L97) 检查时长、过去时间和冲突。用半开区间 `[start, end)`，因此 `10:00–10:30` 和 `10:30–11:00` 可以相邻。
4. 读写与空档。[apply_draft](examples/calendar_cli.py#L181) 路由到总结或创建，验证成功才调用 [save_events](examples/calendar_cli.py#L165)。[describe_events](examples/calendar_cli.py#L194) 用真实事件生成摘要。[available_slots](examples/calendar_cli.py#L127) 从工作日 `09:00–17:00` 扣掉带 15 分钟缓冲的忙碌区间，只返回时间段。
5. 看失败路径。用同一个文件再提交相同请求会遇到冲突，日程文件保持原样。JSON 写入用临时文件替换，面向单进程演示。多人并发预约需要后端事务、资源锁或排他约束。

```python
if new_start < old_end and old_start < new_end:
    raise ValueError("That time overlaps an existing event.")
```

PowerShell 7 或 Bash 中可以把抽取结果直接交给 Python，验证预约规则。

```powershell
python -B -m examples.calendar_cli --file calendar-demo.json --draft-json '{"intent":"create","title":"代码评审","day":"tomorrow","clock":"10:00","minutes":30}'
```

公开原题还包含 Google Calendar、网页和 Telegram 接入。替换存储时，复用本例里的字段抽取、时间换算和规则校验。[Studio65 原题](https://github.com/Studio65-AI/interview-assignment) · [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)

## D 客服分类查单与报价

**题目**　用户会问「帮我查 ORD-001」或「翻译服务多少钱」。第一题抽取 `intent / order_id / service / units`。第二题按类型查单、算价，缺信息时追问。

**怎么想**　把模型输出变成一个 `Request` 对象。讲清楚哪些值来自用户，哪些值来自应用。账户身份由程序提供，单价来自规则表，算价用 `Decimal`。同一意图追问时保留已填字段，用户切换任务时重新开始。

**怎么写**

1. 用 [parse_turn](examples/service_workflow.py#L36) 输出固定字段，缺失值用 `None`。第二轮传入当前 pending 对象和新用户消息。
2. [merge_turn](examples/service_workflow.py#L65) 只在相同意图下合并，例如第一轮已确定 `service="translation"`，第二轮只填 `units=3`。显式修改的值优先。
3. 用 [route_request](examples/service_workflow.py#L92) 把订单、报价、需澄清分开。[find_order](examples/service_workflow.py#L77) 用 `WHERE id = ? AND customer_id = ?` 匹配当前账户。[quote_amount](examples/service_workflow.py#L86) 验证数量后用固定单价计算。
4. 测试时固定单价、数据库和当前账户，覆盖缺数量、他人订单、重复补字段、切换意图。

```powershell
python -B -m examples.service_workflow
python -B -m examples.service_workflow '我想了解翻译服务报价' --follow-up '3 个' --model MODEL_ID
```

离线例子先追问数量，补上 `3` 后返回 `USD 120.00`，再展示一条属于当前账户的订单状态。[Python sqlite3](https://docs.python.org/3/library/sqlite3.html#how-to-use-placeholders-to-bind-values-in-sql-queries) · [Python decimal](https://docs.python.org/3/library/decimal.html)

## E 文档切块与检索评估

**题目**　第一题把多个 `.md` 或 `.txt` 文件切成带出处的片段。第二题做 Top-k 查询，并评估哪个切块或检索配置更好。

**怎么想**　先约定 `Chunk(source, offset, text)`。`source` 是相对路径，`offset` 是解码后原文的字符位置。保留源文档 ID，就能在第二题做引用和按来源统计命中。多个片段来自同一文件时，先去重再取 k 个来源。

**怎么写**

1. 用 [read_documents](examples/document_search.py#L46) 导入本地文件，[chunk_text](examples/document_search.py#L31) 用固定长窗口和重叠切分。步长是 `size - overlap`。写入搜索索引时保留每块 ID 和来源。
2. 用 [rank_sources](examples/document_search.py#L57) 复用 A 节关键词搜索。相同源文件只保留排名最前的片段。
3. [read_eval_cases](examples/document_search.py#L116) 读取题目和标注来源，[measure](examples/document_search.py#L77) 对齐搜索返回值。Hit Rate 看前 k 个有没有至少一个命中。Recall 看命中的标注来源比例。MRR 看第一个相关来源的名次倒数。
4. 给无答案题用空数组标注。无答案单独看返回空结果的比例。比较不同切块配置时固定题目、标签和 k 值。

```powershell
python -B -m examples.document_search
python -B -m examples.document_search --docs ./knowledge --query '如何取消预约' --eval-file ./labels.json --top-k 3
```

自定义标注样例。文件路径相对于 `--docs`。

```json
[
  {"question": "如何取消预约", "relevant_sources": ["policies/booking.md"]},
  {"question": "有无人机租赁吗", "relevant_sources": []}
]
```

本例用字符切块和内存关键词搜索。题目若提供 embedding 或已有索引，保留 `Chunk` 和评估接口，替换检索实现。[Zoomcamp 第一课切块作业](https://github.com/DataTalksClub/llm-zoomcamp/blob/main/cohorts/2026/homework/01-agentic-rag/homework.md) · [Zoomcamp 检索评估](https://github.com/DataTalksClub/llm-zoomcamp/tree/main/04-evaluation)

## F 批量调用与故障处理

**题目**　第一题对一条文本输出分类与摘要。第二题处理一批文本，保留输入顺序，单条超时或格式错误时仍返回其他结果。

**怎么想**　先写 `summarize(text)`，再写批量驱动。驱动持有输入下标、并发数和错误格式。暂时性错误才重试，语义不合格、模型没有结构化结果、认证失败或额度用尽都应在当前记录上结束。

**怎么写**

1. [make_summarizer](examples/batch_records.py#L81) 用 Pydantic 定义 `category / summary`，SDK 返回对象后做完成状态检查。
2. [process_batch](examples/batch_records.py#L57) 用 `ThreadPoolExecutor(max_workers=...)` 做有限并发，`executor.map` 按输入顺序产出结果。每条包成 `index / value / error`。
3. [is_retryable_openai](examples/batch_records.py#L45) 区分连接失败、暂时限流和配额用尽。[call_with_retry](examples/batch_records.py#L25) 使用有限次数的指数退避和随机抖动。示例由应用管理重试，所以客户端配置 `max_retries=0`。
4. 并发数控制同时执行的请求。若题目给每分钟请求或 token 额度，另加限流。当前工作是读取和摘要，涉及外部写入时用 G 节做幂等。

```powershell
python -B -m examples.batch_records
python -B -m examples.batch_records --file ./records.json --workers 3 --model MODEL_ID
```

`records.json` 是字符串数组，例如 `["Where is my receipt?","", "Booking confirmed."]`。离线演示中空记录报错，其他记录照常返回。[OpenAI Rate Limits](https://developers.openai.com/api/docs/guides/rate-limits)

## G 确认后写入与幂等

**题目**　第一题读用户需求并生成操作预览。第二题收到明确确认后更新记录。用户双击确认，或者超时后用同一个请求 ID 再试，也只处理一次。

**怎么想**　用 `(customer_id, request_id)` 标识一次操作。发出预览时固定参数。确认或取消只允许从 `pending` 迁移。同一个请求 ID 重试时，返回已知结果。参数改了就用新的请求 ID 重新预览。

**怎么写**

1. [initialize](examples/action_queue.py#L22) 用复合主键约束同一账户下的请求 ID 唯一。[prepare_action](examples/action_queue.py#L47) 在事务内创建预览，或者读回已存在的记录，再核对参数是否相同。
2. [transition_action](examples/action_queue.py#L67) 用 `UPDATE ... WHERE state = 'pending'` 原子地更新。重复确认读回同一条 `confirmed` 记录。另一账户找不到这笔请求，已取消的请求不进入已确认状态。
3. 模型可以提供操作草稿，确认由应用接收实际的用户动作。示例只更新本地 SQLite 事务。如果确认还要发外部请求，让该请求也带幂等键，并保存执行结果以便超时后查状态。

```powershell
python -B -m examples.action_queue
```

离线示例先输出 `pending`，再输出 `confirmed`，第二次确认得到同一条结果。可加 `--db ./actions-demo.sqlite` 把记录保存在本地。

## 运行和自测

代码使用 Python 3.10+。在仓库根目录运行上面的离线命令。自测覆盖搜索、响应结构、多个工具结果配对、循环上限、日程缺字段和冲突、空档与时区，以及客服路由、检索指标、批量失败和幂等。新增边界用例可直接看 [扩展示例测试](tests/test_extended_examples.py#L14)。

```powershell
python -B -m unittest discover -s tests -v
```

接真实 API 时，在环境中设置 `OPENAI_API_KEY`，安装依赖，将示例里的 `MODEL_ID` 换成环境可用且支持工具调用或结构化输出的 GPT 模型名。Windows 的 IANA 时区数据也在依赖表里。

```powershell
python -m pip install -r requirements.txt
python -B -m examples.starter_rag 'How do I cancel a booking?' --model MODEL_ID
python -B -m examples.rag_tools 'How do I cancel a booking?' --model MODEL_ID
python -B -m examples.calendar_cli '明天上午10点安排30分钟代码评审' --model MODEL_ID --tz Asia/Shanghai --file calendar-demo.json
```

| 如果卡住 | 优先往哪查 |
| --- | --- |
| JSON 或 schema 报错 | 必填字段、可空字段、模型是否支持此 schema |
| 输出里只有工具请求 | 逐项执行后回传 `function_call_output`，再请求最终回复 |
| 正确答案存在却答不出来 | 直接看 Top-k 结果和 ID，确认正确资料是否进了上下文 |
| 模型说创建成功但文件没有变化 | 检查业务分支的真实写入结果和错误路径 |
| 批量输出顺序乱了或丢了一条 | 给输入分配下标，将每条结果或错误都放回对应位置 |
| 用户连续确认两次 | 查幂等键和原子状态更新，读回第一次确认后的记录 |
| 第二题改挂了第一题 | 拿第一题样例跑纯函数，核对原接口的输入输出，再测试第二题的组装 |
