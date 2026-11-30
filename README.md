# Python 大模型应用笔试代码速查

按题目里的关键词找对应实现。每节给出思路、要写的 Python 函数和可运行示例。示例来自公开资料，使用虚构的 FAQ 和日历数据。考试中能否打开自己的公开仓库、参考或复制预写代码，请以主办方的明确许可为准。

| 看到什么题 | 用什么知识点 | 先打开哪段代码 |
| --- | --- | --- |
| 给一批资料，返回最相关的几条 | 关键词索引、Top-k、稳定排序 | [A 固定 RAG 与接手已有代码](#a-固定-rag-与接手已有代码) · [search](examples/starter_rag.py#L40) |
| 第二题要把检索接到现有 `/api/chat`，还要返回来源 ID | 复用第一题函数、依赖注入、兼容响应结构 | [chat](examples/starter_rag.py#L54) · [make_openai_generator](examples/starter_rag.py#L74) |
| 要让 GPT 决定何时搜、搜什么 | Function Calling、schema、工具分发 | [B 工具调用与 Agentic RAG](#b-工具调用与-agentic-rag) · [工具 schema](examples/rag_tools.py#L12) · [dispatch](examples/rag_tools.py#L33) |
| API 返回 `function_call`，怎么把结果交回去 | `call_id`、`function_call_output`、保留历史、循环上限 | [ask_with_tools](examples/rag_tools.py#L49) |
| 自然语言要变成意图、名称、日期和时长 | Structured Outputs、Pydantic、缺失字段追问 | [C 日程助手与业务校验](#c-日程助手与业务校验) · [parse_request](examples/calendar_cli.py#L35) |
| 时间过去了、约重了、恰好接上一场会议 | 时区、UTC、半开区间、先校验再写 | [resolve_local](examples/calendar_cli.py#L73) · [build_event](examples/calendar_cli.py#L97) · [apply_draft](examples/calendar_cli.py#L181) |
| 只显示空闲时间，或总结今天的会议 | 工作时间差集、15 分钟缓冲、按本地日期读日历 | [available_slots](examples/calendar_cli.py#L127) · [describe_events](examples/calendar_cli.py#L194) |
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

## 运行和自测

代码使用 Python 3.10+。在仓库根目录运行上面的离线命令。自测覆盖搜索、响应结构、多个工具结果配对、循环上限、日程缺字段和冲突、空档与时区。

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
| 第二题改挂了第一题 | 拿第一题样例跑纯函数，核对原接口的输入输出，再测试第二题的组装 |
