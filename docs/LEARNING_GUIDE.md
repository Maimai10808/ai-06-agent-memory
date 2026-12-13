# AI Agent Memory：截断、摘要与语义检索

这份文档对应当前 `memory-ts` 源码，以及 2026-12-06 在本机 Node.js、DashScope 和 Milvus 上的实际运行。它不是安装说明。读完后应该能够回答：模型为什么会“记得”上一句，以及应用程序究竟替它保存、丢掉、压缩和重新找回来了什么。

## Chapter 01 — Project Overview

普通的一次 `model.invoke()` 不会把上一次请求留在模型里。聊天应用看起来有记忆，是因为程序把旧消息再次放进了新的请求。

这个项目学习的就是这件事的工程版本，分成两层：

| 层 | 要解决的问题 | 本项目的做法 |
| --- | --- | --- |
| Memory Storage | 历史放在哪里 | 进程内存、JSON 文件、Milvus |
| Memory Strategy | 这次请求该看到哪些历史 | 截断、增量摘要、语义检索，以及三者的组合 |

核心功能：

- 证明不带历史的第二次调用不知道第一次说过的代号。
- 在一次进程里累积 Human + AI 消息。
- 把消息写成 JSON，下次进程再读回来。
- 按条数、按 token、按完整轮次截断。
- 用滚动摘要压缩旧轮次，同时保留原始消息。
- 把每一轮对话写成向量，并按 `session_id` 检索。
- 用 `MemoryManager` 在固定预算内组装系统提示、摘要、检索结果、近期对话和当前问题。
- 提供一个命令行助手，把文件历史和向量记忆接到同一会话上。

学完以后应该能够自己实现一个小的上下文调度器：知道原始历史、派生摘要和向量索引不是同一种数据，也知道相似度、预算和事实正确性不是同一个判断。

## Chapter 02 — Prerequisites

必须先掌握：

- TypeScript 的 interface、类和 `async` 函数。
- Node.js ESM：本地导入要写 `.js` 后缀。
- 一条消息数组怎样被模型当成对话上下文。

建议了解：

- LangChain 的 `HumanMessage`、`AIMessage`、`SystemMessage`。
- Zod 怎样在读文件和读数据库结果时做运行时检查。
- 向量、余弦相似度和 Top-K 的基本含义。之前的电子书 RAG 项目用的是同一套 Milvus。

可以边做边补：

- `cl100k_base` 只是近似 token 计数。
- Milvus 的 Collection、标量过滤和一致性级别。
- 有损压缩：摘要一定可能丢掉细节，也可能写出原文没有的话。

## Chapter 03 — Core Concepts & Principles

### 模型调用本身是无状态的

第一次请求告诉模型“代号是 Blue-Panda-728”。第二次如果只发送“我的代号是什么？”，模型看不到第一次的消息。本次无状态实验里，它回答不知道。把第一次的问题和回答一并放进第二次请求后，它回答 Blue-Panda-728。

变化的不是模型权重，而是应用程序重新提交的上下文。有些服务商提供服务端会话，那也是服务在保存状态，不是模型在聊天之后改写了参数。

### Chat History 不是 Memory Strategy

| 概念 | 含义 |
| --- | --- |
| Chat History | 已经发生的消息 |
| Memory Storage | 这些消息放在内存、文件还是向量库 |
| Memory Strategy | 从历史里选出、压缩或检索哪些内容 |
| Context Window | 模型这一次能处理的上下文容量 |
| Context Budget | 本项目人为设定的实验预算，不是模型的真实上限 |

`.env` 里的 `MEMORY_CONTEXT_TOKENS=2000` 是实验预算。它让几轮对话就能看到截断和摘要，不代表 Qwen 只能接受 2000 token。

### 三种策略回答三个不同的问题

- Truncation：最近发生了什么？
- Summarisation：到目前为止，整体发生了什么？
- Retrieval：过去哪几轮和现在这句话有关？

它们不互相替代。只保留最近两轮，会丢掉早期的代号。只做摘要，会损失原句，也可能混入模型补写的内容。只做检索，可能找回一条很相似但已经过时的话，也可能因为预算不够而一条都放不进提示词。

### 和 RAG 的关系

电子书 RAG 把章节块放进 Milvus。这里把一轮 Human + AI 对话放进 Milvus。后面都是 embedding、过滤、Top-K，再把文本交给聊天模型。检索记忆可以看成“数据来源是对话”的 RAG。它额外要处理会话隔离、时间顺序和事实被后来的话修正。

## Chapter 04 — Project Structure

```text
ai-06-agent-memory/
├── data/
│   └── .gitkeep
├── docs/
│   └── LEARNING_GUIDE.md
├── src/
│   ├── config/env.ts
│   ├── infrastructure/
│   │   ├── ai.ts
│   │   └── milvus.ts
│   ├── memory/
│   │   ├── memory.types.ts
│   │   ├── memory.manager.ts
│   │   ├── history/
│   │   ├── strategies/
│   │   └── vector/
│   ├── utils/
│   ├── examples/
│   ├── tests/memory.test.ts
│   └── index.ts
├── .env.example
├── .gitignore
├── package.json
├── pnpm-lock.yaml
└── tsconfig.json
```

`src/config` 和 `src/infrastructure` 负责环境和外部客户端。`src/memory/history` 只负责保存原始消息。`src/memory/strategies` 负责选择和压缩。`src/memory/vector` 负责 Milvus。`MemoryManager` 把这些拼成一次模型调用。`src/examples` 每个文件只演示一个机制。`data/` 里的 JSON 是运行产物，除 `.gitkeep` 外不进入 Git。

## Chapter 05 — Environment & Dependencies

本次验证环境：

| 项 | 实际值 |
| --- | --- |
| 日期 | 2026-12-06 |
| Node.js | v24.5.0 |
| pnpm | 12.26.0 |
| TypeScript | 7.0.2 |
| tsx | 4.23.15 |
| Milvus | `milvusdb/milvus:v3.0.7`，`http://localhost:9091/healthz` 返回 `OK` |
| Chat | `qwen-plus`，temperature 0，`maxTokens` 512 |
| Embedding | `text-embedding-v3`，1024 维 |
| Milvus SDK | `@zilliz/milvus2-sdk-node@3.0.11` |
| LangChain | core 1.5.2，openai 1.8.6 |
| 其他 | zod 4.6.7，dotenv 18.0.10，js-tiktoken 1.0.21 |

依赖各自的理由：

- `@langchain/core` 提供消息类型、内存历史和 `trimMessages`。没有安装完整的 `langchain` 包。
- `@langchain/openai` 用来调用兼容 OpenAI 的聊天和 embedding 接口。
- `js-tiktoken` 用 `cl100k_base` 做预算估算。它不是 Qwen 的官方 tokenizer。
- `@zilliz/milvus2-sdk-node` 保存和检索对话向量。
- `zod` 校验环境变量、历史 JSON 和检索结果。

环境变量见 `.env.example`。API Key 只放在被忽略的 `.env` 中。本次 Key 存在且可用，文档不记录它的值。

```bash
pnpm install
pnpm check
pnpm test
pnpm build
```

实验命令：

```bash
pnpm stateless
pnpm history:memory
pnpm history:file "我正在学习 Milvus，我的实验代号是 Memory-001。"
pnpm history:file "我的实验代号是什么？"
pnpm truncation
pnpm summarization
pnpm seed
pnpm retrieval "我之前部署过什么数据库？"
pnpm hybrid
pnpm start protocol-cli-demo
```

健康检查是 `curl http://localhost:9091/healthz`。本项目复用已经启动的 Milvus，不创建新的 Docker 服务，也不删除 `ebook_collection` 或 `ai_diary_ts`。

## Chapter 06 — Source Code Walkthrough

阅读顺序按数据依赖，不按文件名。

### `src/memory/memory.types.ts`

Responsibility：定义存储接口和上下文结构。

Why It Exists：`MemoryManager` 不应该知道消息在数组里还是在磁盘上。

Dependencies：依赖 LangChain 的 `BaseMessage`。`InMemoryHistory`、`FileHistory` 和 `MemoryManager` 依赖这里的 `ChatHistory`。

Core Implementation：`ChatHistory` 有读取、追加和清空。`ConversationTurn` 固定是一条 human 加一条 ai。`SummaryState.summarizedTurns` 记录已经压进摘要的轮数。`ConversationEntity` 比 `ConversationMemory` 多一个 `vector`。`MemoryContext` 是最终送给模型的那一组材料，不是全部历史。

Data Flow：历史存储返回 `BaseMessage[]`。策略层把它变成摘要、近期消息和 `RetrievedMemory[]`。`buildContext` 再收成 `MemoryContext`。

Expected Behaviour：换一个 Redis 历史实现时，只要它满足 `ChatHistory`，`MemoryManager` 不用改。

Actual Behaviour：文件历史和内存历史都通过了各自实验。接口本身没有单独的可执行入口。

Key Learning Points：依赖的是能力，不是具体介质。存储介质和记忆策略是两件事。

Common Mistakes：把 `MemoryContext.messages` 当成完整历史。它只是这一次请求的上下文。

Further Exploration：给 `ChatHistory` 增加一个只读的数据库实现，看 `MemoryManager` 是否还能工作。

### `src/config/env.ts`

Responsibility：读取并校验配置。

Why It Exists：预算、维度和地址散落在代码里时，实验无法重复。

Dependencies：`dotenv` 和 `zod`。模型、Milvus、摘要和检索都读 `env`。

Core Implementation：`OPENAI_API_KEY` 是可选字符串。`requireApiKey()` 到真正创建模型时才抛错。数字配置使用 `z.coerce.number()`，因此 `.env` 里的 `"1024"` 可以变成数字。

Data Flow：进程环境变量进入 `env` 对象，再进入预算和客户端。

Expected Behaviour：截断实验不需要 Key。调用聊天或 embedding 时，空 Key 会失败。

Actual Behaviour：本次 `.env` 中的 Key、Base URL、`qwen-plus` 和 `text-embedding-v3` 可以完成全部模型实验。

Key Learning Points：延迟初始化让纯本地实验和付费实验分开。

Common Mistakes：把 2000 这个预算理解成模型最大上下文。

Further Exploration：把 `MEMORY_RECENT_TOKENS` 改成 80，重跑 `pnpm truncation` 不会变，因为它把预算写在示例参数里；重跑 hybrid 才会变。

### `src/utils/tokenizer.ts`

Responsibility：给预算管理一个可重复的长度单位。

Why It Exists：按字符或按消息条数截断，都不能代表模型看到的体积。

Dependencies：`js-tiktoken` 的 `cl100k_base`。截断、摘要和 `MemoryManager` 都调用它。

Core Implementation：`countMessageTokens` 统计的是 `message.toDict()` 的 JSON，再加 4。这样角色和附加字段会进入估算。`truncateTextByTokens` 按 token 切片后再 decode，避免把汉字切成半个字节。

Data Flow：文本或消息进去，得到一个整数。这个整数只比较预算，不发送给模型。

Expected Behaviour：不同字符串的 token 数和字符数不必相等。

Actual Behaviour：

| 文本 | 字符数 | cl100k_base token |
| --- | ---: | ---: |
| Hello | 5 | 1 |
| 你好 | 2 | 2 |
| TypeScript | 10 | 2 |
| 我正在学习人工智能 | 9 | 10 |

Key Learning Points：没有“一个字等于一个 token”的规则。Qwen 服务端的真实计数仍可能不同，所以 `MemoryManager` 预留了 128 token 的安全边距。

Common Mistakes：用这个数字和供应商账单上的 token 逐项对账。

Further Exploration：换一个 encoding 名称，观察同一句话的计数变化。不要在生产里假装它就是 Qwen tokenizer。

### `src/utils/messages.ts`

Responsibility：从消息里取文本、组成完整轮次、检查会话 ID。

Why It Exists：`message.content` 可能是字符串，也可能是内容块数组。截断如果切在半轮上，模型会看到没有问题的回答，或者没有回答的问题。

Dependencies：被历史格式化、摘要、检索和 `MemoryManager` 使用。

Core Implementation：`groupConversationTurns` 要求消息数为偶数，并且奇数位是 human、偶数位是 ai。`validateSessionId` 只允许 1 到 64 位的字母、数字、下划线和连字符。这个限制和 Milvus 里 `session_id` 的 64 字节上限对齐，因为这些字符每个都是 1 字节。

Data Flow：`BaseMessage[]` 变成 `ConversationTurn[]`，需要文本时再变回字符串。

Expected Behaviour：单独一条 human 会抛出“不完整的对话轮次”。`"bad id"` 会抛出“非法 sessionId”。

Actual Behaviour：`pnpm test` 覆盖了这两个失败路径。

Key Learning Points：完整轮次是本项目的最小对话单位。Tool Calling 以后不能再假设每两条消息就是一轮，因为中间会插入工具消息。

Common Mistakes：直接写 `message.content.slice(0, 50)`。内容是数组时这会在类型检查阶段失败。

Further Exploration：故意插入一条 `SystemMessage`，看分组在哪里拒绝。

### `src/infrastructure/ai.ts`

Responsibility：懒创建聊天模型和 embedding 模型，并检查向量。

Why It Exists：实验脚本不应该各自配置 Base URL、维度和重试。

Dependencies：`@langchain/openai` 和 `env`。摘要、检索和 `MemoryManager` 通过这里进入外部模型。

Core Implementation：两个客户端都是第一次使用时创建。Embedding 请求显式传入 `dimensions: 1024`。`embedDocuments` 要求返回条数和输入条数一致，并且每条向量长度正确、没有 `NaN` 或无穷大。

Data Flow：字符串出去，`number[]` 回来，然后再进入 Milvus。

Expected Behaviour：空查询在发请求前失败。维度不对在写入 Milvus 前失败。

Actual Behaviour：种子数据、检索和 hybrid 的向量都按 1024 维写入成功。没有故意发送错误维度。

Key Learning Points：查询向量和库里的向量必须来自同一个模型和同一个维度。

Common Mistakes：只改 `VECTOR_DIM`，却继续搜索旧集合。

Further Exploration：把 `temperature` 改成 0.7，比较摘要是否更不稳定。当前值是 0，是为了让实验更容易重复，不是为了保证逐字相同。

### `src/infrastructure/milvus.ts`

Responsibility：管理客户端连接，并识别 SDK 的失败状态。

Why It Exists：Milvus 方法有时返回错误对象，而不抛出 JavaScript 异常。调用方如果只看结果数组，会把失败看成“没有记忆”。

Dependencies：被 schema、repository 和所有需要数据库的入口使用。

Core Implementation：`assertMilvusSuccess` 拒绝不是 `Success`、`0` 或 `"0"` 的 `error_code`，也拒绝非零 `code`。`runWithMilvus` 保证任务结束后 `closeConnection()`，并把客户端引用清掉。

Data Flow：实验入口调用 `runWithMilvus`，任务内部通过 `getMilvusClient()` 拿到同一个连接。

Expected Behaviour：连接失败会把原始错误抛出。任务成功或失败都会断开。

Actual Behaviour：种子、检索、hybrid 和 CLI 都连上了 `localhost:19530`。没有再停掉 Docker 来模拟断线。

Key Learning Points：资源生命周期和业务成功是两件事情。状态码必须先看，再解释结果。

Common Mistakes：在 `IndexNotExist` 上直接调用通用成功检查。那表示“还没有索引”，初始化应该继续创建。

Further Exploration：把 `MILVUS_ADDRESS` 临时设成 `127.0.0.1:1`，确认错误发生在连接阶段。不要改共享的 `.env` 后忘记改回。

### `src/memory/history/in-memory.history.ts`

Responsibility：进程内的历史存储。

Why It Exists：它是最容易看到的“消息数组在增长”。

Dependencies：包装 LangChain 的 `InMemoryChatMessageHistory`，实现 `ChatHistory`。

Core Implementation：`getMessages` 返回副本。调用方以后修改返回值，不会直接改掉内部数组。

Data Flow：每一轮把 human 和 ai 追加进去，下一轮 `invoke` 前再全部读出。

Expected Behaviour：同一进程里的后续问题能看见前面的消息。进程退出后数据消失。

Actual Behaviour：`pnpm history:memory` 三轮之后打印“共保存 6 条消息”。第二轮准确复述了“TypeScript 和 Milvus”。

Key Learning Points：内存历史只解决一次进程中的连续性。

Common Mistakes：把它叫作长期记忆。它的介质是内存，生命周期是进程。

Further Exploration：在示例末尾调用 `clear()`，再问一次刚才的主题。

### `src/memory/history/file.history.ts`

Responsibility：把消息变成可跨进程恢复的 JSON。

Why It Exists：类实例不能靠 `JSON.stringify` 保留方法。必须保存普通数据，再按类型重建消息。

Dependencies：Node.js 文件 API、Zod、`HumanMessage`、`AIMessage`、`SystemMessage`。

Core Implementation：路径是 `data/<sessionId>.history.json`。写入先落到临时文件，再 `rename` 到目标文件，避免进程中断时留下半截 JSON。读取时 Zod 只接受带 `type` 和 `content` 的对象。然后按 `human`、`ai`、`system` 重建消息。

这里没有把 JSON 断言成 LangChain 的 `StoredMessage`。那个类型还要求 `role`、`name` 和 `tool_call_id`，而 `toDict()` 的 kwargs 经常没有这些字段。文本对话只需要类型和内容就能恢复。

Data Flow：`BaseMessage.toDict()` 到磁盘，下次启动再变回 `BaseMessage`。

Expected Behaviour：第一次启动是 0 条。退出后第二次能看到上一次的消息。

Actual Behaviour：第一次 `history:file` 打印“从文件恢复了 0 条消息”。第二次打印 2 条，并回答代号是 Memory-001。文件里实际有 4 条记录，类型依次是 human、ai、human、ai，因为第二次问答也写回了文件。

Key Learning Points：序列化保存的是数据，不是对象身份。原子替换降低了损坏风险，但没有多进程文件锁。

Common Mistakes：读出 JSON 后直接把它当 `HumanMessage` 使用。没有原型，`getType()` 就不存在。

Further Exploration：在写入后删掉文件里的最后一条，再启动，观察分组函数怎样拒绝不完整轮次。

### `src/memory/strategies/truncation.memory.ts`

Responsibility：演示三种截断。

Why It Exists：截断是最便宜的记忆策略，也最容易切坏对话结构。

Dependencies：`trimMessages`、token 计数和轮次分组。

Core Implementation：

- `byMessageCount` 取数组末尾。它可能留下一条没有问题的回答。
- `byTokenCount` 调用 LangChain 的 `trimMessages`，策略是保留最后部分，从 human 开始，不允许切开支离破碎的单条消息。
- `byCompleteTurns` 从最后一轮向前累加，一轮放不下就停止。它不会保留更早但更短的轮次，所以保留的是最近的连续历史。

Data Flow：输入完整历史，输出一个新数组。调用方的原始数组不会被删短。

Expected Behaviour：预算小到一轮都放不下时，完整轮次截断得到空数组。按条数截断仍可能留下半轮。

Actual Behaviour：示例里的 10 条消息估算为 396 token。保留最后 4 条时，正好是 Memory 和 MCP 两轮。150 token 预算下，`trimMessages` 只留下 MCP 那一轮，估算 87。完整轮次截断也只留下这一轮，估算 86。差 1 的原因是两条路径包装消息的方式不完全相同；两者都没有超过 150。

Key Learning Points：截断影响的是这次上下文，不是数据库里的原始历史。

Common Mistakes：用 `slice(-3)` 之后还以为 human 和 ai 仍然成对。

Further Exploration：把示例里的 150 改成 50、200 和 500。50 应该连最后一轮也放不下。

### `src/memory/strategies/summarization.memory.ts`

Responsibility：增量摘要，并把摘要状态单独保存。

Why It Exists：每次都把全部历史重新发给摘要模型，会重复付费，也会重复压缩已经压缩过的内容。

Dependencies：聊天模型、轮次工具、截断策略和文件系统。

Core Implementation：`compact` 先读 `summarizedTurns`。尚未摘要的轮次加上旧摘要如果还没超过触发预算，就什么都不做。超过之后，用完整轮次截断留出最近部分，只摘要更早的部分。每批最多 4 轮。每一批成功后立刻保存状态，失败时不会把指针移过尚未成功的批次。摘要文本还会被截到 `MEMORY_SUMMARY_TOKENS`。原始消息不在这里删除。

Data Flow：旧摘要加新轮次进入模型，新的 `SummaryState` 写入 `data/<session>.summary.json`。

Expected Behaviour：第二次调用只增加新轮次对应的 `summarizedTurns`，不从 0 开始。

Actual Behaviour：10 条消息估算 432 token。触发预算 120、保留预算 80 时，第一次摘要覆盖 5 轮。追加 4 条消息后，指针变成 7。原始数组长度仍是 14。摘要保留了 TypeScript、Milvus、Blue-Panda-728、MCP 和 Python。它也写出了原文没有的“Model Control Protocol”和具体 Python 库名。这是有损压缩之外的生成性增补。

Key Learning Points：`summarizedTurns` 是增量摘要的水位线。摘要是派生数据，原始历史才是可重建的来源。

Common Mistakes：摘要成功后删除原消息。一旦摘要写错，就没有办法再生成。

Further Exploration：把触发预算改得很大，确认 `summarizedTurns` 保持不变。再把摘要文件里的数字改得大于实际轮数，确认程序拒绝不一致状态。

### `src/memory/vector/conversation.schema.ts`

Responsibility：准备对话集合和 FLAT 索引。

Why It Exists：检索代码不应该散落着字段长度和索引参数。

Dependencies：Milvus SDK。`seed`、`retrieval`、hybrid 和 CLI 都会调用初始化。

Core Implementation：集合名来自 `MILVUS_COLLECTION`，本次是 `agent_memory_conversations`。字段是 `id`、`session_id`、`content`、`round`、`timestamp` 和 1024 维 `vector`。集合已经存在时只核对维度，不删除重建。`listIndexes()` 在 SDK 3.0.11 返回的是 `indexes: string[]`。没有索引时状态是 `IndexNotExist`，这会继续创建 `conversation_vector_index`。索引是 FLAT 和 COSINE。最后 `loadCollectionSync`，因为未加载的集合不能搜索。

Data Flow：初始化成功后，repository 才能 upsert 和 search。

Expected Behaviour：第二次运行不重复创建集合和索引。维度不一致时停止，而不是丢弃别人的集合。

Actual Behaviour：第一次 `pnpm seed` 打印已创建集合和索引。第二次只打印“已提交 5 条历史记忆”。`learning-demo` 的 count 仍是 5。

Key Learning Points：FLAT 在这个数据量上做精确比较，便于观察分数。`session_id` 是会话隔离的最低条件，不是用户权限系统。

Common Mistakes：写成旧课程里的 `index_names`。索引已经存在时，这个字段是 `undefined`，程序会反复尝试建索引。

Further Exploration：在 Attu 或描述接口里看这六个字段。不要为了试错去 drop collection。

### `src/memory/vector/conversation.repository.ts`

Responsibility：写入、搜索和按会话删除。

Why It Exists：把过滤表达式、度量类型和状态检查留在一个地方。

Dependencies：Milvus 客户端和 Zod。`RetrievalMemory` 是它的主要调用者。

Core Implementation：upsert 前检查会话 ID 和 UTF-8 字节长度。search 使用余弦、`Strong`，过滤表达式是 `session_id == "..."`，引号由 `JSON.stringify` 处理。结果用 Zod 解析。delete 也使用 `Strong`。删除默认一致性时，刚写入、搜索已经能看见的行，删除操作却可能还看不见。

Data Flow：`ConversationEntity` 进入 upsert。search 返回带 `score` 的 `RetrievedMemory`。

Expected Behaviour：另一个会话的过滤结果是空的。同一主键再写一次不增加行数。

Actual Behaviour：`other-session` 检索到 0 条。重复 seed 后 `learning-demo` 仍是 5 条。删除探针时，`delete_cnt` 返回 1，但同一次进程里紧接着的 search 仍返回那一条。新的进程里 count 和 search 都是 0。`learning-demo` 没有被删掉。

Key Learning Points：标量过滤决定“哪一个会话”，向量分数决定“哪几条更近”。删除成功状态和立刻可见不是同一时刻。

Common Mistakes：搜索失败时把空 `results` 解释成没有记忆。必须先看状态码。

Further Exploration：用包含引号的会话 ID 做一次过滤。当前正则会先拒绝它，这是有意的边界。

### `src/memory/strategies/retrieval.memory.ts`

Responsibility：把一轮对话变成向量记忆，并按阈值召回。

Why It Exists：repository 不应该决定怎样把 human 和 ai 拼成一段文本。

Dependencies：embedding、repository 和 `formatTurn`。

Core Implementation：`remember` 用 UUID 做主键，保存一整轮文本。`rememberMany` 先批量 embedding，再逐条确认向量存在。`recall` 先取 Top-K，再用 `minScore` 去掉不够近的候选。Top-K 只保证“最接近的 K 条”，不保证它们真的相关。

Data Flow：一轮对话变成一条 `content`，再变成 1024 个数，最后可能回到提示词。

Expected Behaviour：问数据库时，部署 Milvus 的那一轮排在前面。问一个没有记录的会话时没有结果。

Actual Behaviour：见 Chapter 08 的检索表。hybrid 会话后来独立召回了 6 条，最高分 0.7265。

Key Learning Points：完整轮次比单句更容易保留问答关系，也会让一条记忆变长，从而更难塞进检索预算。

Common Mistakes：看到高分就认为内容仍然有效。用户后来修正过的旧偏好，也可能因为措辞接近而被找回。

Further Exploration：把 `MEMORY_MIN_SCORE` 改成 0.6，再跑“我之前部署过什么数据库？”。本次第三名大约是 0.495，会被丢掉。

### `src/memory/memory.manager.ts`

Responsibility：决定模型这一次到底看见什么。

Why It Exists：单独的截断、摘要和检索都不会自动组成一个安全的提示词。

Dependencies：历史接口、三种策略、token 计数和聊天模型。

Core Implementation：`buildContext` 的顺序是：

1. 计算系统提示和当前用户输入的固定成本。总预算是 `MEMORY_CONTEXT_TOKENS - 128`。
2. 对全部原始历史调用 `compact`。
3. 只从“尚未摘要的消息”里取最近的完整轮次。
4. 按当前会话检索，并去掉和近期轮次文本完全相同的记忆。
5. 如果总长超预算，就从近期消息前面整轮删掉。仍然超预算就清空摘要。
6. 逐条尝试加入检索结果。单条或总数超预算就弹出。

`chat` 先构建上下文并调用模型，成功后才把这一轮写入历史。这样模型失败不会留下半轮。向量归档失败只打印警告，因为文件历史已经是原始记录，索引以后可以重建。

Data Flow：用户输入进去，`MemoryContext` 出来，模型回答再分成文件历史和向量索引两条写入路径。

Expected Behaviour：第一轮没有历史，所以近期消息和检索都是 0。历史变长后，摘要水位上升。太长的完整轮次不会被切成半轮塞进近期预算。

Actual Behaviour：hybrid 前三轮 `recentMessages` 是 0，因为模型的长回答超过了 600 token 的完整轮次预算。第四轮开始出现摘要。独立检索能找到 6 条 hybrid 记忆，但每条约 900 多个字符，放不进 500 token 的检索预算，所以 `retrievedMemories` 一直是 0。CLI 的第二轮把较短的第一轮放进了 `recentMessages: 2`。那次检索结果和近期原文重复，也被去掉了。

Key Learning Points：这个函数是上下文调度器。检索到了，不等于放进了提示词。

Common Mistakes：把 `retrievedMemories: 0` 理解成 Milvus 里没有数据。要分开看召回、去重和预算。

Further Exploration：把聊天模型的 `maxTokens` 降到 120，让一轮回答变短，再观察近期消息和检索结果是否同时出现。

### `src/index.ts`

Responsibility：交互式入口。

Why It Exists：把 `MemoryManager` 放进一个可以连续输入的会话里。

Dependencies：readline、文件历史、集合初始化和管理器。

Core Implementation：默认会话是 `personal-learning`，也可以从命令行传入。`/history` 只打印原始消息条数。`/exit` 结束循环。标准输入关闭时，readline 会抛出 `ERR_USE_AFTER_CLOSE`。这是管道结束或 Ctrl-D，不是一轮对话失败，循环会正常停止。

Data Flow：一行输入进入 `chat`，回答和诊断打印出来，文件与向量各自更新。

Expected Behaviour：同一个会话再次启动时，`/history` 能看见上次留下的消息。

Actual Behaviour：`protocol-cli-demo` 的第一轮保存了代号 Memory-TS-42，归档成功。随后那次管道因为旧代码在读取下一行时崩溃。修复后，`/history` 先看到 2 条；再进行一轮后，编译出的 `node dist/index.js` 看到 4 条，进程退出码是 0。

Key Learning Points：诊断字段描述的是这次上下文，不是全部历史条数。

Common Mistakes：用 `/history` 的条数判断摘要是否生效。摘要不删除原始消息，所以条数只会增加。

Further Exploration：使用两个不同的会话名各说一个代号，再交叉提问。过滤应该阻止串会话。

### 示例文件

`src/examples/01` 到 `08` 都是薄入口。它们把上面的机制放到固定输入上，避免一开始就面对交互式程序。每个示例的观察方法在 Chapter 08。`05-summarization.ts` 原先是空文件，直接运行会成功退出但不做任何事；已经按实验设计补回。

### `src/tests/memory.test.ts`

Responsibility：不访问网络的回归检查。

Why It Exists：会话 ID、半轮截断和 token 比例不需要模型也能被破坏。

Actual Behaviour：`pnpm test` 4 项通过。

## Chapter 07 — Architecture & Data Flow

```mermaid
flowchart TD
  userInput[当前用户输入] --> manager[MemoryManager.buildContext]
  history[ChatHistory] --> manager
  manager --> summary[SummarizationMemory.compact]
  manager --> recent[按完整轮次保留最近消息]
  manager --> recall[RetrievalMemory.recall]
  summary --> assemble[按预算组装]
  recent --> assemble
  recall --> assemble
  assemble --> llm[Chat Model]
  llm --> answer[回答]
  answer --> history
  answer --> vectors[Milvus 中的会话记忆]
```

一次 hybrid 调用的阶段：

1. 从文件读出原始消息。这一步不调用模型。
2. 摘要水位还没覆盖的旧轮次，可能触发聊天模型生成新摘要。
3. 近期窗口只看完整轮次。放不下一整轮，就整轮留在文件里，但不进入这次提示词。
4. Embedding 模型把当前问题变成查询向量。Milvus 在当前 `session_id` 内做余弦 Top-K。
5. 去掉与近期原文完全相同的记忆，再按检索预算逐条放入。
6. 聊天模型只看见组装后的消息。
7. 成功后，原始轮次追加到 JSON。向量写入失败不会回滚这个 JSON。

```text
SystemMessage
+ 可选的 historical_memory_data
    summary
    retrieved memories
+ 尚未摘要的近期完整轮次
+ 当前 HumanMessage
```

模块依赖是单向的：示例和 CLI 依赖管理器，管理器依赖策略，策略依赖基础设施。聊天模型不连接 Milvus。Milvus 也不生成回答。

## Chapter 08 — Hands-on Experiments

### Experiment 01 — 无状态调用

Experiment Objective：区分“模型记得”和“程序把历史重新提交”。

Related Source Files：`src/examples/01-stateless.ts`、`src/infrastructure/ai.ts`。

Execution Command：`pnpm stateless`

Execution Process：同一模型先接收代号，再分别接收没有历史的追问和带有第一轮消息的追问。

Expected Output：两次追问的答案不同。

Actual Output：没有历史时，模型说不知道该代号。带上第一轮后，它回答 Blue-Panda-728。

How to Interpret the Result：记忆出现在第二次请求的消息数组里。

What to Observe：两次追问的输入数组长度。

Modify and Explore：删掉 `firstResponse`，只保留第一个 human。模型仍然可能看见代号，因为问题本身还在。再把第一个 human 也删掉，就回到无状态结果。

### Experiment 02 — 进程内历史

Experiment Objective：历史数组如何一轮轮变长。

Related Source Files：`src/examples/02-in-memory.ts`、`in-memory.history.ts`。

Execution Command：`pnpm history:memory`

Execution Process：每轮都把系统提示、已有历史和新问题一起提交，再把问题和回答写回内存。

Expected Output：第二轮能复述第一轮的学习内容。最终消息数是问题数的两倍。

Actual Output：第二轮回答“我正在学习 TypeScript 和 Milvus”。结束后保存 6 条消息。

How to Interpret the Result：存储策略是“全部保留”，管理策略是“全部提交”。这只在历史很短时成立。

What to Observe：每一轮发送前的历史长度。

Modify and Explore：再加一个问题“第一句和第二句分别是什么”。然后停掉进程，确认没有文件被写成这个实验的历史。

### Experiment 03 — 文件恢复

Experiment Objective：进程结束后消息还能回来。

Related Source Files：`src/examples/03-file-history.ts`、`file.history.ts`。

Execution Command：

```bash
pnpm history:file "我正在学习 Milvus，我的实验代号是 Memory-001。"
pnpm history:file "我的实验代号是什么？"
```

Execution Process：第一次读取缺失文件并得到空历史。回答成功后写入 JSON。第二次启动先读出旧轮次，再追加新轮次。

Expected Output：恢复条数从 0 变成 2，第二次回答包含 Memory-001。

Actual Output：与预期一致。完成后的文件有 4 条消息，第一条内容就是 Memory-001 那句用户输入。

How to Interpret the Result：恢复的是序列化数据重建出的消息对象。模型回答里还编造了并不存在的 Milvus collection 名称；代号本身来自历史，后面的“元数据日志”不是文件里的结构。

What to Observe：`data/file-learning-demo.history.json` 的 `type` 字段和 `data.content`。

Modify and Explore：把第二次命令换成一个与代号无关的问题，看模型是否还主动提起它。那取决于整段历史都被提交，而不是取决于检索。

### Experiment 04 — 三种截断

Experiment Objective：条数、token 和完整轮次的差别。

Related Source Files：`src/examples/04-truncation.ts`、`truncation.memory.ts`、`tokenizer.ts`。

Execution Command：`pnpm truncation`，以及 `node dist/examples/04-truncation.js`。

Execution Process：构造 5 轮固定消息，分别用三种方法截断。不调用模型和 Milvus。

Expected Output：按条数可以保留两轮；150 token 只能保留最后一轮。

Actual Output：原始估算 396。最后 4 条是 Memory 与 MCP 两轮。两种 token 截断都只剩 MCP 轮，估算分别是 87 和 86。编译后的程序给出同样的 396、87 和 86。

How to Interpret the Result：`trimMessages` 和手写轮次循环都保护了最后一轮的完整性，但计数差 1。预算比较必须使用同一个计数函数，不能混用两套结果。

What to Observe：输出里 human 和助手是否成对。

Modify and Explore：把 150 改成 50、200、500。再把 `byMessageCount` 的 4 改成 1，看它留下一条没有问题的回答。

### Experiment 05 — 增量摘要

Experiment Objective：摘要水位线怎样前进，原始消息是否还在。

Related Source Files：`src/examples/05-summarization.ts`、`summarization.memory.ts`。

Execution Command：`pnpm summarization`

Execution Process：先压缩 5 轮，再追加 2 轮并再次压缩，最后用摘要加未压缩的近期消息回答“学习路线”。

Expected Output：`summarizedTurns` 增加，消息数组不变短。

Actual Output：第一次是 5，更新后是 7。原始历史仍然保留 14 条。摘要包含 TypeScript、Milvus、代号、MCP 和 Python。回答又把 MCP 展开成原文没有的协议全称，并加入了具体 Python 库。

How to Interpret the Result：增量摘要避免了从第一轮重新开始。它不能保证摘要只含原文事实，因为摘要器本身也是生成模型。

What to Observe：两次 `summarizedTurns` 和 `data/summary-demo-*.summary.json`。会话 ID 含随机 UUID，所以重复运行不会覆盖同一次状态。

Modify and Explore：把 `compact` 的触发值从 120 提高到 5000，确认第二次不会前进。再手动把摘要改错，看回答是否跟着错摘要走。

### Experiment 06 — 写入向量记忆

Experiment Objective：固定主键让实验数据可以重复写入。

Related Source Files：`src/examples/06-seed-conversations.ts`、schema 和 retrieval。

Execution Command：`pnpm seed`

Execution Process：初始化集合和索引，把 5 条固定 ID 的对话 embedding 后 upsert。

Expected Output：第一次创建集合和索引。再次运行不新增行。

Actual Output：第一次打印创建集合、创建索引，并提交 5 条。第二次不再打印创建索引。`session_id == "learning-demo"` 的 Strong count 两次都是 5。

How to Interpret the Result：Upsert 的身份是主键。这 5 个 ID 是稳定的，所以重复实验覆盖同一行。`RetrievalMemory.remember` 使用 UUID，那个路径每次都会新增，不能靠重复调用保持行数不变。

What to Observe：第二次运行是否还尝试创建索引。

Modify and Explore：改一条 seed 的 `content` 但保留 ID，再检索旧问题，看文本是否已更新。

### Experiment 07 — 语义召回

Experiment Objective：Top-K、分数和会话过滤各自做什么。

Related Source Files：`src/examples/07-retrieval.ts`、`retrieval.memory.ts`。

Execution Command：

```bash
pnpm retrieval "我之前部署过什么数据库？"
pnpm retrieval "我最喜欢使用什么编程语言？"
pnpm retrieval "我下一步准备学习什么技术？"
pnpm retrieval "Which vector database have I studied?"
```

Execution Process：问题 embedding 后只在 `learning-demo` 中搜索 3 条，再把结果交给聊天模型。

Expected Output：数据库问题靠近 Milvus 那一轮，语言问题靠近 TypeScript 那一轮。另一个会话没有结果。

Actual Output：

| 问题 | 第 1 名 | 第 2 名 | 第 3 名 |
| --- | --- | --- | --- |
| 部署过什么数据库 | 第 2 轮 Milvus，0.5806 | 第 3 轮 RAG，0.5240 | 第 1 轮 TypeScript，0.4946 |
| 喜欢什么语言 | 第 1 轮 TypeScript，0.6733 | 第 4 轮阅读源码，0.5287 | 第 2 轮 Milvus，0.4679 |
| 下一步学什么 | 第 4 轮阅读源码，0.5633 | 第 5 轮 MCP，0.5313 | 第 1 轮 TypeScript，0.4898 |
| Which vector database | 第 3 轮 RAG，0.5386 | 第 2 轮 Milvus，0.5351 | 第 4 轮阅读源码，0.5233 |

模型最终都回答到了 Milvus、TypeScript 或 MCP。英文问题的第一名不是 Milvus 那一轮，但 Milvus 在前三名里，模型仍然答对。`other-session` 的同样数据库问题返回 0 条。编译后的 `node dist/examples/07-retrieval.js` 复现了数据库问题的前三名分数。

How to Interpret the Result：第一名是相对最近，不是“唯一正确的事实”。下一步问题的第一名其实是学习方式，MCP 排在第二；模型综合了前三名才答出 MCP。

What to Observe：分数是否从高到低，以及回答引用的轮次是否真的出现在检索列表里。

Modify and Explore：把 Top-K 改成 1，再问下一步。MCP 那一轮可能进不了提示词。

### Experiment 08 — 混合调度

Experiment Objective：摘要、近期消息和检索怎样竞争同一块预算。

Related Source Files：`src/examples/08-hybrid-memory.ts`、`memory.manager.ts`。

Execution Command：`pnpm hybrid`

Execution Process：同一个 `hybrid-learning-demo` 连续问 6 个问题。每轮都写文件和向量。

Expected Output：历史变长后出现摘要。检索预算足够时，相关旧轮次进入上下文。

Actual Output：前三轮估算 token 约 233 到 241，`recentMessages` 和 `retrievedMemories` 都是 0，因为还没有可放入预算的历史轮次，或第一批长回答已经超过 600 token。第四轮开始 `hasSummary` 为真，估算上升到约 722 到 739。`memoryArchived` 每轮都是 true。结束后该会话 count 是 6。用“我之前学习过哪些技术？”独立召回，前三名分数是 0.7265、0.6052、0.5631，长度约 938 到 977 字符。这些结果没有进入 hybrid 提示词，因为一条完整记忆就超过 `MEMORY_RETRIEVAL_TOKENS=500`。回答主要依据摘要，并把摘要里扩写的 `infer`、Node.js 20 和 MCP 版本继续说了出来。

How to Interpret the Result：混合策略这次实际生效的是摘要，不是检索。检索没有失败；它在组装阶段被预算丢掉了。近期窗口也要求整轮放得下，所以长回答会让 `recentMessages` 保持 0。

What to Observe：诊断里的四个数字要分开读。再单独调用 `recall`，确认 Milvus 里是否真有记录。

Modify and Explore：减小 `maxTokens`，或提高 `MEMORY_RETRIEVAL_TOKENS`。只改其中一个，才能看出是回答太长，还是检索预算太小。

### Experiment 09 — CLI 持久会话

Experiment Objective：交互入口使用和示例相同的管理器。

Related Source Files：`src/index.ts`。

Execution Command：

```bash
pnpm start protocol-cli-demo
printf '/history\n/exit\n' | node dist/index.js protocol-cli-demo
```

Execution Process：第一轮说明代号 Memory-TS-42。修复标准输入关闭的处理后，再次打开会话只发送 `/history` 和 `/exit`。

Expected Output：历史条数随完整轮次增加，退出码为 0。

Actual Output：第一轮 `memoryArchived: true`。当时管道在模型返回后关闭，旧代码抛出 `ERR_USE_AFTER_CLOSE`。文件里已经有 2 条消息。修复后 `/history` 显示 2 条。又完成一轮短回答“TS-42”后，`recentMessages` 是 2，进程退出码是 0。编译入口最后看到 4 条历史。

How to Interpret the Result：短回答可以进入近期窗口。检索到的旧轮次如果和这个窗口文本相同，会被当作重复信息去掉。

What to Observe：诊断里的 `recentMessages` 与 `/history` 的总条数不同。

Modify and Explore：在两个会话里分别设置不同代号，再问“我的代号是什么”。

## Chapter 09 — Technical Comparisons & Design Decisions

| 维度 | 按条数截断 | 按 token 截断 | 完整轮次截断 | 摘要 | 检索 |
| --- | --- | --- | --- | --- | --- |
| 依据 | 数组位置 | 估算体积 | 估算体积加轮次边界 | 模型压缩 | 余弦相似度 |
| 额外模型 | 无 | 无 | 无 | 聊天模型 | Embedding |
| 信息损失 | 丢掉早期上下文 | 丢掉早期上下文 | 可能整轮丢掉 | 有损，且可能增补 | 可能漏掉，也可能找回过时信息 |
| 本次观察 | 4 条刚好两轮 | 150 token 留一轮 | 150 token 留一轮 | 水位从 5 到 7 | Top-1 不一定是目标事实 |

当前选择 FLAT，是因为 5 到 6 条记忆不需要近似索引，分数可以直接比较。选择文件而不是数据库保存原始历史，是为了看见 JSON 和消息对象之间的转换。选择保留原消息，是因为本次摘要确实写进了用户没说过的细节。

这些不是唯一正确的生产方案。短聊天可以只有截断。长期助手通常还需要事实抽取、更新和遗忘。本项目故意没有做这些。

有意留下的简化：

- 只接受 human 与 ai 交替出现。
- token 计数是 `cl100k_base` 近似值。
- 摘要按最多 4 轮分批，不是按摘要模型的真实输入上限分批。
- 文件写入没有跨进程锁。
- 向量归档失败不会自动重试。
- 相似度阈值 0.3 是实验参数。

## Chapter 10 — From Demo to Production

已经有工程价值的部分：延迟创建客户端、状态码检查、临时文件替换、完整轮次、会话过滤、固定主键的 upsert，以及模型失败时不写半轮历史。

不适合直接用于生产的部分：

- 没有用户身份，知道或猜到 `session_id` 就能检索该会话。
- 摘要没有事实校对，错误会进入以后的提示词。
- 同进程内删除后的下一次搜索可能仍看到旧行。
- 每轮都把完整长回答放进向量库，检索预算很容易被一条记忆占满。
- 没有评估集，不能证明阈值 0.3 是否合适。
- 没有并发控制、监控、后台整理和索引重建。

生产系统通常把原始消息放在关系数据库，把工作记忆放在更快的存储，把 Milvus 只当作可重建的语义索引。还要决定一条消息值不值得记住、是否覆盖旧事实，以及什么时候忘记。那是记忆工程，不只是把所有历史向量化。

## Chapter 11 — Recommended Reading Order

| 顺序 | 文件 | 学习重点 |
| --- | --- | --- |
| 01 | `src/memory/memory.types.ts` | 历史、轮次、摘要和上下文是不同结构 |
| 02 | `src/examples/01-stateless.ts` | 无状态调用 |
| 03 | `src/memory/history/in-memory.history.ts` | 最简单的存储 |
| 04 | `src/memory/history/file.history.ts` | 序列化与恢复 |
| 05 | `src/utils/messages.ts` | 完整轮次 |
| 06 | `src/utils/tokenizer.ts` | 预算单位 |
| 07 | `src/memory/strategies/truncation.memory.ts` | 三种截断 |
| 08 | `src/memory/strategies/summarization.memory.ts` | 水位线和有损压缩 |
| 09 | `src/memory/vector/conversation.schema.ts` | 集合与索引 |
| 10 | `src/memory/vector/conversation.repository.ts` | 过滤、状态码、删除可见性 |
| 11 | `src/memory/strategies/retrieval.memory.ts` | Top-K 与阈值 |
| 12 | `src/memory/memory.manager.ts` | 上下文调度 |
| 13 | `src/examples/08-hybrid-memory.ts` | 预算竞争的实际结果 |
| 14 | `src/index.ts` | 把调度器放进连续会话 |

最值得反复读的三个函数是 `SummarizationMemory.compact`、`RetrievalMemory.recall` 和 `MemoryManager.buildContext`。读完后先跑 `pnpm truncation`，再跑 `pnpm stateless` 和 `pnpm retrieval`。

`env.ts`、`ai.ts` 和 `milvus.ts` 知道它们为什么懒加载、为什么检查维度和状态码即可，不必先读。

## Chapter 12 — Technical Glossary

| English | 中文 | Technical Meaning |
| --- | --- | --- |
| Stateless | 无状态 | 一次调用不会自动继承上一次调用的消息 |
| Chat History | 聊天历史 | 已经发生并被保存的消息 |
| Context Window | 上下文窗口 | 模型一次能够处理的上下文容量 |
| Context Budget | 上下文预算 | 应用分配给不同材料的 token 上限 |
| Context Engineering | 上下文工程 | 为当前任务选择并安排输入 |
| Truncation | 截断 | 从本次上下文中去掉一部分历史 |
| Sliding Window | 滑动窗口 | 保留最近一段历史 |
| Summarisation | 摘要 | 用模型压缩历史 |
| Rolling Summary | 滚动摘要 | 用新轮次更新已有摘要 |
| Compaction | 压缩 | 为了预算而减少进入提示词的历史 |
| Retrieval | 检索 | 按相关性取回记录 |
| Recall | 召回 | 从记忆库取出候选 |
| Embedding | 嵌入 | 把文本映射为固定维度向量 |
| Cosine Similarity | 余弦相似度 | 比较向量方向；本项目分数越大越近 |
| Top-K | 前 K 条 | 只取排序后的前缀 |
| Scalar Filtering | 标量过滤 | 用 `session_id` 这类字段限制候选 |
| Session Isolation | 会话隔离 | 一个会话的检索不能返回另一个会话的行 |
| Upsert | 按主键写入 | 有则覆盖，无则新增 |
| Serialisation | 序列化 | 把消息对象变成可存储的数据 |
| Deserialisation | 反序列化 | 把存储数据重建成消息对象 |
| Lossy Compression | 有损压缩 | 摘要不可能保证保留全部细节 |
| Source of Truth | 原始可信记录 | 本项目中是历史 JSON，不是摘要或向量 |
| Consistency Level | 一致性级别 | 本次搜索和删除使用 Strong |
| Working Memory | 工作记忆 | 当前任务正在使用的上下文 |
| Episodic Memory | 情景记忆 | 某一轮具体对话 |
| Semantic Memory | 语义记忆 | 从对话中抽出的稳定事实；本项目还没有单独实现 |

代码里的函数名使用 `summarization`。文档解释概念时保留 summarisation 这个英式拼写，两者指同一机制。

## Chapter 13 — Common Mistakes & Troubleshooting

### 实际遇到的问题

**空的摘要示例**

现象：`pnpm summarization` 约 1 秒退出，没有任何摘要输出。

原因：`src/examples/05-summarization.ts` 是空文件。Node 把空模块当成成功执行。

定位：看文件字节数，不只要看退出码。

解决：补回实验入口。再次运行得到水位线 5 和 7。

避免：实验入口至少要有一个固定输出，空运行不能看起来像成功。

**索引字段名**

现象：如果沿用 `indexes.index_names`，集合没有索引时读到的是空值；索引创建之后，下一次仍可能认为索引不存在。

原因：SDK 3.0.11 的字段是 `indexes`。没有索引时，状态是 `IndexNotExist`。

解决：把 `IndexNotExist` 当成空列表，再创建 FLAT 索引。已有集合只核对维度。

验证：第一次 seed 创建索引，第二次不再创建，行数保持 5。

**删除后同进程仍能搜到**

现象：`delete_cnt` 是 1，同一进程的下一次 search 仍然返回探针。新进程的 count 和 search 是 0。

原因：删除已经执行，但这次客户端上的下一次搜索没有立刻反映它。具体服务器时序没有再拆开。

解决：删除使用 Strong，并记录这个可见性延迟。没有用 sleep 掩盖它。

避免：不要用紧接着的一次搜索单独判定删除失败或成功。再用一个新进程的 count 确认。

**管道输入让 CLI 崩溃**

现象：模型已经回答，进程随后抛出 `ERR_USE_AFTER_CLOSE`。

原因：标准输入在等待模型时结束，readline 被关闭，循环又去读下一行。

解决：把这个错误当作正常结束。

验证：修复后 `/history` 显示已保存的 4 条消息，退出码是 0。编译后的 `dist/index.js` 同样通过。

**混合实验看起来没有检索**

现象：`retrievedMemories` 为 0，但该会话后来可以召回 6 条。

原因：每条记忆大约 900 多个字符，超过 500 token 的检索预算，组装时被弹出。长回答也超过 600 token 的近期轮次预算。

解决：这是预算策略的结果，不是 Milvus 写入失败。要看到检索注入，需要更短的回答或更大的检索预算。

避免：不要只看诊断里的 0。要同时做一次独立 `recall`。

### 需要区分的潜在问题

理论上，非法过滤表达式也可能返回空结果并带失败状态。当前 repository 会先检查状态。本次没有对正式集合故意发送坏表达式。

理论上，Qwen 的真实 token 可能大于 `cl100k_base` 估算。128 的安全边距是缓冲，不是证明。本次没有拿到服务端的精确用量。

## Chapter 14 — Knowledge Summary & Review

需要记住的主线：

- 模型这次看见的消息，就是它的全部记忆。
- 原始历史、摘要和向量索引是三种数据。后两者都可以从原始历史重建，但不能反过来保证恢复原文。
- 截断按位置或预算丢掉上下文。完整轮次比消息条数更安全。
- 增量摘要用 `summarizedTurns` 避免重复压缩，但摘要器会增补。
- 检索的分数、会话过滤、去重和 token 预算依次生效。任何一步都可能让一条相关记忆到不了模型面前。
- Upsert 的身份是主键。UUID 和固定实验 ID 的重复运行结果不同。
- SDK 的失败可能在状态码里，索引列表的字段名要以安装版本为准。

复习问题：

1. 为什么第二次独立调用不知道第一次的代号？如果服务商提供了会话 ID，模型权重是否因此改变？
2. 删掉 `MemoryManager` 里的摘要步骤后，早期代号还会通过哪条路径进入上下文？
3. 为什么 `slice(-1)` 可能比“保留最近 200 token”更危险？
4. 如果摘要后删除原始 JSON，本次 Blue-Panda-728 的哪一类错误将无法纠正？
5. `summarizedTurns` 为什么不能大于实际轮数？它为什么也不能在摘要模型失败时提前增加？
6. 英文查询的第一名不是 Milvus，为什么最终回答仍然可以是 Milvus？
7. `other-session` 返回 0 条，证明的是过滤还是相似度阈值？
8. 为什么 hybrid 的独立召回有 6 条，诊断里的 `retrievedMemories` 却是 0？
9. 近期消息和检索结果文本完全相同时，去掉检索结果保护的是什么？
10. 模型调用失败之前就把用户消息写入历史，会造成什么样的下一轮？
11. 文件写入成功但 Milvus 失败时，哪一份数据应该作为恢复来源？
12. 把 `FileHistory` 换成另一个 `ChatHistory` 实现，`buildContext` 的哪一部分不需要改？
13. 为什么 Hello 是 1 个 token，而“我正在学习人工智能”的 token 数比字符数更多？这能推出 Qwen 的真实计费吗？
14. 如果用户先说自己使用 JavaScript，后来说主要使用 TypeScript，只按余弦分数选择会遇到什么问题？
15. 数据从 6 条变成 600 万条时，FLAT、整轮保存和每次请求都摘要，分别会先遇到什么限制？

下一步可以做的实验：为同一事实的两个时间版本设计检索；把工具调用链当成不可拆开的一轮；给超预算的检索结果保存一个短文本版本，再比较召回质量。

## Appendix — Project Validation Record

验证日期：2026-12-06。

| 验证项目 | 状态 | 说明 |
| --- | --- | --- |
| Dependency Installation | PASS | `pnpm install` 后依赖可解析 |
| Type Checking | PASS | 最终 `pnpm check` 通过 |
| Unit Tests | PASS | 4 项 `node:test` 通过 |
| Build | PASS | `pnpm build` 生成 `dist` |
| Compiled Truncation | PASS | `node dist/examples/04-truncation.js` 得到 396、87、86 |
| Compiled Retrieval | PASS | 数据库问题的前三名分数与 tsx 运行一致 |
| Compiled CLI | PASS | `/history` 显示 4 条，退出码 0 |
| Milvus Health | PASS | 健康检查 `OK`，镜像 v3.0.7 |
| Chat API | PASS | 无状态、历史、摘要、检索和 CLI 均得到回答 |
| Embedding API | PASS | 种子、检索和 hybrid 写入成功 |
| Stateless Experiment | PASS | 无历史回答不知道；有历史回答 Blue-Panda-728 |
| In-memory History | PASS | 6 条消息，第二轮复述学习内容 |
| File Persistence | PASS | 从 0 条恢复到 2 条，最终文件 4 条 |
| Truncation | PASS | 三种输出符合预算和轮次规则 |
| Incremental Summary | PASS | 水位线 5 然后 7，原始消息保留 14 条 |
| Seed And Upsert | PASS | 重复写入后 count 仍是 5 |
| Semantic Retrieval | PASS | 四组问题均返回 3 条，分数降序 |
| Session Filter | PASS | `other-session` 返回 0 条 |
| Hybrid Assembly | PASS | 摘要生效；检索结果因预算没有注入 |
| Delete Visibility | PASS | `delete_cnt` 为 1；同进程下一次搜索仍可见；新进程 count 为 0 |
| CLI EOF | PASS | 修复后管道退出码为 0 |
| Server Token Usage | NOT RUN | 没有读取供应商返回的精确 token 用量 |
| Bad Filter Expression | NOT RUN | 没有向正式集合发送非法表达式 |
| Wrong Vector Dimension | NOT RUN | 本地守卫存在，没有故意写入错误维度 |
| Concurrent File Writers | NOT RUN | 没有启动两个进程同时写同一会话 |
| Automatic Reindex After Failure | NOT RUN | 没有模拟归档失败后的补偿任务 |

发现并修改的问题：

| 问题 | 原因 | 修改 |
| --- | --- | --- |
| 项目不能按课程命令运行 | 没有 `tsconfig.json` 和实验脚本 | 增加严格 NodeNext 配置和 `package.json` scripts |
| 摘要实验空跑 | 示例文件为空 | 恢复 `05-summarization.ts` |
| 索引判断不可靠 | SDK 字段是 `indexes`，空索引状态是 `IndexNotExist` | 修正初始化逻辑，并核对已有维度 |
| 历史 JSON 不能通过类型检查 | `StoredMessage` 的必填字段和 `toDict()` 不一致 | 按 human、ai、system 重建消息 |
| 删除刚写入的数据不可靠 | 删除没有使用和搜索相同的 Strong | 删除改为 Strong，并核对 `delete_cnt` |
| 管道输入崩溃 | readline 关闭后继续提问 | 把 `ERR_USE_AFTER_CLOSE` 当作结束 |

尚未解决、也不打算在这个学习项目里伪装成已解决的行为：摘要器会增补事实；同进程删除后的立即搜索可能看到旧行；默认预算下，长回答使 hybrid 的检索结果进不了提示词。
