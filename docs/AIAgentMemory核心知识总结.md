AI Agent Memory：核心知识总结

这一课实际上解决了 AI Agent 开发中一个非常基础、但又非常重要的问题：

如何让一个本身不具备跨请求记忆能力的大语言模型，表现得像一个拥有持续记忆能力的智能系统？

Memory 不仅仅是保存聊天记录，它更重要的作用是决定：在下一次调用大模型时，应该让大模型知道什么。

⸻

一、Memory 的本质是什么？

1. LLM 本身是无状态的（Stateless）

假设我们直接调用大模型两次。

第一次：

await model.invoke([
  new HumanMessage("我是一名前端工程师"),
]);

第二次：

await model.invoke([
  new HumanMessage("我的职业是什么？"),
]);

如果第二次调用没有携带历史信息，那么大模型无法从第一次调用中知道你的职业。

两次独立的推理请求之间，不会自动形成记忆。

Request 1
    ↓
   LLM
    ↓
Response 1
------------------- 请求边界 -------------------
Request 2
    ↓
   LLM
    ↓
Response 2

当然，一些模型服务提供了会话 ID、历史记录管理等功能，但那是服务层提供的状态管理能力，不代表模型本身在每次推理之后自动更新了自己的知识。

2. Memory 如何解决这个问题？

由应用程序负责保存历史消息，并在下一次调用时重新提供相关信息。

const messages: BaseMessage[] = [];
messages.push(
  new HumanMessage("我是一名前端工程师"),
);
const response1 = await model.invoke(messages);
messages.push(response1);
messages.push(
  new HumanMessage("我的职业是什么？"),
);
const response2 = await model.invoke(messages);

此时，第二次调用大模型实际收到的是：

HumanMessage: 我是一名前端工程师
AIMessage: 很高兴认识你！
HumanMessage: 我的职业是什么？

因此，大模型能够回答你的问题。

它并不是真的回忆起了上一次调用，而是重新阅读了上一次调用的相关信息。

这是理解整个 Memory 系统最重要的出发点。

⸻

二、Memory 的五大作用

作用	英文	说明
多轮对话	Multi-turn Conversation	理解之前的对话内容
上下文连续性	Context Continuity	理解“它”“刚才那个”“继续”等表达
任务状态维护	Task State Management	知道任务已经执行到哪个阶段
个性化	Personalisation	记住用户偏好、习惯和相关事实
历史知识复用	Historical Knowledge Reuse	从过去的对话和经验中获取有价值的信息

特别是在 AI Agent 中，Memory 不只是记录用户和 AI 之间的对话，还可以包含：

信息类型	示例
用户消息	HumanMessage
模型回复	AIMessage
系统指令	SystemMessage
工具执行结果	ToolMessage
任务进度	已完成哪些步骤
历史决策	为什么选择某个技术方案
用户偏好	默认使用 TypeScript
历史经验	某种实现曾经出现过什么错误
环境状态	当前项目依赖哪些外部服务

例如，你正在使用一个 Coding Agent 完成项目开发。

它需要知道已经阅读了哪些文件、修改了哪些代码、执行了哪些命令、测试为什么失败，以及接下来需要做什么。

这些信息需要由 Agent 的消息历史、任务状态或其他持久化机制共同维护。

⸻

三、理解 Memory 的四个维度

原课程主要从存储层和管理策略两个维度介绍 Memory。

为了建立更加完整的技术认知，我们可以从四个维度理解它。

维度	核心问题	常见方式
生命周期	记忆需要保留多久？	短期记忆、长期记忆
存储介质	记忆保存在哪里？	RAM、文件、Redis、数据库
信息类型	记忆保存的是什么？	对话、事实、经验、行为规则
管理策略	哪些记忆应该提供给模型？	截断、总结、检索

这四个维度相互关联，但不能混为一谈。

例如，Milvus 是一种存储和检索基础设施，而检索（Retrieval）才是一种 Memory 管理策略。

⸻

四、Memory 的生命周期：短期记忆与长期记忆

4.1 Short-term Memory（短期记忆）

短期记忆主要负责维护当前会话或者当前任务的上下文。

例如：

用户：帮我创建一个 Next.js 项目。
AI：已经创建完成。
用户：再帮我安装 Tailwind CSS。
AI：已经安装完成。
用户：现在帮我创建一个登录页面。

AI 需要知道当前正在操作哪个项目，以及之前完成了哪些任务。

短期记忆通常包含当前对话、最近的消息、工具调用记录和当前任务状态。

常见实现：

const history = new InMemoryChatMessageHistory();

也可以直接使用：

const messages: BaseMessage[] = [];

特点

属性	说明
主要作用	维护当前会话或任务
访问频率	高
数据范围	通常是当前会话
常见存储	内存、Redis、数据库、Checkpoint
是否必须持久化	不一定

⸻

4.2 Long-term Memory（长期记忆）

长期记忆主要负责跨会话、跨任务的信息保留和复用。

例如，今天你告诉 AI：

我主要使用 TypeScript 开发项目。

一个月之后，你开启了新的会话：

帮我实现一个 RAG 项目。

系统可以从长期记忆中提取你的技术偏好，并默认使用 TypeScript。

常见存储方式：

存储方式	主要用途
JSON File	简单的本地持久化
SQLite	本地结构化数据存储
PostgreSQL	用户资料、历史会话、结构化记忆
Redis	高速状态访问，可配置持久化
Milvus	历史记忆的语义检索

一个需要纠正的概念

原课程将内存存储称为短期记忆，将文件持久化称为长期记忆。

这种理解并不完全准确。

短期记忆和长期记忆的本质区别是信息的使用范围与生命周期，而不是存储介质。

例如：

* 将当前会话的消息持久化到 PostgreSQL，它仍然可以属于短期记忆。
* 将跨会话的用户偏好加载到 RAM 中使用，它仍然属于长期记忆。

持久化（Persistence）和长期记忆（Long-term Memory）是两个不同的概念。

⸻

五、Memory 的存储层

Memory Storage 解决的是：

信息应该保存在哪里，以及如何读取和恢复？

Memory Storage
    │
    ├── In-Memory
    ├── File System
    ├── Redis
    ├── SQL Database
    ├── NoSQL Database
    └── Vector Database

存储方式对比

存储方式	持久化	语义检索	访问速度	适用场景
Array	否	否	极快	最小学习 Demo
InMemoryChatMessageHistory	否	否	极快	单进程对话实验
JSON File	是	默认不支持	较快	本地应用
Redis	可配置	取决于配置	极快	会话状态、缓存
PostgreSQL	是	可通过扩展支持	快	用户资料、完整聊天记录
Milvus	是	是	快	大规模语义记忆检索

LangChain 中的 ChatMessageHistory 主要就是对消息历史存储行为的一种抽象。

await history.addMessage(message);
await history.getMessages();
await history.clear();

它让上层应用不必过度关注消息究竟保存在哪里。

Application
     ↓
ChatMessageHistory
     ↓
Storage Implementation
     │
     ├── Memory
     ├── File
     └── Database

这实际上也是软件工程中的一个典型思想：将业务逻辑与底层存储实现解耦。

⸻

六、为什么必须管理 Memory？

因为 LLM 的 Context Window（上下文窗口）是有限的。

假设一个聊天应用不断保存消息：

messages.push(userMessage);
messages.push(aiMessage);

随着时间推移：

对话轮数	假设累计 Token 数量
10	2,000
100	20,000
500	100,000
1,000	200,000
10,000	2,000,000

以上数字仅用于说明增长趋势。

如果每次都把所有历史消息发送给大模型，就会产生多个问题。

问题	原因
Context Overflow	超出模型上下文容量
High Cost	重复发送大量历史 Token
High Latency	模型需要处理更多输入
Information Noise	大量无关信息干扰当前任务
Lost in the Middle	重要信息可能被淹没在长上下文中
Reduced Efficiency	大量计算用于处理当前不需要的信息

即使未来模型支持千万级 Token 的上下文窗口，Memory 管理仍然有价值。

因为能够容纳所有信息，不代表有必要处理所有信息。

⸻

七、Memory 管理的三大核心策略

这是本节课最重要的知识。

Memory Management
        │
        ├── Truncation
        │      截断
        │
        ├── Summarisation
        │      总结
        │
        └── Retrieval
               检索

三种策略分别从不同角度解决上下文容量有限的问题。

⸻

7.1 Truncation（截断）

核心思想

只保留最近的一部分消息。

原始消息：
M1 M2 M3 M4 M5 M6 M7 M8 M9 M10
截断之后：
                  M7 M8 M9 M10

方式一：按消息数量截断

const recentMessages = messages.slice(-4);

这种方式也可以称为 Sliding Window（滑动窗口）。

第一轮：
[M1 M2 M3 M4]
第二轮：
   [M2 M3 M4 M5]
第三轮：
      [M3 M4 M5 M6]

优点是实现非常简单，但每条消息的长度可能不同，因此无法准确控制上下文消耗。

方式二：按 Token 数量截断

const trimmedMessages = await trimMessages(messages, {
  maxTokens: 1000,
  tokenCounter: countTokens,
  strategy: "last",
  startOn: "human",
});

按照 Token Budget（Token 预算）决定能够保留多少历史消息。

Context Budget = 1000 Tokens
Message 1    300 Tokens    移除
Message 2    400 Tokens    移除
Message 3    200 Tokens    保留
Message 4    300 Tokens    保留
Message 5    400 Tokens    保留
Total        900 Tokens

实际工程中，Token 截断通常比单纯按消息数量截断更加合理。

需要注意，使用 js-tiktoken 的 cl100k_base 对 Qwen 模型进行计数，只能作为近似估算，不一定与模型服务端的实际 Token 计数一致。

此外，Agent 中的 AIMessage.tool_calls 与对应的 ToolMessage 必须保持完整的关联，不能简单地从中间截断。

截断策略的本质

用信息的时间新鲜度决定信息的保留价值。

属性	评价
实现难度	低
额外模型调用	不需要
执行速度	快
信息损失	较大
长期记忆能力	弱
适用场景	短对话、简单任务、最近上下文

⸻

7.2 Summarisation（总结）

核心思想

将大量历史消息压缩为一份摘要，同时保留最近的原始消息。

原始消息：
M1 M2 M3 M4 M5 M6 M7 M8 M9 M10
                ↓ LLM Summarisation
Summary(M1 - M8) + M9 + M10

例如，原始对话可能包含大量项目开发过程：

用户使用 Next.js App Router。
用户使用 TypeScript。
项目采用 pnpm。
项目通过 Docker 部署。
用户希望统一 API 请求层。
已经完成登录模块。
目前正在开发消息中心。

经过总结：

项目采用 Next.js App Router、TypeScript、pnpm
和 Docker。登录模块已完成，当前开发消息中心，
需要遵循统一 API 请求层规范。

大量历史信息被压缩，但核心事实仍然保留。

触发方式

方式	示例
Message Count	超过 20 条消息
Token Threshold	超过 20,000 Tokens
Context Ratio	达到上下文窗口的 80%
Manual Trigger	用户手动执行 compact
Task Boundary	一个任务阶段完成后

Rolling Summary（滚动摘要）

真正的长期对话系统不会只总结一次。

第一阶段：
M1 ... M10
     ↓
Summary 1
第二阶段：
Summary 1 + M11 ... M20
              ↓
          Summary 2
第三阶段：
Summary 2 + M21 ... M30
              ↓
          Summary 3

这就是滚动摘要。

它可以不断压缩历史上下文，使会话持续进行。

原课程代码中的一个重要问题

原课程在生成摘要后：

const summary = await summarizeHistory(messagesToSummarize);
await history.clear();

然后只保留最近的消息，并将摘要打印到终端。

但是，如果没有将摘要保存下来，也没有在下一次模型调用时重新注入摘要，那么这些历史信息实际上还是丢失了。

一个完整的总结策略应该是：

const context = [
  systemMessage,
  new HumanMessage(
    `以下是此前对话的历史摘要，仅供参考：\n${summary}`,
  ),
  ...recentMessages,
  currentUserMessage,
];
const response = await model.invoke(context);

也就是说：

生成摘要
    ↓
保存摘要
    ↓
构建下一次上下文
    ↓
模型读取摘要
    ↓
继续完成任务

此外，最好将完整聊天记录与压缩后的工作上下文分开保存，而不是直接永久删除原始记录。

总结策略的本质

用信息压缩换取更长的上下文连续性。

它是一种有损压缩（Lossy Compression）。

属性	评价
实现难度	中等
额外模型调用	通常需要
信息损失	存在
上下文连续性	较强
主要风险	摘要遗漏、错误事实、反复总结导致信息失真
适用场景	长对话、Coding Agent、复杂任务

⸻

7.3 Retrieval（检索）

核心思想

不要求模型始终知道全部历史，而是在需要时检索相关历史信息。

这就是你上一节学习的 Milvus 和 RAG 技术在 Memory 系统中的应用。

Historical Conversations
          ↓
      Embedding
          ↓
        Milvus
          ↓
       持久化存储

当用户提出新问题：

User Query
    ↓
Query Embedding
    ↓
Vector Search
    ↓
Relevant Memories
    ↓
Context Construction
    ↓
LLM
    ↓
Response

示例

假设系统保存了五条历史记忆：

ID	Memory
001	用户主要使用 TypeScript
002	用户正在学习英式英语
003	用户正在研究 Milvus
004	用户喜欢使用 pnpm
005	用户正在开发 Next.js 项目

现在用户提出：

我之前学习的向量数据库是什么？

系统将问题转换为向量，并从 Milvus 中检索相关记忆。

Query
  ↓
Embedding
  ↓
Milvus Search
  ↓
Memory 003
  ↓
用户正在研究 Milvus

然后将相关记忆交给模型。

const relevantMemories = await retrieveMemories(query);
const response = await model.invoke([
  systemMessage,
  new HumanMessage(`
    相关历史记忆：
    ${relevantMemories}
    当前问题：
    ${query}
  `),
]);

Retrieval Memory 与普通 RAG 的区别

对比维度	Document RAG	Retrieval Memory
知识来源	外部文档	历史交互
数据内容	PDF、EPUB、网页、知识库	对话、事实、偏好、经验
写入时机	文档导入时	用户交互或记忆提取时
检索目标	外部知识	历史记忆
主要目的	知识增强	记忆增强
底层技术	Embedding + Retrieval	Embedding + Retrieval

两者的底层技术高度相似。

RAG 不仅可以用于检索外部知识，也可以用于检索 AI Agent 自己积累的历史经验。

不过，向量相似度不代表事实正确性。实际系统还需要考虑用户隔离、时间顺序、记忆更新、矛盾信息以及检索阈值。

检索策略的本质

用信息与当前任务的相关性决定信息的使用价值。

属性	评价
实现难度	中等至较高
存储容量	可扩展
跨会话记忆能力	强
信息损失	取决于存储和检索质量
额外开销	Embedding、数据库检索
主要风险	检索遗漏、过时记忆、错误记忆
适用场景	长期助手、个性化 Agent、历史经验复用

⸻

八、三大 Memory 策略的本质对比

这张表值得重点记住。

对比维度	Truncation	Summarisation	Retrieval
中文	截断	总结	检索
核心思想	保留最近信息	压缩历史信息	查找相关信息
判断依据	Recency	Importance	Relevance
判断维度	时间新鲜度	信息重要性	语义相关性
是否需要 LLM	否	通常需要	检索本身不需要生成式 LLM
是否需要向量数据库	否	否	不一定，但常用
实现复杂度	低	中	中高
上下文连续性	较弱	强	取决于检索结果
长期记忆能力	弱	有限	强
信息处理方式	舍弃	压缩	选择

可以将它们抽象成三个问题：

Truncation
什么信息是最近发生的？
Summarisation
什么信息是值得保留的？
Retrieval
什么信息与当前任务有关？

也就是：

Recency + Importance + Relevance

时间新鲜度、信息重要性、语义相关性。

这三个维度构成了 Memory 管理的一套基础思维框架。

⸻

九、更加深入：Memory 的信息类型

在 AI Agent 的架构设计中，还可以借鉴认知科学对记忆的分类。

除了 Short-term Memory 和 Long-term Memory，还可以按照记忆保存的信息类型进行划分。

9.1 Working Memory（工作记忆）

当前正在处理的信息。

例如：

当前任务：修复 Next.js 构建错误
当前文件：next.config.ts
当前错误：Module not found
下一步：检查模块引用路径

主要用于维持当前任务的执行过程。

9.2 Episodic Memory（情景记忆）

记住过去发生过的具体事件。

例如：

2026-12-05：
Milvus 项目第一次启动失败，
原因是 Docker Compose 文件路径错误。

它记录的是过去发生过什么。

9.3 Semantic Memory（语义记忆）

记住相对稳定的事实、知识和偏好。

例如：

{
  "preferredLanguage": "TypeScript",
  "packageManager": "pnpm",
  "moduleSystem": "ESM",
  "framework": "Next.js"
}

它记录的是系统知道什么。

9.4 Procedural Memory（程序性记忆）

记住完成某类任务的方法、规则和工作流程。

例如，你之前建立的两份技术学习协议：

源码驱动式技术学习协议
学习项目运行验证与文档交付协议

它们规定了收到技术课程后应该如何生成源码，以及收到本地学习项目后应该如何审查、运行、修复和编写学习文档。

这种信息就可以作为 Procedural Memory 的一个例子。

四种记忆类型对比

Memory Type	中文	核心问题
Working Memory	工作记忆	我现在正在做什么？
Episodic Memory	情景记忆	过去发生过什么？
Semantic Memory	语义记忆	我知道什么？
Procedural Memory	程序性记忆	我应该怎么做？

这些是 Agent 系统的一种有用设计分类，并不是所有框架都必须采用的统一标准。

⸻

十、真实 AI Agent 如何组合 Memory 策略？

在真实的 AI 应用中，通常不需要在三种策略中只选择一种，而是将它们组合起来。

这种设计可以称为 Hybrid Memory（混合记忆）。

                 User Input
                     │
                     ▼
              Context Builder
                     │
     ┌───────────────┼────────────────┐
     │               │                │
     ▼               ▼                ▼
Recent Messages  Rolling Summary  Retrieved Memories
最近消息           历史摘要          相关长期记忆
     │               │                │
     └───────────────┼────────────────┘
                     │
                     ▼
                Token Budget
                     │
                     ▼
                    LLM
                     │
                     ▼
                  Response
                     │
                     ▼
               Memory Update

最终提供给模型的上下文可能包含：

const context = [
  systemInstructions,
  userProfile,
  conversationSummary,
  retrievedMemories,
  recentMessages,
  currentUserMessage,
];

每一部分负责不同的事情。

上下文组成	作用
System Instructions	定义模型角色和行为规则
User Profile	提供用户长期偏好
Conversation Summary	保持历史对话连续性
Retrieved Memories	补充与当前问题相关的历史信息
Recent Messages	保留最近对话的完整细节
Current User Message	当前任务

这是一种典型的参考架构，并不代表 ChatGPT、Cursor 或 Claude Code 的内部实现一定完全采用这种结构。

⸻

十一、Token Budget（Token 预算管理）

Memory 管理最终需要落实到上下文预算分配。

假设一个模型的上下文窗口为 128,000 Tokens，可以进行如下示例分配：

内容	Token 预算
System Prompt	2,000
User Profile	1,000
Conversation Summary	5,000
Retrieved Memories	10,000
Recent Messages	30,000
Tool Definitions	5,000
Tool Results	30,000
Current Input	5,000
Output Reservation	20,000
Safety Margin	20,000
Total	128,000

核心公式：

T_{\text{input}}+T_{\text{output reserve}}+T_{\text{margin}}
\leq C_{\text{context}}

其中：

* T_{\text{input}}：全部输入信息消耗的 Token。
* T_{\text{output reserve}}：为模型生成结果预留的 Token。
* T_{\text{margin}}：安全余量。
* C_{\text{context}}：模型上下文窗口容量。

这只是用于学习的预算示例，实际分配需要根据模型限制、任务类型和工具调用情况动态调整。

Memory 管理不是简单地判断历史消息是否超过某个数字，而是合理地分配整个上下文窗口的资源。

⸻

十二、Memory Management 与 Context Engineering

我认为这一课最值得你进一步理解的，就是 Memory Management 与 Context Engineering 的关系。

Memory Management

负责管理系统已经积累的信息。

Store
  ↓
Organise
  ↓
Compress
  ↓
Retrieve
  ↓
Update
  ↓
Forget

涉及记忆存储、组织、压缩、检索、更新和遗忘。

Context Engineering

负责决定模型在当前这一次推理中应该获得哪些信息。

System Instructions
        +
User Preferences
        +
Memory
        +
RAG Documents
        +
Tool Definitions
        +
Tool Results
        +
Task State
        +
Current Query
        ↓
   Context Window
        ↓
       LLM

Memory Management 是 Context Engineering 的重要组成部分。

技术	核心职责
Prompt Engineering	如何向模型表达指令
Memory Management	如何管理历史信息
RAG	如何获取相关知识
Tool Calling	如何让模型使用外部能力
State Management	如何维护任务执行状态
Context Engineering	如何组织模型当前需要的全部信息

对于复杂的 AI Agent 而言，Context Engineering 往往比单纯编写一个好的 Prompt 涉及更广泛的工程问题。

⸻

十三、核心英文技术术语

English	中文
Stateless	无状态
Stateful	有状态
Memory Management	记忆管理
Short-term Memory	短期记忆
Long-term Memory	长期记忆
Working Memory	工作记忆
Episodic Memory	情景记忆
Semantic Memory	语义记忆
Procedural Memory	程序性记忆
Chat History	聊天历史
Persistence	持久化
Context Window	上下文窗口
Context Overflow	上下文溢出
Context Engineering	上下文工程
Token Budget	Token 预算
Truncation	截断
Sliding Window	滑动窗口
Summarisation	总结
Rolling Summary	滚动摘要
Compaction	上下文压缩
Lossy Compression	有损压缩
Retrieval	检索
Semantic Search	语义检索
Recency	时间新鲜度
Relevance	相关性
Importance	重要性
Memory Consolidation	记忆整合
Hybrid Memory	混合记忆
Checkpoint	状态检查点

⸻

十四、本节课最终知识体系

AI Agent Memory
│
├── 01. Fundamental Principles
│   ├── Stateless LLM
│   ├── Context Window
│   └── Token Budget
│
├── 02. Memory Lifecycle
│   ├── Short-term Memory
│   └── Long-term Memory
│
├── 03. Memory Types
│   ├── Working Memory
│   ├── Episodic Memory
│   ├── Semantic Memory
│   └── Procedural Memory
│
├── 04. Memory Storage
│   ├── In-Memory
│   ├── File System
│   ├── Redis
│   ├── PostgreSQL
│   └── Milvus
│
├── 05. Memory Management Strategies
│   ├── Truncation
│   │   ├── Message Count
│   │   └── Token Count
│   │
│   ├── Summarisation
│   │   ├── Message Threshold
│   │   ├── Token Threshold
│   │   └── Rolling Summary
│   │
│   └── Retrieval
│       ├── Embedding
│       ├── Vector Search
│       └── Memory Injection
│
├── 06. Hybrid Memory
│   ├── Recent Messages
│   ├── Historical Summary
│   ├── Relevant Memories
│   └── User Profile
│
└── 07. Context Engineering
    ├── Context Construction
    ├── Token Allocation
    ├── Memory Selection
    └── Context Optimisation

十五、课后思考题

结合你已经学习过的 Tool Calling、Embedding、Milvus 和 RAG，可以进一步思考以下问题。

1. 如果未来 LLM 支持无限大的上下文窗口，Memory 管理是否仍然有必要？
2. 为什么保存全部历史消息，不等于拥有良好的记忆能力？
3. 为什么不能简单地使用 slice() 截断包含 Tool Calling 的消息历史？
4. 如果滚动摘要进行了 100 次，最初的信息是否可能发生严重失真？
5. 如果用户之前说自己喜欢 JavaScript，现在说自己更喜欢 TypeScript，系统应该如何处理两条相互矛盾的记忆？
6. 为什么语义相似度最高的历史记忆，不一定是当前任务最需要的记忆？
7. 哪些信息应该保存到 PostgreSQL，哪些信息应该保存到 Milvus？
8. 如果让你从零开发一个能够陪伴用户十年的 AI Agent，你会如何设计它的 Memory 系统？
9. AI Agent 是否应该主动遗忘某些信息？遗忘的判断依据是什么？
10. Memory、Knowledge、Context 和 State 四者之间的本质区别是什么？

⸻

最后的理解

如果将目前学习过的 AI Agent 技术放在一起：

技术	为 AI 扩展的能力
LLM	理解、推理与生成
Tool Calling	行动能力
Embedding	语义表示能力
Vector Database	向量存储与检索能力
RAG	外部知识获取能力
Memory	历史信息积累与复用能力
State Management	持续执行任务的能力
Context Engineering	组织与协调上述信息的能力

本次总结在原课程基础上额外引入了记忆类型、混合记忆架构、Token 预算以及 Context Engineering，并纠正了持久化与长期记忆混淆、生成摘要后未重新注入上下文等问题。具体 SDK 版本兼容性和课程源码的实际运行结果不属于本次理论总结的验证范围。

Memory 管理的最终目标，不是让 AI 记住所有事情，而是让 AI 在正确的时间，获得正确的信息，并利用这些信息完成当前任务。
