import { randomUUID } from "node:crypto";

import {
  HumanMessage,
  AIMessage,
  SystemMessage,
} from "@langchain/core/messages";

import {
  SummarizationMemory,
} from "../memory/strategies/summarization.memory.js";

import {
  getChatModel,
} from "../infrastructure/ai.js";

import {
  getMessageText,
} from "../utils/messages.js";

import {
  countMessagesTokens,
} from "../utils/tokenizer.js";

async function main(): Promise<void> {
  const sessionId =
    `summary-demo-${randomUUID()}`;

  const summarization =
    new SummarizationMemory(sessionId);

  const messages = [
    new HumanMessage(
      "我的主要编程语言是 TypeScript。",
    ),

    new AIMessage(
      "TypeScript 适合构建类型安全的应用。",
    ),

    new HumanMessage(
      "我已经学习了 Milvus 向量数据库。",
    ),

    new AIMessage(
      "Milvus 可以实现语义向量检索。",
    ),

    new HumanMessage(
      "我希望未来能够独立开发 AI Agent。",
    ),

    new AIMessage(
      "你可以继续学习 Memory 和 Tool Calling。",
    ),

    new HumanMessage(
      "我的学习项目代号是 Blue-Panda-728。",
    ),

    new AIMessage(
      "这个代号可以用于后续学习实验。",
    ),

    new HumanMessage(
      "我目前正在学习上下文管理。",
    ),

    new AIMessage(
      "上下文管理包括截断、总结和检索。",
    ),
  ];

  console.log(
    "原始 Token 估算：",
    countMessagesTokens(messages),
  );

  const state = await summarization.compact(
    messages,
    120,
    80,
  );

  console.log("\n第一次摘要：");

  console.log(state);

  messages.push(
    new HumanMessage(
      "我下一阶段准备学习 MCP 和多工具协作。",
    ),

    new AIMessage(
      "MCP 可以作为连接外部能力的标准化机制。",
    ),

    new HumanMessage(
      "我还计划使用 Python 学习模型评估。",
    ),

    new AIMessage(
      "Python 在模型评估和数据处理领域有丰富的生态。",
    ),
  );

  const updated = await summarization.compact(
    messages,
    120,
    80,
  );

  console.log("\n更新后的滚动摘要：");

  console.log(updated);

  const recent = messages.slice(
    updated.summarizedTurns * 2,
  );

  const response = await getChatModel().invoke([
    new SystemMessage(
      "根据历史摘要和近期消息回答，不要编造事实。",
    ),

    new HumanMessage(
      `历史摘要：\n${updated.summary}`,
    ),

    ...recent,

    new HumanMessage(
      "请总结我的技术学习路线。",
    ),
  ]);

  console.log(
    "\n基于摘要的回答：",
    getMessageText(response),
  );

  console.log(
    "\n原始历史仍然保留：",
    messages.length,
  );
}

main().catch((error: unknown) => {
  console.error(error);

  process.exitCode = 1;
});
