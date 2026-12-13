import {
  HumanMessage,
  AIMessage,
} from "@langchain/core/messages";

import {
  TruncationMemory,
} from "../memory/strategies/truncation.memory.js";

import {
  countMessagesTokens,
} from "../utils/tokenizer.js";

import {
  formatConversation,
} from "../utils/messages.js";

async function main(): Promise<void> {
  const messages = [
    new HumanMessage("我正在学习 TypeScript。"),

    new AIMessage("TypeScript 提供静态类型系统。"),

    new HumanMessage("我正在研究向量数据库。"),

    new AIMessage("Milvus 是一种向量数据库。"),

    new HumanMessage("我已经学习了 RAG。"),

    new AIMessage("RAG 将检索与生成结合起来。"),

    new HumanMessage("我现在正在学习 Memory。"),

    new AIMessage("Memory 用于管理历史上下文。"),

    new HumanMessage("下一步我想学习 MCP。"),

    new AIMessage("MCP 是一种连接模型与外部能力的协议。"),
  ];

  console.log("原始消息：");

  console.log(formatConversation(messages));

  console.log(
    "原始 Token 估算：",
    countMessagesTokens(messages),
  );

  const byCount =
    TruncationMemory.byMessageCount(
      messages,
      4,
    );

  console.log("\n按消息数量截断：");

  console.log(formatConversation(byCount));

  const byTokens =
    await TruncationMemory.byTokenCount(
      messages,
      150,
    );

  console.log("\n按 Token 数量截断：");

  console.log(formatConversation(byTokens));

  console.log(
    "Token 估算：",
    countMessagesTokens(byTokens),
  );

  const byTurns =
    TruncationMemory.byCompleteTurns(
      messages,
      150,
    );

  console.log("\n按完整轮次截断：");

  console.log(formatConversation(byTurns));

  console.log(
    "Token 估算：",
    countMessagesTokens(byTurns),
  );
}

main().catch((error: unknown) => {
  console.error(error);

  process.exitCode = 1;
});
