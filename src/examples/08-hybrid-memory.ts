import {
  runWithMilvus,
} from "../infrastructure/milvus.js";

import {
  FileHistory,
} from "../memory/history/file.history.js";

import {
  MemoryManager,
} from "../memory/memory.manager.js";

import {
  initializeConversationCollection,
} from "../memory/vector/conversation.schema.js";

async function main(): Promise<void> {
  await runWithMilvus(async () => {
    await initializeConversationCollection();

    const sessionId = "hybrid-learning-demo";

    const history = new FileHistory(sessionId);

    const manager = new MemoryManager(
      sessionId,
      history,
      true,
    );

    const questions = [
      "我正在学习 TypeScript 和 AI Agent。",

      "我已经完成了 Milvus 和电子书 RAG 实验。",

      "我希望通过完整源码理解技术原理。",

      "我下一步准备学习 MCP。",

      "我之前学习过哪些技术？",

      "你能总结我的学习方式和下一步目标吗？",
    ];

    for (const question of questions) {
      const result = await manager.chat(question);

      console.log("\n用户：", question);

      console.log("助手：", result.answer);

      console.log("\nMemory Context：");

      console.log({
        estimatedTokens:
          result.context.estimatedTokens,

        recentMessages:
          result.context.recentMessageCount,

        summary:
          result.context.summary,

        retrievedMemories:
          result.context.retrievedMemories.length,

        memoryArchived:
          result.memoryArchived,
      });

      console.log("-".repeat(60));
    }
  });
}

main().catch((error: unknown) => {
  console.error(error);

  process.exitCode = 1;
});
