import {
  createInterface,
} from "node:readline/promises";

import {
  stdin,
  stdout,
} from "node:process";

import {
  runWithMilvus,
} from "./infrastructure/milvus.js";

import {
  FileHistory,
} from "./memory/history/file.history.js";

import {
  MemoryManager,
} from "./memory/memory.manager.js";

import {
  initializeConversationCollection,
} from "./memory/vector/conversation.schema.js";

import {
  validateSessionId,
} from "./utils/messages.js";

async function main(): Promise<void> {
  const sessionId =
    process.argv[2] || "personal-learning";

  validateSessionId(sessionId);

  await runWithMilvus(async () => {
    await initializeConversationCollection();

    const history = new FileHistory(sessionId);

    const manager = new MemoryManager(
      sessionId,
      history,
      true,
    );

    const readline = createInterface({
      input: stdin,

      output: stdout,
    });

    console.log("=".repeat(60));

    console.log("AI Agent Memory Assistant");

    console.log(`Session: ${sessionId}`);

    console.log("输入 /exit 退出");

    console.log("输入 /history 查看历史消息数量");

    console.log("=".repeat(60));

    try {
      while (true) {
        let input = "";

        try {
          input = (
            await readline.question("\nYou > ")
          ).trim();
        } catch (error: unknown) {
          // 管道结束或用户按下 Ctrl-D 时，readline 会关闭。
          // 这不是对话失败，应该结束循环而不是让进程报错退出。
          if (
            error instanceof Error &&
            "code" in error &&
            error.code === "ERR_USE_AFTER_CLOSE"
          ) {
            break;
          }

          throw error;
        }

        if (!input) {
          continue;
        }

        if (input === "/exit") {
          break;
        }

        if (input === "/history") {
          const messages =
            await history.getMessages();

          console.log(
            `历史消息：${messages.length} 条`,
          );

          continue;
        }

        try {
          const result = await manager.chat(input);

          console.log(
            `\nAssistant > ${result.answer}`,
          );

          console.log(
            "\n[Memory Diagnostics]",
          );

          console.log({
            estimatedTokens:
              result.context.estimatedTokens,

            recentMessages:
              result.context.recentMessageCount,

            hasSummary:
              Boolean(result.context.summary),

            retrievedMemories:
              result.context.retrievedMemories.length,

            memoryArchived:
              result.memoryArchived,
          });
        } catch (error: unknown) {
          console.error(
            "当前轮次执行失败：",
            error,
          );
        }
      }
    } finally {
      readline.close();
    }
  });
}

main().catch((error: unknown) => {
  console.error(error);

  process.exitCode = 1;
});
