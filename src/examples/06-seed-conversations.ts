import {
  runWithMilvus,
} from "../infrastructure/milvus.js";

import {
  initializeConversationCollection,
} from "../memory/vector/conversation.schema.js";

import {
  retrievalMemory,
} from "../memory/strategies/retrieval.memory.js";

import type {
  ConversationMemory,
} from "../memory/memory.types.js";

const SESSION_ID = "learning-demo";

const conversations: ConversationMemory[] = [
  {
    id: "learning-demo-001",

    session_id: SESSION_ID,

    content:
      "用户：我的主要编程语言是 TypeScript。\n" +
      "助手：TypeScript 适合开发类型安全的应用。",

    round: 1,

    timestamp: "2026-01-01T10:00:00.000Z",
  },

  {
    id: "learning-demo-002",

    session_id: SESSION_ID,

    content:
      "用户：我已经使用 Docker 部署了 Milvus。\n" +
      "助手：Milvus 可以用于向量语义检索。",

    round: 2,

    timestamp: "2026-01-02T10:00:00.000Z",
  },

  {
    id: "learning-demo-003",

    session_id: SESSION_ID,

    content:
      "用户：我完成了电子书 RAG 实验。\n" +
      "助手：这个实验涉及 Loader、Splitter、Embedding 和 Retrieval。",

    round: 3,

    timestamp: "2026-01-03T10:00:00.000Z",
  },

  {
    id: "learning-demo-004",

    session_id: SESSION_ID,

    content:
      "用户：我喜欢通过阅读完整源码理解技术原理。\n" +
      "助手：源码驱动式学习有助于建立完整的技术认知。",

    round: 4,

    timestamp: "2026-01-04T10:00:00.000Z",
  },

  {
    id: "learning-demo-005",

    session_id: SESSION_ID,

    content:
      "用户：我下一阶段准备学习 MCP。\n" +
      "助手：MCP 可以用于连接模型和外部工具及资源。",

    round: 5,

    timestamp: "2026-01-05T10:00:00.000Z",
  },
];

async function main(): Promise<void> {
  await runWithMilvus(async () => {
    await initializeConversationCollection();

    await retrievalMemory.rememberMany(
      conversations,
    );

    console.log(
      `已提交 ${conversations.length} 条历史记忆`,
    );
  });
}

main().catch((error: unknown) => {
  console.error(error);

  process.exitCode = 1;
});
