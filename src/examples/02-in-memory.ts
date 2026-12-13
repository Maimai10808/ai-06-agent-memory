import {
  HumanMessage,
  SystemMessage,
} from "@langchain/core/messages";

import {
  getChatModel,
} from "../infrastructure/ai.js";

import {
  InMemoryHistory,
} from "../memory/history/in-memory.history.js";

import {
  getMessageText,
} from "../utils/messages.js";

async function main(): Promise<void> {
  const history = new InMemoryHistory();

  const model = getChatModel();

  const system = new SystemMessage(
    "你是一名技术学习助手。",
  );

  const questions = [
    "我正在学习 TypeScript 和 Milvus。",
    "我刚才说我正在学习什么？",
    "你建议我下一步学习什么？",
  ];

  for (const question of questions) {
    const human = new HumanMessage(question);

    const response = await model.invoke([
      system,

      ...(await history.getMessages()),

      human,
    ]);

    await history.addMessages([
      human,
      response,
    ]);

    console.log("用户：", question);

    console.log(
      "助手：",
      getMessageText(response),
    );

    console.log();
  }

  const messages = await history.getMessages();

  console.log(
    `共保存 ${messages.length} 条消息`,
  );
}

main().catch((error: unknown) => {
  console.error(error);

  process.exitCode = 1;
});
