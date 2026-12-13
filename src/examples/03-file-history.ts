import {
  HumanMessage,
  SystemMessage,
} from "@langchain/core/messages";

import {
  getChatModel,
} from "../infrastructure/ai.js";

import {
  FileHistory,
} from "../memory/history/file.history.js";

import {
  getMessageText,
} from "../utils/messages.js";

async function main(): Promise<void> {
  const history = new FileHistory(
    "file-learning-demo",
  );

  const question =
    process.argv.slice(2).join(" ") ||
    "我们之前聊过什么？";

  const messages = await history.getMessages();

  console.log(
    `从文件恢复了 ${messages.length} 条消息`,
  );

  const human = new HumanMessage(question);

  const response = await getChatModel().invoke([
    new SystemMessage(
      "你是一名技术学习助手。",
    ),

    ...messages,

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
}

main().catch((error: unknown) => {
  console.error(error);

  process.exitCode = 1;
});
