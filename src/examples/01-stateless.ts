import {
  HumanMessage,
  SystemMessage,
} from "@langchain/core/messages";

import {
  getChatModel,
} from "../infrastructure/ai.js";

import {
  getMessageText,
} from "../utils/messages.js";

async function main(): Promise<void> {
  const model = getChatModel();

  const system = new SystemMessage(
    "只根据当前提供的消息回答，不知道就明确说明。",
  );

  const firstQuestion = new HumanMessage(
    "我的学习项目代号是 Blue-Panda-728。",
  );

  const firstResponse = await model.invoke([
    system,
    firstQuestion,
  ]);

  console.log(
    "第一次回答：",
    getMessageText(firstResponse),
  );

  const followUp = new HumanMessage(
    "我的学习项目代号是什么？",
  );

  const withoutMemory = await model.invoke([
    system,
    followUp,
  ]);

  console.log(
    "\n没有 Memory：",
    getMessageText(withoutMemory),
  );

  const withMemory = await model.invoke([
    system,
    firstQuestion,
    firstResponse,
    followUp,
  ]);

  console.log(
    "\n具有 Memory：",
    getMessageText(withMemory),
  );
}

main().catch((error: unknown) => {
  console.error(error);

  process.exitCode = 1;
});
