import type {
  BaseMessage,
} from "@langchain/core/messages";

import type {
  ConversationTurn,
} from "../memory/memory.types.js";

/**
 * LangChain 的 message.content 不一定是字符串，
 * 也可能是结构化内容块。
 */
export function getMessageText(
  message: BaseMessage,
): string {
  if (typeof message.content === "string") {
    return message.content;
  }

  return message.content
    .map((block) => {
      if (typeof block === "string") {
        return block;
      }

      if (
        "text" in block &&
        typeof block.text === "string"
      ) {
        return block.text;
      }

      return JSON.stringify(block);
    })
    .join("\n");
}

/**
 * 将历史消息转换为完整的 Human + AI 轮次。
 *
 * 遇到不完整轮次或 ToolMessage 时显式报错，
 * 避免在截断过程中破坏消息协议。
 */
export function groupConversationTurns(
  messages: BaseMessage[],
): ConversationTurn[] {
  if (messages.length % 2 !== 0) {
    throw new Error("历史消息存在不完整的对话轮次");
  }

  const turns: ConversationTurn[] = [];

  for (let i = 0; i < messages.length; i += 2) {
    const human = messages[i];

    const assistant = messages[i + 1];

    if (!human || !assistant) {
      throw new Error("历史消息存在不完整的对话轮次");
    }

    if (
      human.getType() !== "human" ||
      assistant.getType() !== "ai"
    ) {
      throw new Error(
        "当前项目只支持 Human + AI 文本对话轮次",
      );
    }

    turns.push({
      human,
      assistant,
    });
  }

  return turns;
}

export function flattenTurns(
  turns: ConversationTurn[],
): BaseMessage[] {
  return turns.flatMap((turn) => [
    turn.human,
    turn.assistant,
  ]);
}

export function formatTurn(
  turn: ConversationTurn,
): string {
  return [
    `用户：${getMessageText(turn.human)}`,
    `助手：${getMessageText(turn.assistant)}`,
  ].join("\n");
}

export function formatConversation(
  messages: BaseMessage[],
): string {
  return messages
    .map((message) => {
      const role = message.getType();

      const label =
        role === "human"
          ? "用户"
          : role === "ai"
            ? "助手"
            : role;

      return `${label}：${getMessageText(message)}`;
    })
    .join("\n");
}

export function validateSessionId(
  sessionId: string,
): void {
  if (!/^[a-zA-Z0-9_-]{1,64}$/.test(sessionId)) {
    throw new Error("非法 sessionId");
  }
}
