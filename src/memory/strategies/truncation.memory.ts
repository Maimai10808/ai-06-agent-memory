import {
  trimMessages,
} from "@langchain/core/messages";

import type {
  BaseMessage,
} from "@langchain/core/messages";

import {
  countMessagesTokens,
} from "../../utils/tokenizer.js";

import {
  groupConversationTurns,
  flattenTurns,
} from "../../utils/messages.js";

export class TruncationMemory {
  /**
   * 最简单的截断方式。
   *
   * 只适合不需要保证完整轮次的演示。
   */
  static byMessageCount(
    messages: BaseMessage[],
    maxMessages: number,
  ): BaseMessage[] {
    if (
      !Number.isInteger(maxMessages) ||
      maxMessages < 0
    ) {
      throw new Error("maxMessages 必须是非负整数");
    }

    if (maxMessages === 0) {
      return [];
    }

    return messages.slice(-maxMessages);
  }

  /**
   * 使用 LangChain 的 trimMessages API。
   */
  static async byTokenCount(
    messages: BaseMessage[],
    maxTokens: number,
  ): Promise<BaseMessage[]> {
    if (maxTokens <= 0) {
      return [];
    }

    return await trimMessages(messages, {
      maxTokens,

      tokenCounter: countMessagesTokens,

      strategy: "last",

      startOn: "human",

      allowPartial: false,
    });
  }

  /**
   * 按完整对话轮次截断。
   *
   * 保留最近的连续历史，避免只保留某轮
   * AIMessage，却丢失对应的 HumanMessage。
   */
  static byCompleteTurns(
    messages: BaseMessage[],
    maxTokens: number,
  ): BaseMessage[] {
    const turns = groupConversationTurns(messages);

    const selected: typeof turns = [];

    let usedTokens = 0;

    for (let i = turns.length - 1; i >= 0; i--) {
      const turn = turns[i];

      if (!turn) {
        break;
      }

      const tokens = countMessagesTokens([
        turn.human,
        turn.assistant,
      ]);

      if (usedTokens + tokens > maxTokens) {
        break;
      }

      selected.unshift(turn);

      usedTokens += tokens;
    }

    return flattenTurns(selected);
  }
}
