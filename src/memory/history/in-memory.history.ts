import {
  InMemoryChatMessageHistory,
} from "@langchain/core/chat_history";

import type {
  BaseMessage,
} from "@langchain/core/messages";

import type {
  ChatHistory,
} from "../memory.types.js";

export class InMemoryHistory
  implements ChatHistory
{
  private readonly history =
    new InMemoryChatMessageHistory();

  async getMessages(): Promise<BaseMessage[]> {
    const messages =
      await this.history.getMessages();

    return [...messages];
  }

  async addMessage(
    message: BaseMessage,
  ): Promise<void> {
    await this.history.addMessage(message);
  }

  async addMessages(
    messages: BaseMessage[],
  ): Promise<void> {
    await this.history.addMessages(messages);
  }

  async clear(): Promise<void> {
    await this.history.clear();
  }
}
