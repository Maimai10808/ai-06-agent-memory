import {
  mkdir,
  readFile,
  writeFile,
  rename,
} from "node:fs/promises";

import { join } from "node:path";

import { randomUUID } from "node:crypto";

import {
  AIMessage,
  HumanMessage,
  SystemMessage,
} from "@langchain/core/messages";

import type {
  BaseMessage,
} from "@langchain/core/messages";

import { z } from "zod";

import { env } from "../../config/env.js";

import {
  validateSessionId,
} from "../../utils/messages.js";

import type {
  ChatHistory,
} from "../memory.types.js";

function readStoredContent(
  content: string | unknown[],
): string {
  if (typeof content === "string") {
    return content;
  }

  return content
    .map((block) => {
      if (typeof block === "string") {
        return block;
      }

      if (
        typeof block === "object" &&
        block !== null &&
        "text" in block &&
        typeof block.text === "string"
      ) {
        return block.text;
      }

      return JSON.stringify(block);
    })
    .join("\n");
}

const storedMessagesSchema = z.array(
  z.object({
    type: z.string(),

    data: z.object({
      content: z.union([
        z.string(),
        z.array(z.unknown()),
      ]),
    }).passthrough(),
  }),
);

export class FileHistory implements ChatHistory {
  private readonly filePath: string;

  private readonly directory: string;

  constructor(
    sessionId: string,
    directory = env.MEMORY_HISTORY_DIR,
  ) {
    validateSessionId(sessionId);

    this.directory = directory;

    this.filePath = join(
      directory,
      `${sessionId}.history.json`,
    );
  }

  async getMessages(): Promise<BaseMessage[]> {
    let content: string;

    try {
      content = await readFile(
        this.filePath,
        "utf-8",
      );
    } catch (error: unknown) {
      if (
        error instanceof Error &&
        "code" in error &&
        error.code === "ENOENT"
      ) {
        return [];
      }

      throw error;
    }

    const parsed: unknown = JSON.parse(content);

    const validated =
      storedMessagesSchema.parse(parsed);

    /**
     * toDict() 保存的是普通 JSON。
     * StoredMessage 还要求 role、name、tool_call_id 这些字段，
     * 文本消息的 kwargs 里常常没有它们。
     * 这里按 type 重建 Human / AI / System，避免把不完整对象断言成 SDK 类型。
     */
    return validated.map((message) => {
      const content = readStoredContent(message.data.content);

      switch (message.type) {
        case "human":
          return new HumanMessage(content);
        case "ai":
          return new AIMessage(content);
        case "system":
          return new SystemMessage(content);
        default:
          throw new Error(
            `当前项目不能恢复消息类型：${message.type}`,
          );
      }
    });
  }

  private async save(
    messages: BaseMessage[],
  ): Promise<void> {
    await mkdir(this.directory, {
      recursive: true,
    });

    const storedMessages = messages.map(
      (message) => message.toDict(),
    );

    /**
     * 先写入临时文件，再 rename。
     *
     * 避免直接覆盖原文件时，
     * 因进程异常退出而留下半个 JSON 文件。
     */
    const tempPath =
      `${this.filePath}.${randomUUID()}.tmp`;

    await writeFile(
      tempPath,
      JSON.stringify(storedMessages, null, 2),
      "utf-8",
    );

    await rename(tempPath, this.filePath);
  }

  async addMessage(
    message: BaseMessage,
  ): Promise<void> {
    await this.addMessages([message]);
  }

  async addMessages(
    messages: BaseMessage[],
  ): Promise<void> {
    const existing = await this.getMessages();

    await this.save([
      ...existing,
      ...messages,
    ]);
  }

  async clear(): Promise<void> {
    await this.save([]);
  }
}
