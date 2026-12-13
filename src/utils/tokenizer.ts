import { getEncoding } from "js-tiktoken";

import type {
  BaseMessage,
} from "@langchain/core/messages";

const encoder = getEncoding("cl100k_base");

/**
 * 当前使用 OpenAI 的 cl100k_base 编码器。
 *
 * 对 Qwen 等其他模型而言，这只是近似估算，
 * 并非服务端真实的 Token 数量。
 */
export function countTextTokens(
  text: string,
): number {
  return encoder.encode(text).length;
}

export function countMessageTokens(
  message: BaseMessage,
): number {
  /**
   * 序列化整个消息，而不是只计算 content，
   * 以便将角色、附加字段等纳入估算。
   *
   * 额外增加少量协议开销。
   */
  return (
    countTextTokens(
      JSON.stringify(message.toDict()),
    ) + 4
  );
}

export function countMessagesTokens(
  messages: BaseMessage[],
): number {
  return messages.reduce(
    (total, message) =>
      total + countMessageTokens(message),
    0,
  );
}

/**
 * 将文本限制在指定的近似 Token 预算内。
 */
export function truncateTextByTokens(
  text: string,
  maxTokens: number,
): string {
  if (maxTokens <= 0) {
    return "";
  }

  const tokens = encoder.encode(text);

  if (tokens.length <= maxTokens) {
    return text;
  }

  return encoder.decode(
    tokens.slice(0, maxTokens),
  );
}
