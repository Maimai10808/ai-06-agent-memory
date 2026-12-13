import {
  MetricType,
  ConsistencyLevelEnum,
} from "@zilliz/milvus2-sdk-node";

import { z } from "zod";

import {
  assertMilvusSuccess,
  getMilvusClient,
} from "../../infrastructure/milvus.js";

import {
  validateSessionId,
} from "../../utils/messages.js";

import {
  COLLECTION_NAME,
  VECTOR_FIELD,
  CONVERSATION_OUTPUT_FIELDS,
} from "./conversation.schema.js";

import type {
  ConversationEntity,
  RetrievedMemory,
} from "../memory.types.js";

const retrievedMemorySchema = z.object({
  id: z.string(),

  session_id: z.string(),

  content: z.string(),

  round: z.coerce.number().int(),

  timestamp: z.string(),

  score: z.number(),
});

function readStatus(
  result: object,
): {
  error_code?: string | number;
  code?: number;
  reason?: string;
} {
  const status =
    "status" in result &&
    typeof result.status === "object" &&
    result.status !== null
      ? result.status
      : result;

  if (typeof status !== "object" || status === null) {
    throw new Error("Milvus 响应缺少状态信息");
  }

  const record = status as {
    error_code?: string | number;
    code?: number;
    reason?: string;
  };

  return {
    ...(record.error_code !== undefined
      ? { error_code: record.error_code }
      : {}),
    ...(record.code !== undefined
      ? { code: record.code }
      : {}),
    ...(record.reason !== undefined
      ? { reason: record.reason }
      : {}),
  };
}

export class ConversationRepository {
  async saveMany(
    entities: ConversationEntity[],
  ): Promise<void> {
    if (entities.length === 0) {
      return;
    }

    for (const entity of entities) {
      validateSessionId(entity.session_id);

      if (
        Buffer.byteLength(entity.content, "utf-8") >
        32768
      ) {
        throw new Error("记忆内容超过字段长度限制");
      }
    }

    const result = await getMilvusClient().upsert({
      collection_name: COLLECTION_NAME,

      data: entities.map((entity) => ({
        ...entity,
      })),
    });

    assertMilvusSuccess(
      readStatus(result),
      "Upsert conversations",
    );
  }

  async search(
    sessionId: string,
    vector: number[],
    limit = 3,
  ): Promise<RetrievedMemory[]> {
    validateSessionId(sessionId);

    if (
      !Number.isInteger(limit) ||
      limit < 1 ||
      limit > 100
    ) {
      throw new Error("limit 必须在 1 到 100 之间");
    }

    const result = await getMilvusClient().search({
      collection_name: COLLECTION_NAME,

      anns_field: VECTOR_FIELD,

      vector,

      limit,

      metric_type: MetricType.COSINE,

      /**
       * 必须限制在当前会话范围内。
       */
      filter:
        `session_id == ${JSON.stringify(sessionId)}`,

      output_fields: CONVERSATION_OUTPUT_FIELDS,

      consistency_level:
        ConsistencyLevelEnum.Strong,
    });

    assertMilvusSuccess(
      readStatus(result),
      "Search conversations",
    );

    return z
      .array(retrievedMemorySchema)
      .parse(result.results);
  }

  async deleteBySession(
    sessionId: string,
  ): Promise<number> {
    validateSessionId(sessionId);

    const result = await getMilvusClient().delete({
      collection_name: COLLECTION_NAME,

      filter:
        `session_id == ${JSON.stringify(sessionId)}`,

      // 与 search 使用同一一致性。否则刚 Upsert 的记忆可能还不可见，删除会返回成功但删掉 0 条。
      consistency_level: "Strong",
    });

    assertMilvusSuccess(
      readStatus(result),
      "Delete conversations",
    );

    const count = Number(result.delete_cnt);

    if (!Number.isFinite(count)) {
      throw new Error("删除数量返回值无效");
    }

    return count;
  }
}

export const conversationRepository =
  new ConversationRepository();
