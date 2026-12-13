import {
  DataType,
  ErrorCode,
  IndexType,
  MetricType,
} from "@zilliz/milvus2-sdk-node";

import type { MilvusClient } from "@zilliz/milvus2-sdk-node";

import { env } from "../../config/env.js";

import {
  assertMilvusSuccess,
  getMilvusClient,
} from "../../infrastructure/milvus.js";

export const COLLECTION_NAME =
  env.MILVUS_COLLECTION;

export const VECTOR_FIELD = "vector";

export const INDEX_NAME =
  "conversation_vector_index";

export const CONVERSATION_OUTPUT_FIELDS = [
  "id",
  "session_id",
  "content",
  "round",
  "timestamp",
];

/**
 * 当前 SDK 的 listIndexes 返回 indexes，不是 index_names。
 * 集合还没有索引时，状态是 IndexNotExist，表示可以继续创建。
 */
async function listIndexNames(
  client: MilvusClient,
): Promise<string[]> {
  try {
    const listed = await client.listIndexes({
      collection_name: COLLECTION_NAME,
    });

    if (listed.status.error_code === ErrorCode.IndexNotExist) {
      return [];
    }

    assertMilvusSuccess(listed.status, "查询 Index");

    return listed.indexes;
  } catch (error: unknown) {
    if (
      error instanceof Error &&
      /IndexNotExist/i.test(error.message)
    ) {
      return [];
    }

    throw error;
  }
}

async function assertExistingDimension(
  client: MilvusClient,
): Promise<void> {
  const described = await client.describeCollection({
    collection_name: COLLECTION_NAME,
  });

  assertMilvusSuccess(
    described.status,
    "检查 Collection Schema",
  );

  const vectorField = described.schema.fields.find(
    (field) => field.name === VECTOR_FIELD,
  );
  const actualDim = Number(vectorField?.dim);

  if (!vectorField || actualDim !== env.VECTOR_DIM) {
    throw new Error(
      `Collection "${COLLECTION_NAME}" 的向量维度是 ${String(vectorField?.dim)}，当前配置是 ${env.VECTOR_DIM}。请更换集合名，不要删除其他项目的集合。`,
    );
  }
}

export async function initializeConversationCollection(): Promise<void> {
  const client = getMilvusClient();

  const exists = await client.hasCollection({
    collection_name: COLLECTION_NAME,
  });

  assertMilvusSuccess(exists.status, "检查 Collection");

  if (!exists.value) {
    const created = await client.createCollection({
      collection_name: COLLECTION_NAME,

      fields: [
        {
          name: "id",
          data_type: DataType.VarChar,
          max_length: 100,
          is_primary_key: true,
          autoID: false,
        },

        {
          name: "session_id",
          data_type: DataType.VarChar,
          max_length: 64,
        },

        {
          name: "content",
          data_type: DataType.VarChar,
          max_length: 32768,
        },

        {
          name: "round",
          data_type: DataType.Int32,
        },

        {
          name: "timestamp",
          data_type: DataType.VarChar,
          max_length: 64,
        },

        {
          name: VECTOR_FIELD,
          data_type: DataType.FloatVector,
          dim: env.VECTOR_DIM,
        },
      ],
    });

    assertMilvusSuccess(created, "创建 Collection");

    console.log("已创建 Memory Collection");
  } else {
    await assertExistingDimension(client);
  }

  const indexNames = await listIndexNames(client);

  if (!indexNames.includes(INDEX_NAME)) {
    const status = await client.createIndex({
      collection_name: COLLECTION_NAME,

      field_name: VECTOR_FIELD,

      index_name: INDEX_NAME,

      index_type: IndexType.FLAT,

      metric_type: MetricType.COSINE,
    });

    assertMilvusSuccess(status, "创建向量索引");

    console.log("已创建 Memory Vector Index");
  }

  const loaded = await client.loadCollectionSync({
    collection_name: COLLECTION_NAME,
  });

  assertMilvusSuccess(loaded, "加载 Collection");
}
