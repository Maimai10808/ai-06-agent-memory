import { MilvusClient } from "@zilliz/milvus2-sdk-node";

import { env } from "../config/env.js";

let client: MilvusClient | undefined;

interface MilvusStatus {
  error_code?: string | number;

  code?: number;

  reason?: string;
}

/**
 * 部分 SDK 方法失败时不抛异常，而是把错误放在 status 里。
 * 空结果数组因此不能直接理解成“没有数据”。
 */
export function assertMilvusSuccess(
  status: MilvusStatus,
  operation: string,
): void {
  const errorCode = status.error_code;

  const failed =
    (
      errorCode !== undefined &&
      errorCode !== "Success" &&
      errorCode !== 0 &&
      errorCode !== "0"
    ) ||
    (
      status.code !== undefined &&
      status.code !== 0
    );

  if (failed) {
    throw new Error(
      `${operation} 失败：${status.reason ?? "未知错误"}`,
    );
  }
}

export function getMilvusClient(): MilvusClient {
  client ??= new MilvusClient({
    address: env.MILVUS_ADDRESS,
  });

  return client;
}

export async function connectMilvus(): Promise<MilvusClient> {
  const milvus = getMilvusClient();

  await milvus.connectPromise;

  return milvus;
}

export async function disconnectMilvus(): Promise<void> {
  if (!client) {
    return;
  }

  try {
    await client.closeConnection();
  } finally {
    client = undefined;
  }
}

export async function runWithMilvus<T>(
  task: () => Promise<T>,
): Promise<T> {
  try {
    await connectMilvus();

    return await task();
  } finally {
    await disconnectMilvus();
  }
}
