import {
  ChatOpenAI,
  OpenAIEmbeddings,
} from "@langchain/openai";

import {
  env,
  requireApiKey,
} from "../config/env.js";

let chatModel: ChatOpenAI | undefined;

let embeddings: OpenAIEmbeddings | undefined;

/**
 * 延迟创建 Chat Model。
 * 不需要调用模型的实验不会要求 API Key。
 */
export function getChatModel(): ChatOpenAI {
  chatModel ??= new ChatOpenAI({
    apiKey: requireApiKey(),

    model: env.MODEL_NAME,

    temperature: 0,

    maxTokens: 512,

    configuration: {
      baseURL: env.OPENAI_BASE_URL,
    },
  });

  return chatModel;
}

export function getEmbeddings(): OpenAIEmbeddings {
  embeddings ??= new OpenAIEmbeddings({
    apiKey: requireApiKey(),

    model: env.EMBEDDINGS_MODEL_NAME,

    dimensions: env.VECTOR_DIM,

    batchSize: 10,

    configuration: {
      baseURL: env.OPENAI_BASE_URL,
    },
  });

  return embeddings;
}

function validateVector(vector: number[]): void {
  if (vector.length !== env.VECTOR_DIM) {
    throw new Error(
      `向量维度错误：预期 ${env.VECTOR_DIM}，实际 ${vector.length}`,
    );
  }

  if (!vector.every(Number.isFinite)) {
    throw new Error("向量包含非法数值");
  }
}

export async function embedQuery(
  query: string,
): Promise<number[]> {
  if (!query.trim()) {
    throw new Error("查询内容不能为空");
  }

  const vector = await getEmbeddings().embedQuery(query);

  validateVector(vector);

  return vector;
}

export async function embedDocuments(
  documents: string[],
): Promise<number[][]> {
  if (documents.length === 0) {
    return [];
  }

  const vectors =
    await getEmbeddings().embedDocuments(documents);

  if (vectors.length !== documents.length) {
    throw new Error("Embedding 返回数量与输入数量不一致");
  }

  vectors.forEach(validateVector);

  return vectors;
}
