import "dotenv/config";
import { z } from "zod";

const envSchema = z.object({
  OPENAI_API_KEY: z.string().optional(),

  OPENAI_BASE_URL: z
    .string()
    .url()
    .default(
      "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ),

  MODEL_NAME: z.string().default("qwen-plus"),

  EMBEDDINGS_MODEL_NAME: z
    .string()
    .default("text-embedding-v3"),

  VECTOR_DIM: z.coerce
    .number()
    .int()
    .positive()
    .default(1024),

  MILVUS_ADDRESS: z
    .string()
    .default("localhost:19530"),

  MILVUS_COLLECTION: z
    .string()
    .default("agent_memory_conversations"),

  MEMORY_HISTORY_DIR: z.string().default("./data"),

  MEMORY_CONTEXT_TOKENS: z.coerce
    .number()
    .int()
    .positive()
    .default(2000),

  MEMORY_RECENT_TOKENS: z.coerce
    .number()
    .int()
    .positive()
    .default(600),

  MEMORY_SUMMARY_TOKENS: z.coerce
    .number()
    .int()
    .positive()
    .default(500),

  MEMORY_RETRIEVAL_TOKENS: z.coerce
    .number()
    .int()
    .positive()
    .default(500),

  MEMORY_TOP_K: z.coerce
    .number()
    .int()
    .min(1)
    .max(100)
    .default(3),

  MEMORY_MIN_SCORE: z.coerce
    .number()
    .min(-1)
    .max(1)
    .default(0.3),
});

export const env = envSchema.parse(process.env);

export function requireApiKey(): string {
  if (!env.OPENAI_API_KEY?.trim()) {
    throw new Error("缺少 OPENAI_API_KEY");
  }

  return env.OPENAI_API_KEY;
}
