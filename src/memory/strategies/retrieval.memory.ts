import { randomUUID } from "node:crypto";

import { env } from "../../config/env.js";

import {
  embedDocuments,
  embedQuery,
} from "../../infrastructure/ai.js";

import {
  conversationRepository,
} from "../vector/conversation.repository.js";

import {
  formatTurn,
  validateSessionId,
} from "../../utils/messages.js";

import type {
  ConversationMemory,
  ConversationTurn,
  RetrievedMemory,
} from "../memory.types.js";

export class RetrievalMemory {
  async remember(
    sessionId: string,
    turn: ConversationTurn,
    round: number,
  ): Promise<void> {
    validateSessionId(sessionId);

    const memory: ConversationMemory = {
      id: randomUUID(),

      session_id: sessionId,

      content: formatTurn(turn),

      round,

      timestamp: new Date().toISOString(),
    };

    await this.rememberMany([memory]);
  }

  async rememberMany(
    memories: ConversationMemory[],
  ): Promise<void> {
    if (memories.length === 0) {
      return;
    }

    const vectors = await embedDocuments(
      memories.map((memory) => memory.content),
    );

    const entities = memories.map((memory, index) => {
      const vector = vectors[index];

      if (!vector) {
        throw new Error(
          `缺少第 ${index} 条记忆的向量：${memory.id}`,
        );
      }

      return {
        ...memory,
        vector,
      };
    });

    await conversationRepository.saveMany(
      entities,
    );
  }

  async recall(
    sessionId: string,
    query: string,
    topK = env.MEMORY_TOP_K,
    minScore = env.MEMORY_MIN_SCORE,
  ): Promise<RetrievedMemory[]> {
    validateSessionId(sessionId);

    const vector = await embedQuery(query);

    const results =
      await conversationRepository.search(
        sessionId,
        vector,
        topK,
      );

    /**
     * Top-K 只保证返回最相近的候选，
     * 不保证候选一定具有足够的相关性。
     */
    return results.filter(
      (memory) => memory.score >= minScore,
    );
  }
}

export const retrievalMemory =
  new RetrievalMemory();
