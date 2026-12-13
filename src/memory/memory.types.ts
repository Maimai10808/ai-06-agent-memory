import type {
  BaseMessage,
} from "@langchain/core/messages";

/**
 * 历史消息存储接口。
 *
 * Memory Manager 不关心消息究竟存储在
 * 内存、文件还是数据库中。
 */
export interface ChatHistory {
  getMessages(): Promise<BaseMessage[]>;

  addMessage(message: BaseMessage): Promise<void>;

  addMessages(messages: BaseMessage[]): Promise<void>;

  clear(): Promise<void>;
}

/**
 * 一轮完整的文本对话。
 *
 * 当前学习项目只处理 Human + AI 文本轮次，
 * 暂不实现包含 ToolMessage 的复杂 Agent 轮次。
 */
export interface ConversationTurn {
  human: BaseMessage;

  assistant: BaseMessage;
}

/**
 * 增量式摘要状态。
 *
 * summarizedTurns 表示已有多少轮原始对话
 * 被包含在当前摘要中。
 */
export interface SummaryState {
  summary: string;

  summarizedTurns: number;

  updatedAt: string;
}

export interface ConversationMemory {
  id: string;

  session_id: string;

  content: string;

  round: number;

  timestamp: string;
}

export interface ConversationEntity
  extends ConversationMemory {
  vector: number[];
}

export interface RetrievedMemory
  extends ConversationMemory {
  score: number;
}

export interface MemoryContext {
  messages: BaseMessage[];

  summary: string;

  retrievedMemories: RetrievedMemory[];

  recentMessageCount: number;

  estimatedTokens: number;
}

export interface ChatResult {
  answer: string;

  context: MemoryContext;

  memoryArchived: boolean;
}
