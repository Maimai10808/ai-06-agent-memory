import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  AIMessage,
  HumanMessage,
} from "@langchain/core/messages";

import { TruncationMemory } from "../memory/strategies/truncation.memory.js";

import {
  countTextTokens,
} from "../utils/tokenizer.js";

import {
  groupConversationTurns,
  validateSessionId,
} from "../utils/messages.js";

describe("memory guards", () => {
  it("rejects an unsafe session id", () => {
    assert.throws(
      () => validateSessionId("bad id"),
      /sessionId/,
    );
    assert.doesNotThrow(() =>
      validateSessionId("learning-demo"),
    );
  });

  it("keeps complete turns when the budget is small", () => {
    const messages = [
      new HumanMessage("第一轮问题"),
      new AIMessage("第一轮回答"),
      new HumanMessage("第二轮问题"),
      new AIMessage("第二轮回答"),
    ];

    const kept = TruncationMemory.byCompleteTurns(
      messages,
      1,
    );

    assert.equal(kept.length, 0);
    assert.equal(
      TruncationMemory.byMessageCount(messages, 1).length,
      1,
    );
  });

  it("refuses a broken conversation when grouping turns", () => {
    assert.throws(
      () =>
        groupConversationTurns([
          new HumanMessage("只有用户消息"),
        ]),
      /不完整/,
    );
  });

  it("does not treat one character as one token", () => {
    const text = "我正在学习人工智能";

    assert.notEqual(countTextTokens(text), text.length);
    assert.ok(countTextTokens("Hello") > 0);
  });
});
