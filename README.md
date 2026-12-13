# 对话记忆与语义检索

[Engineering Lab](https://github.com/Maimai10808/engineering-lab) · AI-06 · `ai-06-agent-memory`

[学习指南](docs/LEARNING_GUIDE.md) · [核心知识总结](docs/AIAgentMemory核心知识总结.md) · [记忆管理器](src/memory/memory.manager.ts)

```sh
pnpm install --frozen-lockfile
pnpm run check
pnpm test
```

从 [无状态对话](src/examples/01-stateless.ts) 和 [内存历史](src/examples/02-in-memory.ts) 开始，再比较消息截断、摘要、向量召回与混合策略。模型实验按 [.env.example](.env.example) 在本地填写凭据，向量实验还需要独立的 Milvus 集合。文件记忆留在本地 `data/`。
