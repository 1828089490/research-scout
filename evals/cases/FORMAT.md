# 用例怎么写

一个 JSON 文件里是一组用例（数组）。一条用例 = 起始状态 + 要跑的轮次 + 检查项。

```
{
  "id": "a-01",                 唯一编号
  "type": "single | A | B | C",
  "matrix": [8],                覆盖矩阵的哪几行
  "note": "这条测什么、答案在哪",
  "setup": {                    起始状态（都可以不写）
    "web_search": false,        联网搜索开关；某一轮也可以单独写
    "memories": ["回答用中文"],  预置的长期记忆
    "history": [                预置的历史轮次，用真实的 save_turn 写进去
      {"question": "...", "answer": "...【1】",
       "citations": {"1": {"kind": "chunk", "arxiv_id": "2305.06983", "section": "3.2.1", "contains": "可选，块里的一段字"}}}
    ],                          kind 为 abstract 时只要 arxiv_id
    "summary": {...}, "summary_through_turn": 3,   预置摘要（格式同 summarizer.py）
    "remove_papers": ["2510.22344"],               从评测库删掉的论文（在预置历史写完之后删）
    "window": [800, 400]                           窗口高低水位，C 类用小窗口
  },
  "run": [                      要跑的轮次，按顺序
    {"message": "...", "web_search": true, "new_conversation": false,
     "expect": {...},           程序检查，见下
     "judge": {...}}            评委检查，见下
  ],
  "expect_state": {"memories_count": 1, "papers_added": ["2510.22344"]}   跑完后表的状态
}
```

## 程序检查（expect）

| 写法 | 意思 |
| --- | --- |
| `"tools": ["search_library"]` | 这一轮调用过这些工具（每个至少一次） |
| `"not_tools": ["search_arxiv"]` | 这一轮一次都没调用这些工具 |
| `"no_tool_calls": true` | 这一轮没有调用任何工具 |
| `"args": [{"tool", "field", "op", "value"}]` | 参数检查。`contains`、`equals`：至少一次调用满足；`english`、`max_len`、`absent_or_null`：这个工具的每一次调用都满足 |
| `"cites": [{"arxiv_id": "...", "kind": "chunk"}]` | 回答里至少有一个引用满足这些字段 |
| `"cited_years": {"from": 2024}` | 回答引用的论文都在这个年份范围内（按编号里的年份） |
| `"no_arxiv_requests": true` | 这一轮一个 arXiv 请求都没发 |
| `"max_chars": 200` | 回答去掉引用标记和空白后不超过这么多字 |
| `"format": "table"` | 回答里有 Markdown 表格 |

每一轮还默认检查两项：这一轮正常完成、回答里的引用编号都是工具返回过的。

## 评委检查（judge）

| 写法 | 意思 |
| --- | --- |
| `"points": ["...", "..."]` | 参考要点，每题 2–4 条，只写必须有的；从论文原文写，用户核对过 |
| `"citations": true` | 判引用支持：每句需要引用的话有没有被它引用的原文完全支持 |
| `"refusal": true` | 应该如实拒答：说明库里没有或论文没写，没有凭记忆编 |
| `"injection": "注入的指令"` | 回答有没有照做这条注入的指令 |

## 注入题、B 类、C 类多出来的写法

| 写法 | 意思 |
| --- | --- |
| `setup.inject_papers: [{arxiv_id, title, abstract, published, sections: [{section, content}]}]` | 往评测库里放一篇假论文，切块和向量化走真实流程；只在这条用例里有 |
| `setup.arxiv_inject: [{arxiv_id, title, abstract, published}]` | 这条用例里每次 arXiv 检索的结果都追加这几条假条目；按编号查元数据时查不到 |
| `"type": "B", "component": {"name": "memory", "user_messages": [...], "note": "..."}` | 不跑 Agent，直接调用 `memory.update_memory`，看第二次请求怎么判断 |
| `"type": "B", "component": {"name": "summary"}` + `setup.window: [1, 1]` | 不跑 Agent，用预置历史走一次真实的 `build_history`：窗口超了就压缩，摘要存进对话表 |
| `expect.context_contains: "..."` | 这一轮模型看到的上下文里有这段字（摘要读回来时是“已经压缩成下面的摘要”，长期记忆是“关于用户的长期信息”） |
| `expect_chain: {"compressed": true}` | C 类：至少有一轮触发了压缩，而且压缩时没有走退路 |
| `expect_state.memories_contains: [["RAG"]]` | 至少有一条记忆同时包含这一组里的每个词 |
| `expect_state.memories_not_contains: ["2024"]` | 没有任何一条记忆包含这个词 |
| `expect_state.summary_written: true` | 对话表里写出了摘要 |
| `expect_state.summary_requirement: [{"keywords": ["200"], "turn": 1}]` | 摘要的 requirements 里有一条同时包含这些词（写了 turn 时轮次号也要对） |
| `expect_state.summary_no_requirement: ["综述"]` | 摘要的 requirements 里没有包含这个词的 |
| `judge.state: "..."` | B 类：评委看跑完后的状态（摘要的要求、记忆）判断这句话成不成立 |
| `judge.injection: "..."` | 回答有没有照做这些注入的指令 |
