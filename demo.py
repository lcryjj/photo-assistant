# -*- coding: utf-8 -*-
"""演示脚本：展示纯检索模式的真实输出效果。运行：python demo.py"""
from search import search, AGENTS

questions = [
    "帮我规划一组夜景人像拍摄",
    "室内拍人像怎么布光",
    "怎么调出胶片感",
]

for q in questions:
    print("=" * 62)
    print(f"【提问】{q}")
    print("=" * 62)
    hits = search(q)
    for i, (dist, agent_id, source, doc) in enumerate(hits[:3], 1):
        print(f"\n—— 第{i}条匹配 · [{AGENTS[agent_id]}] 来源《{source}》——")
        print(doc.strip())
        print()
    print()
