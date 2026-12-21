"""纯检索问答模式 —— 完全离线，无需任何 LLM / API。

直接检索 3 个知识库，返回与问题最相关的内容块，并清理 Markdown 格式，
让输出更像助手在回答，而不是直接贴文档。

用法：python search.py
"""
import re

from kb import get_collection
from config import MAX_DISTANCE
from light_embed import encode_queries

AGENTS = {
    "exposure_control": "曝光控制",
    "shooting_plan_design": "拍摄方案",
    "post_processing_guide": "后期处理",
}


def clean_markdown(text: str) -> str:
    """把 Markdown 文档片段清理成更口语化的纯文本。"""
    lines = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            continue
        # 跳过表格分隔行（如 | --- | --- |）
        if re.fullmatch(r"\|[\s\-:|]+\|", s):
            continue
        # 去掉加粗/斜体符号
        s = s.replace("**", "").replace("__", "")
        # 去掉标题 # 符号，保留标题文字
        s = re.sub(r"^#{1,6}\s*", "", s)
        # 无序列表符号 -> ·
        s = re.sub(r"^[-*+]\s+", "· ", s)
        # 表格：竖线转成分隔符
        if s.startswith("|"):
            s = s.strip("|")
            cells = [c.strip() for c in s.split("|")]
            s = " · ".join(c for c in cells if c)
        else:
            s = s.replace("|", " · ")
        # 压缩多余空格
        s = re.sub(r"[ \t]{2,}", " ", s).strip()
        if s:
            lines.append(s)
    return "\n".join(lines)


def search(question: str, top_k: int = 5):
    """跨 3 个知识库检索，返回按相似度排序的结果列表。"""
    q_embed = encode_queries([question]).tolist()
    hits = []
    for agent_id in AGENTS:
        col = get_collection(agent_id)
        if not col.count():
            continue
        r = col.query(query_embeddings=q_embed, n_results=min(top_k, col.count()))
        docs = r["documents"][0]
        metas = r["metadatas"][0]
        dists = r["distances"][0]
        for doc, meta, dist in zip(docs, metas, dists):
            if dist <= MAX_DISTANCE:
                hits.append((dist, agent_id, meta.get("source", ""), doc))
    hits.sort(key=lambda x: x[0])  # 距离越小越相关
    return hits


def main():
    print("=" * 56)
    print("摄影创作助手")
    print("围绕拍摄主题，提供方案、曝光与后期的建议。")
    print("输入「退出 / quit / exit」结束对话。")
    print("=" * 56)

    while True:
        try:
            q = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not q:
            continue
        if q.lower() in {"退出", "quit", "exit"}:
            print("再见！")
            break

        hits = search(q)
        if not hits:
            print("\n助手：知识库里没有找到足够相关的内容。可以换一种描述，或补充拍摄场景。")
            continue
        print(f"\n助手：关于「{q}」，我从知识库整理了以下内容，供你参考：\n")
        for i, (dist, agent_id, source, doc) in enumerate(hits[:5], 1):
            body = clean_markdown(doc)
            print(f"【{AGENTS[agent_id]}】")
            print(body)
            print(f"  —— 来源《{source}》\n")
        print("—— 以上内容来自内置知识库。想深入了解某个环节，可以继续追问。")


if __name__ == "__main__":
    main()
