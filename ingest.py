"""离线入库脚本：把知识库 Markdown 文档切块 → 向量化 → 存入 Chroma。

用法：python ingest.py
"""
import os

from kb import add_docs

CHUNK_SIZE = 400  # 每块约 400 字


def chunk_text(text: str, size: int = CHUNK_SIZE) -> list[str]:
    """按段落切块，超长段落按长度拆分。"""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(p) > size:
            if cur:
                chunks.append(cur.strip())
                cur = ""
            chunks.extend(p[i:i + size] for i in range(0, len(p), size))
            continue
        if len(cur) + len(p) <= size:
            cur += p + "\n"
        else:
            if cur:
                chunks.append(cur.strip())
            cur = p + "\n"
    if cur:
        chunks.append(cur.strip())
    return chunks


def ingest_agent(agent_id: str, doc_dir: str):
    docs, sources = [], []
    if not os.path.isdir(doc_dir):
        print(f"[跳过] 目录不存在：{doc_dir}")
        return
    for fname in sorted(os.listdir(doc_dir)):
        if not fname.endswith(".md"):
            continue
        path = os.path.join(doc_dir, fname)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for chunk in chunk_text(text):
            docs.append(chunk)
            sources.append(fname)
    add_docs(agent_id, docs, sources)


if __name__ == "__main__":
    base = os.path.join(os.path.dirname(__file__), "knowledge_base")
    agents = ["shooting_plan_design", "exposure_control",
              "post_processing_guide"]
    for agent_id in agents:
        ingest_agent(agent_id, os.path.join(base, agent_id))
    print("入库完成。")
