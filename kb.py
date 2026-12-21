"""知识库层：向量化 + 入库 + 检索。

每个子 Agent 使用独立的 Chroma collection，实现物理隔离。
向量化使用本地 BGE 中文模型；模型与 chromadb 均在检索/入库时懒加载。
"""
import hashlib

from config import (KB_PATH, MAX_DISTANCE, TOP_K, EMBED_MODEL_NAME,
                    EMBED_MODEL_REVISION, EMBED_QUERY_PREFIX, EMBED_MAX_LENGTH)
from light_embed import encode, encode_queries

_client = None


def _get_client():
    """懒加载 chromadb 客户端（首次使用才导入）。"""
    global _client
    if _client is None:
        import chromadb
        _client = chromadb.PersistentClient(path=KB_PATH)
    return _client


def get_collection(agent_id: str):
    """每个子 Agent 一个独立 collection，物理隔离。"""
    metadata = {"embedding_model": EMBED_MODEL_NAME,
                "embedding_revision": EMBED_MODEL_REVISION,
                "embedding_recipe": f"cls-l2-{EMBED_MAX_LENGTH}-{EMBED_QUERY_PREFIX}",
                "hnsw:space": "l2"}
    collection = _get_client().get_or_create_collection(agent_id, metadata=metadata)
    if any((collection.metadata or {}).get(key) != value
           for key, value in metadata.items()):
        raise ValueError("向量库模型或编码配置不匹配；请使用新的 KB_PATH 并重新入库。")
    return collection


def add_docs(agent_id: str, docs: list[str], sources: list[str] | None = None):
    """同步一个专家的全部文档；可重复运行，也会清除已删除的旧块。"""
    collection = get_collection(agent_id)
    sources = sources or [""] * len(docs)
    if len(docs) != len(sources):
        raise ValueError("docs 和 sources 的长度必须一致")
    positions = {}
    ids = []
    for source in sources:
        position = positions.get(source, 0)
        positions[source] = position + 1
        key = f"{agent_id}\0{source}\0{position}"
        ids.append(hashlib.sha256(key.encode("utf-8")).hexdigest())
    metadatas = [{"source": (sources[i] if sources else "")} for i in range(len(docs))]
    if docs:
        embeddings = encode(docs).tolist()
        collection.upsert(ids=ids, documents=docs, embeddings=embeddings,
                          metadatas=metadatas)
    old_ids = collection.get(include=[])["ids"]
    stale_ids = list(set(old_ids) - set(ids))
    if stale_ids:
        collection.delete(ids=stale_ids)
    print(f"[{agent_id}] 同步 {len(docs)} 块，清除旧块 {len(stale_ids)} 个")


def retrieve(agent_id: str, query: str, top_k: int = TOP_K):
    """在线检索：问题向量化 → 相似度检索 top-k。"""
    collection = get_collection(agent_id)
    if not collection.count():
        return [], []
    q_embed = encode_queries([query]).tolist()
    result = collection.query(query_embeddings=q_embed,
                              n_results=min(top_k, collection.count()))
    matches = [
        (doc, meta) for doc, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ) if distance <= MAX_DISTANCE
    ]
    docs = [doc for doc, _ in matches]
    metas = [meta for _, meta in matches]
    return docs, metas
