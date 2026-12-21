"""官方 BGE 中文本地编码：CLS 池化、L2 归一化，检索时加查询前缀。"""
from pathlib import Path
import threading

import numpy as np

from config import (EMBED_BATCH_SIZE, EMBED_MAX_LENGTH, EMBED_MODEL_DIR,
                    EMBED_MODEL_NAME, EMBED_QUERY_PREFIX)

_session = None
_tokenizer = None
_load_lock = threading.Lock()


def _load():
    """只在首次使用时加载，运行时不联网下载模型。"""
    global _session, _tokenizer
    with _load_lock:
        if _session is None:
            directory = Path(EMBED_MODEL_DIR)
            if not (directory / "model.onnx").is_file():
                raise FileNotFoundError(
                    f"缺少 BGE 模型：{directory}。请先运行 python setup_bge.py，"
                    "然后运行 python ingest.py 建立新索引。")
            import onnxruntime as ort
            from tokenizers import Tokenizer

            print(f"正在加载向量模型 {EMBED_MODEL_NAME}...", flush=True)
            tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
            tokenizer.enable_truncation(max_length=EMBED_MAX_LENGTH)
            tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
            session = ort.InferenceSession(str(directory / "model.onnx"),
                                           providers=["CPUExecutionProvider"])
            _tokenizer, _session = tokenizer, session
            print("BGE 模型加载完成。", flush=True)
    return _session, _tokenizer


def encode(texts):
    """编码文档/普通文本，返回 [N, 512] float32 单位向量。"""
    texts = list(texts)
    if not texts:
        return np.empty((0, 512), dtype=np.float32)
    if not all(isinstance(text, str) for text in texts):
        raise TypeError("BGE 输入必须是字符串列表")
    session, tokenizer = _load()
    batches = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        encoded = tokenizer.encode_batch(texts[start:start + EMBED_BATCH_SIZE])
        feed = {"input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
                "attention_mask": np.asarray([item.attention_mask for item in encoded], dtype=np.int64),
                "token_type_ids": np.asarray([item.type_ids for item in encoded], dtype=np.int64)}
        vectors = np.asarray(session.run(None, feed)[0], dtype=np.float32)[:, 0, :]
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        batches.append(vectors)
    return np.concatenate(batches, axis=0)


def encode_queries(texts):
    """短问题检索加官方中文指令；知识库段落不加。"""
    texts = list(texts)
    if not all(isinstance(text, str) for text in texts):
        raise TypeError("BGE 查询必须是字符串列表")
    return encode([EMBED_QUERY_PREFIX + text for text in texts])
