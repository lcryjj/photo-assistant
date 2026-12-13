"""轻量 embedding 模块。

用 ONNX Runtime 加载 bge 模型，配合 tokenizers 做分词，
替代 sentence_transformers + torch，大幅缩短启动时间。

bge 模型流程：BERT 前向 → 取 [CLS] token 向量 → L2 归一化。
"""
import os
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
ONNX_PATH = os.path.join(MODEL_DIR, "model_optimized.onnx")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "tokenizer.json")

_session = None
_tokenizer = None


def _load():
    """惰性加载 ONNX 会话和 tokenizer（只加载一次）。"""
    global _session, _tokenizer
    if _session is None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        print("正在加载向量模型，请稍候（约几秒）...", flush=True)
        _session = ort.InferenceSession(
            ONNX_PATH, providers=["CPUExecutionProvider"]
        )
        _tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
        print("模型加载完成。", flush=True)
    return _session, _tokenizer


def encode(texts):
    """把文本列表编码成归一化向量（numpy 数组 shape=[N, 512]）。"""
    session, tokenizer = _load()

    encodings = tokenizer.encode_batch(list(texts))
    max_len = min(max(len(e.ids) for e in encodings), 512)

    input_ids = np.zeros((len(encodings), max_len), dtype=np.int64)
    attention_mask = np.zeros((len(encodings), max_len), dtype=np.int64)
    token_type_ids = np.zeros((len(encodings), max_len), dtype=np.int64)

    for i, e in enumerate(encodings):
        n = min(len(e.ids), max_len)
        input_ids[i, :n] = e.ids[:n]
        attention_mask[i, :n] = e.attention_mask[:n]
        token_type_ids[i, :n] = e.type_ids[:n]

    # 根据 ONNX 模型的输入名动态喂数据
    feed = {}
    for inp in session.get_inputs():
        name = inp.name.lower()
        if "attention" in name:
            feed[inp.name] = attention_mask
        elif "token_type" in name or "segment" in name:
            feed[inp.name] = token_type_ids
        else:
            feed[inp.name] = input_ids

    outputs = session.run(None, feed)
    # 取第一个输出，CLS token（第 0 个位置）向量
    cls = np.asarray(outputs[0], dtype=np.float32)[:, 0, :]
    # L2 归一化
    norms = np.linalg.norm(cls, axis=1, keepdims=True)
    cls = cls / np.maximum(norms, 1e-12)
    return cls
