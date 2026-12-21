"""官方模型真实推理及端到端中文检索；未下载模型时跳过。"""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from config import EMBED_MODEL_DIR, EMBED_QUERY_PREFIX
from light_embed import encode, encode_queries


@unittest.skipUnless((Path(EMBED_MODEL_DIR) / "model.onnx").is_file(),
                     "先运行 python setup_bge.py 下载模型")
class BGEEmbeddingTests(unittest.TestCase):
    def test_unit_vectors_and_batch_padding(self):
        texts = ["如何通过快门增加曝光？", "摄影" * 600]
        vectors = encode(texts)
        self.assertEqual(vectors.shape, (2, 512))
        self.assertTrue(np.isfinite(vectors).all())
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        np.testing.assert_allclose(vectors[0], encode(texts[:1])[0], atol=1e-5)
        self.assertEqual(encode([]).shape, (0, 512))

    def test_query_instruction(self):
        query = "照片欠曝时如何调整快门？"
        np.testing.assert_allclose(encode_queries([query]),
                                   encode([EMBED_QUERY_PREFIX + query]), atol=1e-6)

    def test_chroma_retrieval_and_stale_document_sync(self):
        import kb
        import chromadb
        client = chromadb.EphemeralClient()
        agent = "bge_semantic_test"
        docs = ["光圈和 ISO 保持不变，快门从 1/1000 秒放慢到 1/500 秒，增加一档曝光。",
                "日系调色降低对比度与饱和度，适度提亮阴影，保留柔和色彩。",
                "人像构图要注意人物眼神方向、背景干扰与画面留白。"]
        with patch.object(kb, "_client", client):
            try:
                kb.add_docs(agent, docs, ["曝光.md", "后期.md", "构图.md"])
                for question, expected in [
                    ("欠曝要怎么用快门补光？", "曝光.md"),
                    ("怎么做清淡柔和的日系色调？", "后期.md"),
                ]:
                    found, metas = kb.retrieve(agent, question, top_k=1)
                    self.assertTrue(found)
                    self.assertEqual(metas[0]["source"], expected)
                kb.add_docs(agent, docs[:1], ["曝光.md"])
                self.assertEqual(kb.get_collection(agent).count(), 1)
            finally:
                client.delete_collection(agent)


if __name__ == "__main__":
    unittest.main()
