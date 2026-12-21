"""下载官方固定版本并导出 ONNX；导出工具只在本脚本中需要。"""
from pathlib import Path

from config import EMBED_MODEL_DIR, EMBED_MODEL_NAME, EMBED_MODEL_REVISION


def main():
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=EMBED_MODEL_NAME, revision=EMBED_MODEL_REVISION,
        local_dir=EMBED_MODEL_DIR,
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                        "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"],
    )
    destination = Path(EMBED_MODEL_DIR) / "model.onnx"
    if not destination.is_file():
        import torch
        from transformers import AutoModel

        class ExportModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = AutoModel.from_pretrained(
                    EMBED_MODEL_DIR, local_files_only=True,
                    use_safetensors=True, attn_implementation="eager").eval()

            def forward(self, input_ids, attention_mask, token_type_ids):
                return self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                                    token_type_ids=token_type_ids).last_hidden_state

        model = ExportModel().eval()
        sample = (torch.ones((1, 8), dtype=torch.long),
                  torch.ones((1, 8), dtype=torch.long),
                  torch.zeros((1, 8), dtype=torch.long))
        names = ["input_ids", "attention_mask", "token_type_ids"]
        temporary = destination.with_suffix(".partial.onnx")
        with torch.inference_mode():
            torch.onnx.export(
                model, sample, str(temporary), input_names=names,
                output_names=["last_hidden_state"], opset_version=17,
                dynamic_axes={name: {0: "batch", 1: "sequence"}
                              for name in names + ["last_hidden_state"]},
                dynamo=False, external_data=False,
            )
        # 在发布文件前验证导出结果与官方权重一致。
        import numpy as np
        import onnxruntime as ort
        session = ort.InferenceSession(str(temporary), providers=["CPUExecutionProvider"])
        feed = {name: value.numpy() for name, value in zip(names, sample)}
        actual = session.run(None, feed)[0]
        with torch.inference_mode():
            expected = model(*sample).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
        temporary.replace(destination)
    print(f"官方 BGE ONNX 已准备好：{EMBED_MODEL_DIR}")
    print("下一步：python ingest.py")


if __name__ == "__main__":
    main()
