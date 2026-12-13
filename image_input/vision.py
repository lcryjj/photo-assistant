"""调用视觉模型描述可见场景；与像素直方图计算分离。"""

import os

from openai import OpenAI

from config import API_KEY, BASE_URL, PROVIDER
from .reader import image_data_url


def describe_image(path: str, question: str, client=None) -> str:
    """仅描述图中可见事实，不把视觉推断当成测光读数。"""
    if client is None:
        if PROVIDER == "ollama":
            model = os.environ.get("OLLAMA_VISION_MODEL", "")
            if not model:
                raise RuntimeError("请设置 OLLAMA_VISION_MODEL 为支持图片输入的模型。")
        else:
            if not API_KEY:
                raise RuntimeError("视觉分析需要 DEEPSEEK_API_KEY。")
            model = os.environ.get("DEEPSEEK_VISION_MODEL", "deepseek-flash")
        client = OpenAI(api_key=API_KEY or "ollama", base_url=BASE_URL)
    else:
        model = os.environ.get("DEEPSEEK_VISION_MODEL", "deepseek-flash")

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content":
             "你是摄影现场观察员。只报告图中可见的主体、光源方向、阴影、反射、"
             "构图结构和潜在问题。"
             "不要编造相机参数、精确照度、照片以外的场景或已经完成的修图。"},
            {"role": "user", "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": image_data_url(path),
                                                      "detail": "high"}},
            ]},
        ],
    )
    return response.choices[0].message.content or ""
