"""结合原片视觉描述与像素统计生成基础修图配方。"""

import json
import re

from agents import client
from config import CHAT_MODEL
from histogram import analyze_histogram, summarize_histogram
from image_input.vision import describe_image
from .editor import EditRecipe


def suggest_recipe(path: str, goal: str) -> tuple[EditRecipe, str]:
    """返回可执行的全局调整配方与视觉观察；不声称完成局部精修。"""
    observation = describe_image(path, f"描述这张待修照片的可见问题与色彩，目标风格：{goal}")
    histogram = summarize_histogram(analyze_histogram(path))
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content":
             "你是照片基础调色师。根据图像观察和真实像素直方图，为目标风格输出 JSON 对象，"
             "只含 exposure_ev、contrast、saturation、warmth 四个数字字段。"
             "exposure_ev 范围 -2～2，contrast 和 saturation 范围 0.5～1.5，warmth 范围 -0.3～0.3。"
             "谨慎调整；不要把全局调色说成磨皮、抠图、去灰尘或局部修复。不要输出其他文字。"},
            {"role": "user", "content":
             f"目标：{goal}\n图像观察：{observation}\n像素统计：{histogram}"},
        ],
    )
    raw = response.choices[0].message.content or ""
    match = re.search(r"\{.*?\}", raw, re.S)
    if not match:
        raise ValueError(f"模型未返回可用的修图配方：{raw[:200]}")
    data = json.loads(match.group(0))
    recipe = EditRecipe(**{key: float(data[key]) for key in
                           ("exposure_ev", "contrast", "saturation", "warmth")})
    recipe.validate()
    return recipe, observation
