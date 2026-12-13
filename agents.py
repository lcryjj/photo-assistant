"""通用专家调用逻辑；三位专家的角色定义位于各自知识库目录。"""

from openai import OpenAI

from config import API_KEY, BASE_URL, CHAT_MODEL
from knowledge_base import (
    exposure_control,
    post_processing_guide,
    shooting_plan_design,
)

AGENTS = {
    "exposure_control": exposure_control,
    "shooting_plan_design": shooting_plan_design,
    "post_processing_guide": post_processing_guide,
}
AGENT_PROMPTS = {agent_id: module.PROMPT for agent_id, module in AGENTS.items()}

client = OpenAI(api_key=API_KEY or "not-configured", base_url=BASE_URL)


def ask_agent(agent_id: str, question: str, history: list | None = None,
              context: str | None = None, max_tokens: int | None = None,
              use_kb: bool = True):
    """检索专属资料，并把已确定的上下文交给相应专家。"""
    if use_kb:
        from kb import retrieve
        docs, metas = retrieve(agent_id, question)
    else:
        docs, metas = [], []
    if not use_kb:
        sources = ""
    elif docs:
        sources = "\n\n".join(
            f"[资料{i + 1} · 来源 {meta.get('source', '未知')}]\n{doc}"
            for i, (doc, meta) in enumerate(zip(docs, metas))
        )
    else:
        sources = "知识库没有找到足够相关的资料；请勿虚构引用。"

    user_msg = f"知识库资料：\n{sources}\n\n" if sources else ""
    if context:
        user_msg += f"前面环节已确定的结论（保持一致，避免重复）：\n{context}\n\n"
    user_msg += f"当前问题：{question}"
    messages = [{"role": "system", "content": AGENT_PROMPTS[agent_id]}]
    messages.extend(history or [])
    messages.append({"role": "user", "content": user_msg})
    options = {"max_tokens": max_tokens} if max_tokens else {}
    response = client.chat.completions.create(model=CHAT_MODEL, messages=messages,
                                              **options)
    return response.choices[0].message.content or ""
