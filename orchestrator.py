"""编排器：拍摄项目先策划，单项问题按领域路由。

支持两种路由模式（由 config.ROUTE_MODE 决定）：
- function_calling：DeepSeek API，用 tools 做路由
- prompt：Ollama 等本地模型，用提示词输出 agent 列表做路由
"""
import json
import re

from agents import client, ask_agent, AGENT_PROMPTS, AGENTS
from config import CHAT_MODEL, ROUTE_MODE

ORCHESTRATOR_PROMPT = """你是「摄影创作助手」的总调度员（Orchestrator）。

你的职责：
1. 理解用户的摄影需求，判断问题属于哪个专业领域。
2. 完整拍摄项目先输出整体方案，等待现场图和成片后再推进后续阶段。
3. 让后续专家沿用前面确定的 S 编号镜头、场地、设备和限制。

可用的专家子 Agent（每个都有自己的专属知识库）：
- exposure_control（曝光辅助助手）：只根据 Z30 直出 JPEG 给下一张拍摄参数，不修现有照片
- shooting_plan_design：拍摄流程策划、构图思路与场景执行
- post_processing_guide：修图思路、参数调整与后期处理

路由原则：
- 涉及 Z30 曝光操作知识或现场重拍参数 → exposure_control；具体数值由程序分析照片后计算
- 涉及流程 / 构图 / 机位 / 脚本 → shooting_plan_design
- 涉及修图 / 调色 / 后期 → post_processing_guide
- 综合拍摄任务（如写真成片、电商主图）→ 先由策划专家处理

约束：
- 只调用真正相关的子 Agent，不要过度调用。
- 不把未确认的器材、时间或平台规范写成事实。能给初版时标明假设和待确认项。
- 后期没有原片时只做交付预案，不假装已检查或修好了照片。"""


def _tool(name: str, description: str):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string",
                                 "description": "针对该领域的用户问题"}
                },
                "required": ["question"],
            },
        },
    }


TOOLS = [
    _tool("exposure_control", "Z30 曝光辅助：直出 JPEG 的下一张拍摄设置与机身操作知识"),
    _tool("shooting_plan_design", "拍摄流程策划、构图思路与场景执行方案"),
    _tool("post_processing_guide", "修图思路、参数调整与后期处理方案"),
]


def route_function_calling(user_input: str, history: list):
    """函数调用路由（DeepSeek）。返回 [(agent_id, question), ...]"""
    messages = [{"role": "system", "content": ORCHESTRATOR_PROMPT}] + history
    messages += [{"role": "user", "content": user_input}]
    resp = client.chat.completions.create(
        model=CHAT_MODEL, messages=messages, tools=TOOLS,
    )
    calls = resp.choices[0].message.tool_calls or []
    tasks = []
    valid = set(AGENT_PROMPTS)
    for call in calls:
        name = call.function.name
        if name not in valid:
            continue
        try:
            q = json.loads(call.function.arguments)["question"]
        except Exception:
            q = user_input
        tasks.append((name, q))
    return tasks


def route_prompt(user_input: str, history: list):
    """提示词路由（Ollama 等本地模型）。返回 [(agent_id, question), ...]"""
    prompt = (
        "请判断用户问题需要哪些专家处理，只从下列 3 个中选择，"
        "用 JSON 数组输出 agent 名（不要任何其他文字），"
        '例如：["shooting_plan_design", "exposure_control"]。\n'
        "可选：exposure_control（曝光控制）、shooting_plan_design（拍摄方案）、"
        "post_processing_guide（后期）。\n"
        f"当前用户问题：{user_input}"
    )
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": ORCHESTRATOR_PROMPT},
            *history[-6:],
            {"role": "user", "content": prompt},
        ],
    )
    text = resp.choices[0].message.content or ""
    try:
        m = re.search(r"\[.*\]", text, re.S)
        names = json.loads(m.group(0)) if m else []
    except Exception:
        names = []
    valid = set(AGENT_PROMPTS.keys())
    return [(n, user_input) for n in names if isinstance(n, str) and n in valid]


# 先确定画面，再按现场照片控制曝光，最后处理成片。
AGENT_ORDER = [
    "shooting_plan_design",      # 1. 拍摄方案：先定主题、场景、构图、流程
    "exposure_control",          # 2. Z30 重拍曝光：现场图与 EXIF 的确定性调整
    "post_processing_guide",     # 3. 后期：根据原片实际修图
]


def is_project_request(user_input: str) -> bool:
    """识别需要进入拍摄策划对话的任务。"""
    deliverable = re.search(
        r"成片|写真|主图|组照|拍一张|拍摄一张|拍一组|拍摄一组|拍一套|拍一瓶|完整拍摄|拍摄方案|"
        r"拍摄计划|拍摄脚本|电商拍摄", user_input
    )
    action = re.search(r"拍|策划|规划|设计|制作|出|做一", user_input)
    subject_shoot = re.search(r"(?:想|要|准备|打算|计划)?\s*拍(?:摄)?[^，。？?]{0,20}"
                              r"(?:人像|人物|照片|风景|产品|静物|空间|房间)", user_input)
    return bool((deliverable and action) or subject_shoot)


def requested_photo_count(user_input: str) -> int | None:
    """只解析明确写出的交付张数，避免猜测。"""
    match = re.search(r"(?:出|交付|要|需要|得到)?\s*(\d{1,2})\s*张(?:成片|照片|图片|图)?", user_input)
    return int(match.group(1)) if match else None


def needs_brief(user_input: str) -> bool:
    """主题型短需求先澄清，避免凭空展开完整脚本。"""
    if requested_photo_count(user_input):
        return False
    if re.search(r"主图|电商|白底|详细|完整方案|拍摄脚本|拍摄流程", user_input):
        return False
    return len(user_input) <= 60 and bool(re.search(r"人像|写真|照片|一组|一张", user_input))


def plan_project(user_input: str, history: list) -> str:
    """项目第一阶段只生成整体方案，等待现场图。"""
    if needs_brief(user_input):
        return ask_agent("shooting_plan_design", user_input,
                         history=history[-6:], max_tokens=250, use_kb=False)
    answer = ask_agent("shooting_plan_design", user_input, history=history[-6:])
    count = requested_photo_count(user_input)
    found = len(set(re.findall(r"\bS\d{2}\b", answer)))
    if count and found != count:
        answer = ask_agent(
            "shooting_plan_design",
            f"{user_input}\n请修订：交付 {count} 张照片，逐条列出恰好 {count} 个 S 编号。",
            history=history[-6:],
            context=f"上一版只有 {found} 个不同的 S 编号：\n{answer}",
        )
    return answer


def direct_answer(user_input: str, history: list):
    """未被路由到子 Agent 时，编排器直接回答。"""
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": ORCHESTRATOR_PROMPT}]
                 + history + [{"role": "user", "content": user_input}],
    )
    return resp.choices[0].message.content


def orchestrate(user_input: str, history: list):
    """项目先策划；单项问题按领域路由。"""
    if is_project_request(user_input):
        return plan_project(user_input, history)
    if ROUTE_MODE == "function_calling":
        tasks = route_function_calling(user_input, history)
    else:
        tasks = route_prompt(user_input, history)

    # 未被路由到任何子 Agent 时，直接回答
    if not tasks:
        return direct_answer(user_input, history)

    # 按摄影流程顺序排序（后一个 Agent 能看到前一个的结论）
    selected = {name: q for name, q in tasks}
    ordered = [(name, selected[name]) for name in AGENT_ORDER if name in selected]
    ordered += [(name, q) for name, q in tasks if name not in {n for n, _ in ordered}]

    # 串行接力：每个专家都收到原始目标与前面已经确定的内容。
    expert_results = []
    chain = ""
    for name, q in ordered:
        print(f"  [串行] -> {name}")
        context = f"项目原始需求：{user_input}\n\n{chain}" if chain else None
        answer = ask_agent(name, q, history=history[-6:], context=context)
        expert_results.append(f"## {AGENTS[name].NAME}\n{answer}")
        chain += f"\n\n【{name}】\n{answer}"
    return "\n\n".join(expert_results)
