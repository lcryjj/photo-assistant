"""理解对话动作与目标变化；只返回受约束的意图，不执行文件操作。"""

from dataclasses import dataclass
import json

from openai import APIStatusError

from agents import client
from config import CHAT_MODEL


SYSTEM_PROMPT = """你是摄影终端助手的对话意图解析器。结合当前状态和本轮话语，输出 JSON：
{"action":"continue","goal_change":"keep","goal":""}
action 只能是：
- offer_photo：用户准备给你看照片、实物外观或现场。无需出现“照片”一词；
  看什么对象完全开放，不按题材限制。这只是展示意图，不是在索要通用拍摄建议。
- plan_shoot：用户提出准备拍摄的目标，或询问拍摄建议、方案、地点、时间。
  “想拍/准备去拍”的将来拍摄意图，不等于“发一张已拍照片给你看”。
- switch_goal：用户想换对象或方向，但尚未说明换成什么；需要简短问清新目标。
  这是换目标的请求，不等同于仅取消发图，也不能自行猜一个新题材。
- cancel_photo：用户撤回展示/发图意图，或明确表示不再给你看。只取消看图，不能自行追加拍摄建议。
- pause：用户明确暂停或放弃当前拍摄/修图任务，没有提出替代任务。
- upload_help：询问终端如何提供照片、存放位置或输入方法。
- continue：其他问题、补充条件、评价已有照片、修图或曝光操作请求，交给已有业务流程。
  已有照片的构图/曝光评价、具体快门/光圈/ISO 设置、相机功能问答、实际修图及其追问，
  均属于 continue，不因出现“建议”二字误送到 plan_shoot。
优先理解整句话的否定、转折和最后的有效意图，不能只命中“看”“拍”就判断。
判断当前动作与目标变化是两个独立步骤：改变地点不代表仍在发图，也不代表一定开始策划。
历史只用于补全省略的对象，不能覆盖本轮明确的动作。waiting_for_photo 是上轮状态，不是本轮指令。
只有本轮确有展示意图（包括承接前文的“换成另一处的照片”）才能 offer_photo。
本轮明确转为将来拍摄/索要拍摄建议时，必须 plan_shoot，终止之前的等待发图。
本轮明确要给你看现场，同时提到想拍它时，先 offer_photo；不因包含“想拍”忽略本轮展示。
先取消后提出新任务，应按最后的新任务处理；只有没有新任务时才 cancel_photo / pause。
goal_change 只能是 keep / replace / refine：
- replace：明确换了拍摄/展示对象或项目，需清除之前的照片和参数。
  展示新对象即使没有“想拍”也算换目标；新对象和旧对象明显不同必须 replace。
- refine：同一项目补充地点、设备等条件；保留已有目标的主体，不丢失前文。
- keep：目标没变，或只是取消/暂停/尚未说出替代目标。cancel_photo、pause、switch_goal 必须 keep。
replace/refine 时 goal 写简短完整的最新目标，只保留用户已给信息；keep 时 goal 为空字符串。
goal 要区分“查看已有照片”和“计划拍摄”，不可把单纯展示擅自改写为拍摄任务。
首次出现明确拍摄或展示目标使用 replace。只有“给你看看”但对象不明时保持原目标。
只输出上述三个字段，不输出解释、摄影建议、文件路径或命令。"""


@dataclass(frozen=True)
class TurnIntent:
    action: str = "continue"
    goal_change: str = "keep"
    goal: str = ""


class IntentError(ValueError):
    pass


def parse_intent(raw: str) -> TurnIntent:
    try:
        data = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise IntentError("意图响应不是有效 JSON") from exc
    if (not isinstance(data, dict) or set(data) != {"action", "goal_change", "goal"}
            or not all(isinstance(value, str) for value in data.values())):
        raise IntentError("意图字段不完整")
    if data["action"] not in {"continue", "offer_photo", "plan_shoot", "switch_goal",
                              "cancel_photo", "pause", "upload_help"}:
        raise IntentError("未知对话动作")
    if data["goal_change"] not in {"keep", "replace", "refine"}:
        raise IntentError("未知目标变化")
    goal = data["goal"].strip()
    if len(goal) > 240 or (data["goal_change"] != "keep" and not goal):
        raise IntentError("缺少有效的新目标")
    if data["action"] in {"cancel_photo", "pause", "switch_goal"} and data["goal_change"] != "keep":
        raise IntentError("取消不能同时建立新目标")
    return TurnIntent(data["action"], data["goal_change"],
                      goal if data["goal_change"] != "keep" else "")


def interpret_turn(text: str, state) -> TurnIntent:
    context = {"goal": state.goal, "recent_user_turns": state.brief[-6:],
               "topic": state.topic, "waiting_for_photo": state.pending_photo,
               "paused": state.paused, "has_photo": bool(state.scene_path),
               "last_action": state.last_dialogue_action,
               "has_exposure_edit": bool(state.last_exposure_output),
               "current_user_message": text}
    try:
        response = client.with_options(timeout=20, max_retries=0).chat.completions.create(
            model=CHAT_MODEL, temperature=0, max_tokens=220,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": json.dumps(context, ensure_ascii=False)}])
        return parse_intent(response.choices[0].message.content or "")
    except IntentError:
        raise
    except APIStatusError as exc:
        messages = {
            401: "API 认证失败（401），请检查 DEEPSEEK_API_KEY，更新后退出并重新启动助手。",
            402: "API 余额不足（402），请检查开放平台的 API 余额。",
            404: "API 模型或接口不存在（404），请检查模型名称和接口地址。",
            429: "API 请求受限（429），请稍后重试并检查账号配额。",
        }
        raise IntentError(messages.get(exc.status_code,
                          f"API 请求失败（HTTP {exc.status_code}），请稍后重试。")) from exc
    except Exception as exc:
        # 不将供应商响应或连接配置暴露在终端回复中。
        raise IntentError("意图服务暂时不可用，请检查网络后重试。") from exc
