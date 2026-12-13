"""终端摄影对话：当前项目是唯一上下文，图片命令是明确的阶段切换。"""

import re
from pathlib import Path

from agents import ask_agent
from dialogue_intent import IntentError, interpret_turn
from histogram import analyze_histogram, summarize_histogram
from image_input import image_info, capture_parameters
from photo_workflow import (SceneMismatch, WorkflowState, analyze_scene,
                            assess_current_scene_exposure, correct_exposure_photo,
                            describe_exposure_curve,
                            edit_finished_photo)
from preset_library import catalog


PHOTO_HELP = ("照片可放在电脑任意文件夹；看图可用 JPEG/PNG/WebP，也支持 JPG 内的 MPO 主画面。"
              "Z30 曝光辅助须用相机直出 JPEG。终端输入\n"
              "`/scene G:\\photo\\photography-assistant\\test.jpg`\n"
              "路径含空格时请加引号。\n"
              "曝光助手自动拉曲线用 `/exposure-edit Z30照片完整路径`；"
              "后期修图用 `/edit 照片完整路径`；浏览预设用 `/presets 关键词`，"
              "应用用 `/edit 照片完整路径 --preset \"分类/预设名\"`。"
              "这是终端，不能直接上传图片。")

PHOTO_SEND_HINT = "可以，在终端输入 `/scene \"照片完整路径\"`。我看完这张照片再给你具体建议。"


def _trim_repeated_tail(answer: str) -> str:
    """删除模型在结尾重复生成的整段问句，不改动正常回答。"""
    for start in range(1, len(answer) - 15):
        if answer[start - 1] not in "。！？\n":
            continue
        tail = answer[start:].strip()
        if len(tail) >= 16 and tail in answer[:start]:
            return answer[:start].rstrip()
    return answer


def _project_prompt(state: WorkflowState, user_input: str, direct: bool) -> str:
    turns = "\n".join(state.brief[-6:])
    seen_photo = (f"\n本项目已分析的照片：{state.scene_observation[:350]}"
                  f"\n已给曝光判断：{state.exposure[:250]}"
                  if state.scene_observation else "")
    mode = ("用户明确要求直接给建议：先给 2—3 条可执行建议，不要追问、不要要求照片。"
            if direct else
            "先回答用户明确问的问题；若目标实在不清楚，最多问一个关键问题。")
    phase = ("本轮已切回拍摄策划，之前的发图等待已结束。"
             "直接响应当前拍摄目标，不要求先发照片，不沿用旧的发图动作。\n"
             if state.last_dialogue_action == "plan_shoot" else "")
    context = ("这是电脑终端，不存在聊天窗口上传图片。需要看图时只能提示用户输入 "
               "`/scene 照片完整路径`，但普通策划建议不以照片为前提。\n"
               "只使用下列当前项目的信息，绝不要引用已结束或已切换的旧项目：\n"
               f"当前目标：{state.goal}\n{phase}{turns}{seen_photo}\n{mode}\n"
               "当前项目里已经说明的拍摄主体和地点必须沿用，不要再问已回答过的题材。"
               "默认 120 个汉字内；不罗列知识库、假设标签或多段清单。"
               "不要擅自把建筑或场地拍摄改成人像；只有用户明确要拍人像才谈肤色与人物布光。"
               "没有日期和实时天气时，只给相对时间及选天气的原则，不能编造具体日落钟点。")
    return _trim_repeated_tail(ask_agent("shooting_plan_design", user_input,
                                         context=context, max_tokens=220,
                                         use_kb=False))


def _new_state(user_input: str) -> WorkflowState:
    return WorkflowState(goal=user_input, brief=[user_input], plan_ready=False)


def _asks_current_photo_parameters(text: str) -> bool:
    return bool(re.search(r"这张|照片|原图|刚拍|刚才", text, re.I)
                and re.search(r"参数|快门|光圈|ISO|焦距|EXIF", text, re.I)
                and re.search(r"是什么|多少|查看|告诉|读出|有没|能否|能不能", text))


def _topic_from_text(text: str) -> str:
    if re.search(r"曝光|快门|光圈|ISO|亮度|太暗|太亮|偏暗|偏亮|还暗|不够亮|测光|欠曝|过曝|EXIF|这张.{0,8}参数", text, re.I):
        return "exposure"
    if re.search(r"构图|取景|机位|裁切|水平|倾斜|角度", text):
        return "composition"
    if re.search(r"修改空间|修图|后期|修成|调色", text):
        return "review"
    return ""


def _scene_focus(prefix: str, state: WorkflowState) -> str:
    """独立 /scene 和省略主语的追问都沿用当前话题。"""
    explicit = _topic_from_text(prefix)
    if explicit:
        return explicit
    if re.search(r"怎么样|如何|适合|合适|好看|看看|评价|点评", prefix):
        return "composition"
    if state.topic:
        return state.topic
    for turn in reversed(state.brief[-6:]):
        topic = _topic_from_text(turn)
        if topic:
            return topic
    return "exposure"


def _scene_path_and_question(raw: str) -> tuple[str, str]:
    """从 /scene 后拆出照片路径与跟在路径后面的自然语言问题。"""
    raw = raw.strip()
    if not raw:
        return "", ""
    if raw[0] in ('"', "'"):
        end = raw.find(raw[0], 1)
        if end > 0:
            return raw[1:end], raw[end + 1:].strip()
    candidates = [raw[:match.end()] for match in
                  re.finditer(r"\.(?:jpeg|jpg|png|webp|mpo)", raw, re.I)]
    if candidates:
        for candidate in reversed(candidates):
            try:
                if Path(candidate).expanduser().is_file():
                    return candidate, raw[len(candidate):].strip()
            except OSError:
                pass
        candidate = candidates[-1]
        return candidate, raw[len(candidate):].strip()
    return raw, ""


def _validated_scene_path(path: str) -> tuple[str, str]:
    """重复粘贴 Windows 绝对路径时，优先恢复最后一条确实存在的路径。"""
    drives = list(re.finditer(r"[A-Za-z]:[\\/]", path))
    if len(drives) > 1:
        candidate = path[drives[-1].start():]
        try:
            if Path(candidate).expanduser().is_file():
                return candidate, "检测到路径重复，已使用后半段有效路径。\n"
        except OSError:
            pass
        return "", "照片路径里出现了多个盘符，可能重复粘贴了文件夹；请只输入一次完整路径。"
    try:
        if Path(path).expanduser().is_file():
            return path, ""
    except OSError:
        pass
    return "", f"找不到照片：{path}。请检查盘符、文件名和扩展名。"


def _review_current_photo(state: WorkflowState, question: str) -> str:
    """对已读取照片回答后期空间，不把观察请求当作新拍摄策划。"""
    metrics = summarize_histogram(analyze_histogram(state.scene_path))
    answer = ask_agent(
        "post_processing_guide", question,
        context=(f"原片已提供：{Path(state.scene_path).name}。"
                 f"可见画面：{state.scene_observation}\n像素统计：{metrics}\n"
                 "当前只评价是否值得调整，尚未改动文件。只讲画面中有依据的"
                 "一两个修改点，并说明是否需要整体改曝光；不要给通用修图清单，"
                 "不要说还没看到照片。"),
        max_tokens=180, use_kb=False,
    )
    return answer


def _answer_current_exposure(state: WorkflowState) -> str:
    """把缓存的判断转成对当前照片的回答，避免机械复读重拍话术。"""
    decision = state.exposure_decision or {}
    current = capture_parameters(state.scene_exif)
    status = decision.get("status")
    if status == "hold":
        return (f"这张照片按当前主体与高光判断，曝光可用。原片参数：{current}。"
                "这是自动判断；若你希望画面更亮，可以直接说‘再调亮一点’。")
    if status in {"increase", "decrease", "tradeoff"}:
        return f"这张照片的原片参数：{current}。{decision.get('text', '')}"
    return decision.get("text", "当前照片尚无可靠的曝光判断，请用 /scene 原片路径重新分析。")


def reply(user_input: str, state: WorkflowState,
          history: list | None = None) -> tuple[str, WorkflowState]:
    """单轮回复；history 为旧接口兼容参数，项目回答不读取跨项目历史。"""
    text = user_input.strip()
    if text in {"/help", "帮助"}:
        return PHOTO_HELP, state

    if text == "/presets" or text.startswith("/presets "):
        query = text[len("/presets"):].strip().casefold()
        items = catalog()
        if not query:
            groups = {}
            for item in items:
                groups[item.group] = groups.get(item.group, 0) + 1
            summary = "、".join(f"{group} {count}" for group, count in sorted(groups.items()))
            return (f"预设库共有 {len(items)} 个 XMP：{summary}。\n"
                    "输入 `/presets 关键词` 查名称；使用完整的“分类/预设名”应用。"), state
        found = [item for item in items if query in item.identifier.casefold()]
        if not found:
            return f"没有匹配“{query}”的预设。输入 /presets 查看分类。", state
        names = "\n".join(f"- {item.identifier}" for item in found[:15])
        more = f"\n另有 {len(found) - 15} 个匹配项，请缩小关键词。" if len(found) > 15 else ""
        return f"匹配 {len(found)} 个预设：\n{names}{more}", state

    scene_command = re.search(r"/scene(?:\s+|$)", text)
    if scene_command:
        path, suffix = _scene_path_and_question(text[scene_command.end():])
        if not path:
            return PHOTO_HELP, state
        path, path_notice = _validated_scene_path(path)
        if not path:
            return path_notice, state
        if not state.goal:
            state = WorkflowState(goal="评价这张已拍照片", topic="review", plan_ready=True)
        question = " ".join(part for part in
                            (text[:scene_command.start()].strip(), suffix) if part)
        focus = _scene_focus(question, state)
        previous_scene = state.scene_observation
        previous_name = Path(state.scene_path).name if state.scene_path else ""
        if question:
            state.brief.append(question)
        try:
            result = (analyze_scene(path, state, focus="composition")
                      if focus in {"composition", "review"} else analyze_scene(path, state))
        except SceneMismatch as exc:
            if question:
                state.brief.pop()
            return str(exc), state
        state.scene_path = str(Path(path).expanduser().resolve())
        if state.scene_path != state.last_exposure_output:
            state.last_exposure_output = ""
            state.last_exposure_signature = None
            state.last_exposure_observation = ""
        state.topic = focus
        state.paused = False
        offered_photo = not question and state.pending_photo
        state.pending_photo = False
        state.last_dialogue_action = "photo_received"
        if focus == "review":
            answer = _review_current_photo(state, question or "这张照片有修改空间吗？")
            return f"{path_notice}已分析 {Path(path).name}。\n看图建议：{answer}", state
        if focus == "composition":
            provided_question = bool(question)
            question = question or ("这张照片作为当前拍摄目标怎么样？" if offered_photo
                                    else "这张照片的构图怎么样？")
            general_review = (offered_photo or
                              (provided_question and
                               not re.search(r"构图|取景|机位|裁切|水平|倾斜|角度", question) and
                               bool(re.search(r"怎么样|如何|适合|合适|好看|看看|评价|点评", question))))
            comparison = (f"上一张 {previous_name} 的观察：{previous_scene}\n"
                          if previous_scene else "")
            answer = ask_agent(
                "shooting_plan_design", question,
                context=(f"用户刚提供了新照片 {Path(path).name}，视觉观察如下："
                         f"{state.scene_observation}\n{comparison}"
                         "这是看图后的场景与构图反馈，不要要求用户再次发图。"
                         "按用户问题评价当前画面或场地，并给一个最重要的改动。"
                         "用不超过80个汉字回答。"
                         "不要列清单或追问。不要把上一张的观察误写成当前照片，"
                         "不要编造看不到的细节。"),
                max_tokens=120, use_kb=False,
            )
            label = "看图建议" if general_review else "构图"
            return f"{path_notice}已分析 {Path(path).name}。\n{label}：{answer}", state
        parameter_label = ("保留的原始拍摄参数" if
                           (state.exposure_decision or {}).get("status") == "edited" else "原图参数")
        return (f"{path_notice}已分析 {Path(path).name}。\n"
                f"{parameter_label}：{capture_parameters(state.scene_exif)}\n曝光：{result}"), state

    if text == "/exposure-edit" or text.startswith("/exposure-edit "):
        path = text[len("/exposure-edit"):].strip().strip('"\'') or state.scene_path
        if not path:
            return "请提供 Z30 JPEG 或其修正版路径；例如 `/exposure-edit G:\\photo\\photo.jpg`。", state
        if not state.goal:
            state = WorkflowState(goal="调整这张照片的曝光", plan_ready=True)
        try:
            output, notes = correct_exposure_photo(path, state)
        except ValueError as exc:
            if "曝光已可用" in str(exc):
                return ("自动判断主体曝光已可用，未生成新文件。"
                        "如果你希望更亮，可以说‘再调亮一点’，我会按你的要求另存。"), state
            return f"未生成曝光曲线：{exc}", state
        return f"已另存曝光修正版：{output}\n{notes}", state

    if text == "/edit" or text.startswith("/edit "):
        argument = text[len("/edit"):].strip()
        preset_option = re.search(r"\s+--preset(?:\s+|$)", argument, re.I)
        preset_name = None
        if preset_option:
            preset_name = argument[preset_option.end():].strip().strip('\"\'')
            argument = argument[:preset_option.start()].strip()
            if not preset_name:
                return "请在 --preset 后写预设名称；输入 /presets 关键词 查找。", state
        path = argument.strip().strip('\"\'')
        if not path:
            return PHOTO_HELP, state
        if not state.goal:
            state = _new_state("根据这张照片做基础修图")
        output, notes = edit_finished_photo(path, state, preset_name=preset_name)
        return f"已另存修图文件：{output}\n{notes}", state

    # 自然语言先确定对话动作，再进入专家/编辑流程；显式命令不依赖模型路由。
    try:
        intent = interpret_turn(text, state)
    except IntentError:
        return "这轮意图暂时没能确认，请重试。发图也可直接输入 `/scene \"照片完整路径\"`。", state
    if intent.goal_change == "replace":
        state = WorkflowState(goal=intent.goal, brief=[text], plan_ready=False)
    elif intent.goal_change == "refine":
        state.goal = intent.goal
    state.last_dialogue_action = intent.action
    if intent.action == "plan_shoot":
        # 同一地点也可能从看照片切回策划，不以 goal_change == replace 为前提。
        state.pending_photo = False
        state.paused = False
        state.topic = ""
        if not state.brief or state.brief[-1] != text:
            state.brief.append(text)
        direct = bool(re.search(r"别问|不要问|直接|给我.{0,3}建议", text))
        answer = _project_prompt(state, text, direct=direct)
        state.plan = answer
        return answer, state
    if intent.action in {"offer_photo", "cancel_photo", "pause", "upload_help", "switch_goal"}:
        if not state.brief or state.brief[-1] != text:
            state.brief.append(text)
        if intent.action == "offer_photo":
            if not state.goal:
                state.goal = "查看现场照片"
            state.pending_photo = True
            state.paused = False
            state.topic = _topic_from_text(text) or state.topic or "composition"
            return PHOTO_SEND_HINT, state
        if intent.action == "cancel_photo":
            state.pending_photo = False
            return "好，先不看照片。", state
        if intent.action == "switch_goal":
            state.pending_photo = False
            return "好，想换成什么？", state
        if intent.action == "pause":
            state.pending_photo = False
            state.paused = True
            return "好，先放下。想继续或换个方向时告诉我。", state
        return ("照片放在电脑任意文件夹即可；终端不能直接上传图片，请输入 "
                "`/scene \"照片完整路径\"`。"), state
    state.paused = False

    if (state.scene_path and re.search(r"(?:直接|帮我|现在|把这张).{0,12}"
                                       r"(?:调(?:整|好|正常)?曝光|[修矫纠]正曝光|曝光调正常|"
                                       r"拉(?:曝光|明暗)?曲线)", text)):
        try:
            output, notes = correct_exposure_photo(state.scene_path, state)
        except ValueError as exc:
            if "曝光已可用" in str(exc):
                return ("自动判断主体曝光已可用，未生成新文件。"
                        "如果你希望更亮，可以说‘再调亮一点’，我会按你的要求另存。"), state
            raise
        return f"已另存曝光修正版：{output}\n{notes}", state

    wants_brighter = re.search(r"(?:调亮|提亮|调得?亮|亮(?:一|些|点)|更亮)", text)
    photo_edit_request = (state.last_exposure_output and
                          re.search(r"(?:再|调|提|更|不够亮|还.{0,2}暗)", text)) or (
                              state.scene_path and
                              re.search(r"(?:调亮|提亮)", text) and
                              not re.search(r"相机|重拍|试拍|快门|光圈|ISO", text, re.I))
    if wants_brighter and photo_edit_request:
        path = state.last_exposure_output or state.scene_path
        try:
            output, notes = correct_exposure_photo(path, state, adjustment_ev=0.5)
        except (ValueError, OSError) as exc:
            return f"未生成提亮版本：{exc}", state
        return f"已另存更亮的版本：{output}\n{notes}", state

    if re.search(r"(?:帮我|直接|把这张).{0,20}(?:修成|调成|做成).{0,18}(?:风格|色调|感觉)", text):
        if not state.scene_path:
            return "可以。先用 `/scene 照片完整路径` 给我原片，我会按你说的风格实际另存修图文件。", state
        state.brief.append(text)
        state.topic = "review"
        output, notes = edit_finished_photo(state.scene_path, state, goal_override=text)
        return f"已另存修图文件：{output}\n{notes}", state

    if re.search(r"(?:你能|能不能|帮我|请|想|看看|分析).{0,12}(?:曝光曲线|明暗曲线)|"
                 r"(?:曝光曲线|明暗曲线).{0,8}(?:怎么|如何|分析|怎样)", text):
        if not state.scene_path:
            return "请先用 `/scene 照片完整路径` 给我这张照片，再分析它的曝光曲线。", state
        state.topic = "exposure"
        return describe_exposure_curve(state.scene_path, state), state

    if re.search(r"(?:已经|有).{0,8}(?:拍好|拍完|拍过).{0,8}(?:照片|原片|成片)|"
                 r"(?:照片|原片|成片).{0,5}(?:拍好|拍完)", text):
        state.topic = "review"
        state.plan_ready = True
        return "已经拍好就直接看原片。输入 `/scene 照片完整路径`，我先评价画面，再按你的要求修。", state

    if (re.search(r"(?:这张|照片|原片).{0,16}(?:修改.{0,2}空间|值得修|还能怎么修|能不能修)|"
                  r"(?:觉得|看看|评价).{0,12}(?:这张|照片|原片)", text)
            and not re.search(r"曝光|快门|光圈|ISO|参数|测光|直方图|曲线", text, re.I)):
        state.topic = "review"
        state.plan_ready = True
        if not state.scene_path:
            return "可以。请用 `/scene 照片完整路径` 给我原片；没看图前我不猜修改点。", state
        return _review_current_photo(state, text), state

    if re.search(r"猪头|太蠢|真蠢|垃圾|答非所问", text):
        return "抱歉，刚才没答到点上。你可以直接让我分析当前照片的曲线，或说‘帮我把曝光调正常’，我会针对这张图处理。", state

    if re.search(r"(?:帮我|直接|把这张).{0,14}(?:修一下|修图|修好|调亮|调暗|调整照片|修改照片)", text):
        if not state.scene_path:
            return "请先用 `/scene 照片完整路径` 给我原片，我才能实际修图。", state
        state.brief.append(text)
        state.topic = "review"
        output, notes = edit_finished_photo(state.scene_path, state, goal_override=text)
        return f"已另存修图文件：{output}\n{notes}", state

    if re.search(r"(?:直接|帮我|把这张).{0,8}(?:修图|调亮|调暗|修改照片|调整照片|修好)|"
                 r"(?:修图|修改原片|后期处理)|(?:把|将)这张.{0,8}(?:调亮|调暗|修好)", text):
        return "修改现有照片请用 `/edit 照片完整路径`；Z30 曝光辅助助手只负责下一张的拍摄参数。", state

    if intent.goal_change == "replace":
        answer = _project_prompt(state, text, direct=False)
        state.plan = answer
        return answer, state

    if state.goal and not state.scene_path and re.fullmatch(r"(?:我在|在|地点是|我现在在).{1,16}", text):
        state.brief.append(text)
        answer = _project_prompt(state, f"原目标：{state.goal}；补充地点：{text}", direct=False)
        state.plan = answer
        return answer, state

    if state.goal:
        state.paused = False
        state.brief.append(text)
        topic = _topic_from_text(text)
        if topic:
            state.topic = topic
        if (not state.scene_path
                and re.search(r"这张|这样|现在这样|你看", text)
                and re.search(r"构图|取景|机位|裁切", text)):
            return "可以。用 `/scene 照片完整路径` 发我这张图，我再按实际画面评价构图。", state
        if _asks_current_photo_parameters(text) and state.scene_path:
            try:
                info = image_info(state.scene_path)
                exif = info["exif"]
            except (FileNotFoundError, ValueError) as exc:
                return f"无法读取当前照片：{exc}", state
            if info.get("provenance", {}).get("status") == "edited":
                return (f"当前修正版 {Path(state.scene_path).name} 保留的原始拍摄参数："
                        f"{capture_parameters(exif)}。这些参数不能代表修图后的亮度。"), state
            return f"当前照片 {Path(state.scene_path).name} 的 EXIF：{capture_parameters(exif)}", state
        if state.scene_path and re.search(r"(?:这张|照片|原片).{0,10}(?:曝光.{0,5}(?:正常|准确|对吗|怎么样|如何)|欠曝|过曝)|"
                                          r"(?:曝光.{0,5}(?:正常|准确|对吗|怎么样|如何)).{0,8}(?:这张|照片)?", text):
            if not state.exposure_decision:
                assess_current_scene_exposure(state)
            return _answer_current_exposure(state), state
        if (not state.scene_path
                and re.search(r"Z\s*30|尼康|测光模式|曝光补偿.{0,8}(?:怎么|如何|是什么)", text, re.I)
                and not re.search(r"这张|照片|原图|现场|重拍|太暗|太亮|偏暗|偏亮", text)):
            answer = ask_agent("exposure_control", text, max_tokens=180, use_kb=False)
            return answer, state
        if re.search(r"曝光|欠曝|过曝|太暗|太亮|偏暗|偏亮|还暗|不够亮|亮度|快门|光圈|ISO|测光|参数", text, re.I):
            if state.exposure_decision:
                if re.search(r"试了|改了|调整了|还是|再.{0,4}(?:亮|暗)", text):
                    return ("请把调整后新拍的 Z30 原始 JPEG 用 `/scene 照片完整路径` 发来；"
                            "我会以新照片的 EXIF 和直方图重新计算，不能沿用上一张的数值。"), state
                return state.exposure_decision["text"], state
            if state.scene_path:
                answer = analyze_scene(state.scene_path, state)
                return answer, state
            return "请先用 Z30 拍一张直出 JPEG，再输入 `/scene 照片完整路径`，我才能给重拍参数。", state
        direct = bool(re.search(r"别问|不要问|直接|给我.{0,3}建议", text))
        answer = _project_prompt(state, text, direct=direct)
        state.plan = answer
        return answer, state

    answer = ask_agent(
        "shooting_plan_design", text,
        context=("这是摄影助手的终端会话。简短回答当前问题；如用户要看图，"
                 "明确提示 `/scene 照片完整路径`，不要说聊天窗口上传。"),
        max_tokens=180, use_kb=False,
    )
    return answer, state
