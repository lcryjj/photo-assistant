# 摄影创作助手

当前版本：**v1.0**。以 Git 标签 `v1.0` 保存本次版本基线，后续修改通过新提交和版本标签记录。

一个按阶段推进的摄影助手，包含 **3 个专业子 Agent**：拍摄策划、曝光辅助助手（尼康 Z30）、后期处理，以及独立的图像输入、直方图、基础修图和 XMP 预设库模块。

想了解各功能在代码中**如何实现**，请看 [各助手功能实现原理.md](各助手功能实现原理.md)。其中详细说明了曝光助手如何从主体区域和直方图生成单调明暗曲线、把曲线应用到 JPEG 像素，以及如何核验修后亮度；也分别说明策划、后期和预设库的实现方式与边界。

## 功能实现速览

| 功能 | 当前实现 | 结果 |
| --- | --- | --- |
| 拍摄策划 | 根据当前项目与对话调用文本模型；提供照片时结合视觉观察评价场景、构图 | 拍摄建议或方案，不修改照片 |
| Z30 重拍曝光建议 | 视觉模型标出主体与重要高光，程序计算区域直方图并结合 EXIF、镜头可用光圈换算候选 EV | 下一张试拍的机身设置，不修改照片 |
| 自动曝光曲线 | 根据主体采样亮度和高光余量生成单调亮度曲线，应用于 JPEG 后复测 | 另存照片和 `.curve.json`，不是 Lightroom 曲线文件 |
| 基础后期与预设 | 模型给出受限的全局调色配方，或解析 XMP 中可支持的参数并近似渲染 | 另存修图文件；局部精修和 Adobe 原生效果尚未实现 |

曝光曲线的“±1 EV”是修后 **JPEG 主体亮度相对程序建议目标**的估计偏差，不等于传感器测光精度，也不代表用户必须喜欢这个亮度。用户要求继续提亮时，可以在最近生成的修正版上再做调整。

## 接入多 Agent 调度器

项目内的 `scheduler_agents/` 提供三张 v2 执行 Card、三张规划器 Card 和隔离工作进程中的 `run` 入口；`scheduler_integration.py` 使用完整调度器的 A/B/C 链路提交四字段 Plan。调度器项目默认位于同级目录 `G:\photo\edge-semantic-router-slm-scheduler\edge-semantic-router-slm-scheduler`；换位置时设置 `PHOTO_SCHEDULER_ROOT` 为调度器项目根目录。原来的 `main.py` 交互式对话不自动改走调度器，只有显式提交 Plan 才使用这条入口。

先用离线联调验证依赖、`$ref`、追问和输出校验，不调用 API 或修改照片：

```powershell
python -B -X utf8 scheduler_integration.py plan_dorm_photo.json --offline
python -B -X utf8 -m unittest tests.test_scheduler_integration -v
```

已配置 DeepSeek API Key 且允许调用外部模型时，去掉 `--offline` 可用同一 Plan 调用真实三位专家。该示例中的测试照片路径必须存在；运行时只读取照片并给建议，不写修图文件。终端脚本默认把执行状态存入 `runtime/scheduler/plans.sqlite3`；离线测试若不想留下状态，可加 `--db :memory:`。生产会话可用 `PhotographyScheduler(db_path, caller_id=..., session_id=...)` 保持宿主运行，并通过 `submit`、`wait`、`answer` 完成提交和补答；如果需要重启恢复，应使用磁盘 SQLite 路径而不是 Python 接口默认的 `:memory:`。终端脚本目前只演示一次提交，不提供跨进程补答命令。

## 三种运行方式

| 方式 | 是否需要 API | 是否需要额外安装 | 体验 |
| --- | --- | --- | --- |
| ① DeepSeek API 对话 | 需要 API Key | Python 依赖 | 可分析现场图和实际修图 |
| ② Ollama 本地模型对话 | 否（免费离线） | Python 依赖、Ollama 及模型 | 视觉分析另需支持图片的 Ollama 模型 |
| ③ 纯检索模式 | 否（免费离线） | 需安装 Python 依赖 | 检索式问答 |

> 安装依赖并入库后，双击 `run.bat` 选模式 3，或运行 `python search.py`。

## 功能

围绕拍摄主题，提供从前期到后期的全流程指导：

日常对话由策划助手承接，先回答当前问题；只有目标确实不清楚时才问一个关键问题，用户要求“直接给建议”便不再追问。用户明确换拍摄题材时清空旧项目的曝光判断和历史，不会把室内照套进海边方案。现场照片是后续曝光判断的依据，不是策划回答的前提。普通对话和看图建议不自动灌入知识库资料；需要查资料时仍可使用独立检索入口。

这是**终端程序**，不能在聊天窗直接上传。照片可放在电脑任意文件夹，输入 `/scene "照片完整路径"` 即可；详细命令只在 `/help` 中查看。程序优先识别本轮问题：一般看图评价不要求 Z30；明确问曝光时才进入曝光辅助，单独输入 `/scene` 则沿用当前话题。若用户刚说“把照片发给你看”，下一条 `/scene` 会先评价当前拍摄目标和画面，不会默认只报曝光参数。曝光辅助助手接受尼康 Z30 直出 JPEG，也支持内部为 MPO 的 Z30 `.JPG` 主画面：先核验机型和 EXIF，再由视觉模块标出画面基调、主体与重要高光区域；程序计算这些区域的真实像素直方图、候选 EV 和 Z30 上可执行的下一张设置。光圈建议会读取镜头型号与焦距端的最大光圈；无法从 EXIF 确认时不猜具体光圈。语言模型不再自行编造曝光数值。若照片与当前项目明显不符，会先提示切换项目或换照片。拍完后输入 `/edit 成片完整路径` 做基础修图，或先用 `/presets` 浏览并用 `--preset` 指定预设，输出始终另存并重新计算直方图。

场地参考图只能辅助判断光线方向与构图。没有可信的 Z30 快门、光圈、ISO，或视觉模块无法定位主体时，曝光助手不会编造重拍参数。JPEG 直方图只能表示机内处理后的像素分布，不能反推出 RAW 传感器余量；单张照片也不能保证 ±1 EV 的准确度。候选参数是下一张试拍起点，需再拍一张验证。

说“我给你看看我的宿舍”或“让你看下现场”时，助手只给一句照片输入提示。若同一句里明确提出新拍摄目标，会同时切换当前项目。

曝光曲线、基础修图及预设输出都会保留原始拍摄参数，并写入处理软件标记。重新读取时，已识别的修正版可继续分析和提亮，但不把修后亮度与原始 EXIF 对应来换算重拍参数；旧版曝光修图文件可通过同名 `.curve.json` 记录识别。没有已知处理标记的照片只能记作“编辑历史未确认”，不能因此证明相机直出。自动曝光目标只是建议，若不满意可说“再调亮一点”，助手会在最近生成的曝光修正版上另存更亮的版本。

| 子 Agent | 职责 | 专属知识库 |
| --- | --- | --- |
| `shooting_plan_design` | 拍摄流程、构图思路与场景执行方案 | 构图/脚本/题材 |
| `exposure_control`（曝光辅助助手） | Z30 直出 JPEG 的现场曝光判断、下一张机身参数及可选自动曝光曲线；不做风格修图 | 尼康 Z30 官方手册速查/测光/曝光 |
| `post_processing_guide` | 修图思路、参数调整与后期处理方案 | 修图/调色/风格 |

## 目录结构

```
photography-assistant/
├── config.py           # 配置（后端选择、模型、向量库）
├── kb.py               # 知识库：向量化 + 入库 + 检索
├── agents.py           # 通用专家调用逻辑（含检索）
├── orchestrator.py     # 编排器：意图路由 + 汇总
├── conversation.py     # 终端对话状态机：项目切换、简短建议、图片命令
├── photo_workflow.py    # 分阶段照片工作流
├── exposure_engine.py   # Z30 JPEG 区域曝光判断与重拍参数
├── exposure_curve/      # 主体亮度目标、单调曲线生成与像素应用
├── photo_cli.py         # 独立像素检查与基础修图入口
├── image_input/         # 照片读取、EXIF、视觉模型输入
├── histogram/           # RGB/亮度 256 档像素直方图
├── photo_editing/       # 修图配方与实际像素处理
├── preset_library/      # XMP 目录、解析与 JPEG 近似渲染；不修改原始预设
├── scheduler_agents/    # 显式 Plan 调度使用的三位专家 Card 与执行绑定
├── scheduler_integration.py # 调度器接入入口；不替代 main.py 日常对话
├── ingest.py           # 离线脚本：知识文档切块入库
├── main.py             # 生成式问答入口（API / Ollama）
├── search.py           # 纯检索问答入口（离线，无需 API）
├── run.bat             # 一键启动脚本（三模式菜单）
├── requirements.txt    # 依赖清单
├── README.md           # 本文件
├── 各助手功能实现原理.md # 按功能解释当前实现、公式、数据流和限制
└── knowledge_base/     # 3 个专家目录：各自的角色定义与 Markdown 资料
```

## 使用方式

### 准备 BGE 中文向量模型（首次）

知识库检索使用官方 `BAAI/bge-small-zh-v1.5`，在本地 CPU 上编码为 512 维单位向量。首次下载模型并重建索引：

```powershell
python -m pip install -r requirements-bge-setup.txt
python setup_bge.py
python ingest.py
```

`setup_bge.py` 下载固定版本的官方权重到 `models/bge-small-zh-v1.5/`，导出 ONNX 并检查其与原权重输出一致。导出所需的 PyTorch/Transformers 只在准备模型时使用，建议在独立 Python 环境安装 `requirements-bge-setup.txt`；日常运行只需 `requirements.txt`。后续编码仅读取本地 ONNX，不需要聊天 API。查询使用官方中文检索前缀，知识段落不加前缀。新版 Chroma 索引位于 `kb_store/bge-small-zh-v1.5-v1/`，保留旧索引，避免与旧模型的同维向量混用。新增或修改知识文档后重新运行 `python ingest.py`。

可运行 `python -m unittest tests.test_bge_embedding -v` 验证真实模型编码及摄影语义检索。模型只在检索或入库时加载；普通聊天及照片曝光算法沿用现有调用流程。

### 方式 ③：纯检索模式（无需 API）

```powershell
python -m pip install -r requirements.txt
python ingest.py
python search.py
```

输入问题即可，返回知识库中相关的专业内容（带来源），无需任何 API。首次使用需要安装依赖并入库；之后可离线运行。

### 方式 ②：Ollama 本地模型（免费离线）

1. 安装依赖并建立知识库：
   ```powershell
   python -m pip install -r requirements.txt
   python ingest.py
   ```
2. 安装 [Ollama](https://ollama.com) 并下载中文模型，例如：
   ```powershell
   ollama pull qwen2.5:7b
   ```
3. 设置后端并运行：
   ```powershell
   $env:LLM_PROVIDER = "ollama"
   $env:OLLAMA_MODEL = "qwen2.5:7b"   # 可选，默认 qwen2.5:7b
   python main.py
   ```

### 方式 ①：DeepSeek API

1. 安装依赖：
   ```powershell
   python -m pip install -r requirements.txt -i https://pypi.org/simple
   ```
2. 在 PowerShell 中设置用户环境变量（输入时不会回显密钥；设置后重开终端）：
   ```powershell
   $secret = Read-Host '输入 DeepSeek API Key' -AsSecureString
   $plain = [System.Net.NetworkCredential]::new('', $secret).Password
   [Environment]::SetEnvironmentVariable('DEEPSEEK_API_KEY', $plain, 'User')
   Remove-Variable secret, plain
   ```
3. 入库知识库（首次）：
   ```powershell
   python ingest.py
   ```
4. 启动：
   ```powershell
   python main.py
   ```

示例提问：「帮我规划一组夜景人像拍摄」「这张照片曝光合适吗？」「重拍要增减多少曝光？」「怎么调出青橙色调？」。输入「退出」结束。

终端拍摄项目示例：

```text
你：拍一组户外森系写真，交付9张成片
你：/scene G:\photo\forest-test.jpg
你：/edit G:\photo\finished-01.jpg
```

`/scene` 与不带预设的 `/edit` 会把照片预览发送给配置的视觉模型；明确指定预设的 `/edit ... --preset ...` 在本地读取 XMP 并处理像素，不调用模型。DeepSeek 默认使用 `deepseek-flash`；Ollama 模式需另设 `OLLAMA_VISION_MODEL` 为支持图片的模型。不带预设的 `/edit` 能执行全局曝光、对比度、饱和度和冷暖调整；磨皮、抠图、去灰尘等局部精修尚未实现。

### 曝光助手自动生成曲线

先用 `/scene` 分析尼康 Z30 直出 JPEG，曝光助手会保留本张照片的主体、高光标注；若想调整**这张照片本身**，再输入 `/exposure-edit` 或 `/exposure-edit 原片完整路径`。它会自动生成单调明暗曲线，另存 `_exposure_curve.jpg` 和 `.curve.json` 曲线数据。不调用后期助手或风格预设；命令后也可以直接说“帮我把这张曝光调正常”。

```text
你：/scene "G:\photo\DSC_5828.JPG"
你：/exposure-edit
```

修后会用同一主体采样分位数计算与目标之间的线性亮度 EV 偏差，报告是否进入 ±1 EV 范围，并检查近白面积变化。暗背景里的零散主体会先尝试紧贴主体的采样区；若采样框仍落在背景，程序最多请求视觉模型重定位一次，再不可靠就拒绝给出曲线。月亮、灯泡等点状光源不当作必须保纹理的高光。目标由视觉判断的主体与高低调决定，**不是**全图直方图居中；此 EV 是 JPEG 亮度估计，不是 Z30 传感器的测光误差。已丢失的高光纹理和严重欠曝暗部信息无法恢复。当前只处理有可靠主体定位和曝光判断的 Z30 JPEG；主体已可用时不会强制生成新文件。

也可自然对话：说“已经拍好照片”后用 `/scene` 给原片；接着问“这张曝光正常吗”会回答当前照片及原片参数，问“分析曝光曲线”会列出分布和拟议曲线，不会误当成执行命令。明确说“帮我把曝光调正常”或“直接帮我拉曲线”才会实际另存曝光修正版；说“帮我把这张修成日式风格”则调用后期修图并另存，不会只给文字建议。当前主体曝光已可用时不会为追求直方图居中而强拉曲线。

### 浏览并应用预设

预设库默认读取助手内部的 `preset_library/presets`（当前为 `G:\photo\photography-assistant\preset_library\presets`）。已从 `G:\photo\预设` 复制 537 个 XMP，保留 11 个分类和原目录备份；之后新增预设请放到内置库的分类文件夹中，两份目录不会自动同步。换目录时设置 `PHOTO_PRESET_DIR` 环境变量。使用完整的 `分类/预设名` 可避免重名。

```text
你：/presets
你：/presets 日系基础色
你：/edit "G:\photo\finished-01.jpg" --preset "日系小清新/01日系基础色"
```

也可离线使用：

```powershell
python photo_cli.py presets 日系基础色
python photo_cli.py edit "G:\photo\finished-01.jpg" --preset "日系小清新/01日系基础色"
```

预设渲染支持可近似表达的 JPEG 曝光、相对白平衡、基础明暗、RGB 点曲线、饱和度、HSL、分离色调和暗角。全库合成图测试中 537 个预设有 532 个能产生输出；另 5 个仅含当前无法可靠执行的参数，会明确拒绝生成无变化的文件。Adobe 的绝对白平衡、相机配置文件/Look、校准及部分细节处理尚不能等价复现；程序会在结果中列出未执行项，因此输出**不是 Lightroom/Camera Raw 的像素级复刻**。如果需要完全一致的效果，请在 Adobe 软件里应用原始 XMP。

不调用模型也可以独立检查照片或手动修图：

```powershell
python photo_cli.py inspect "G:\photo\test.jpg"
python photo_cli.py edit "G:\photo\test.jpg" --exposure-ev 0.3 --contrast 0.95 --warmth 0.05
```

修图始终另存新文件，不覆盖原片。当前可读取 JPEG、PNG、WebP，以及 MPO 的主画面；RAW 文件需先导出预览图。

### 验证 ±1 EV 目标

准备同场景、机内处理设置一致的 Z30 包围曝光 JPEG，并人工选出可接受的参考照片。建立 `cases.json`：

```json
[{"input": "under.jpg", "reference": "chosen.jpg"}]
```

运行 `python evaluate_z30.py cases.json`。评测会用视觉 API 观察输入图，按 EXIF 计算建议与人工参考之间的名义 JPEG 亮度档位误差，并报告落在 ±1 EV 内的数量。若不想上传照片，可在每项加入符合视觉字段格式的 `observation`，由人工标注后离线评测。没有真实 Z30 包围曝光样本前，不能宣称已达到 ±1 EV。

## 技术说明

- **阶段切换**：意图解析分别识别“展示已有照片”“换目标但未指定对象”“准备拍摄”。后一种会主动结束等待照片，回到拍摄策划；不会因之前聊过发图，就继续要求 `/scene`。具体曝光参数与修图追问仍走原业务流程。在线测试包含携带真实会话状态的多轮重放，不仅测试孤立单句；其中策划正文使用固定测试响应，验证的是意图与调用路径。
- **对话状态**：自然语言先由 `dialogue_intent.py` 解析展示照片、取消展示、暂停、上传帮助与目标变化；不依赖“宿舍/海边”等题材关键词。新目标清除旧照片及参数，同一项目补充条件则保留。展示意图只提示 `/scene`，取消不追加建议。模型意图响应经过字段校验；失败时不执行编辑、保留状态并提示重试。每轮自然语言会多一次短文本 API 请求，显式命令不依赖这次解析。
- **回归测试**：`python -m unittest discover -s tests` 离线验证业务和状态机；`python -m tests.live_intent_smoke` 用当前配置的 API 实测语义理解（会产生少量文本调用费用，不上传照片）。
- **生成模型**：文本对话与图片观察默认 DeepSeek `deepseek-flash`；也可配置 Ollama。
- **向量化（Embedding）**：官方 `BAAI/bge-small-zh-v1.5` 权重导出的本地 ONNX，经 CPU 推理、CLS 池化、L2 归一化；每批最多 16 条、每条最多 512 token。首次运行 `python setup_bge.py` 下载并导出，运行时不联网加载。
- **向量库**：Chroma，每个子 Agent 一个独立 collection。
- **检索流程**：独立检索模式或显式启用资料时，问题向量化 → 检索专属知识库 top-k → 注入 prompt；普通对话和图片阶段默认不检索，避免无关资料干扰。Z30 机身事实已写入 `knowledge_base/exposure_control/尼康Z30曝光速查.md`，曝光数值由程序计算，不靠检索结果猜测。

## 扩展知识库

1. 在 `knowledge_base/<agent_id>/` 目录下新增 Markdown 文档。
2. 重新运行 `python ingest.py` 同步入库；修改或删除文档后也可重复运行。

各功能的具体实现、曝光曲线算法与当前技术边界见 [各助手功能实现原理.md](各助手功能实现原理.md)。
