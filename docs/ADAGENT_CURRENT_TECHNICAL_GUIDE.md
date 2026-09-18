# ADagent 当前完整技术说明

> 基线日期：2026-09-15。本文只描述当前仓库中的真实代码与配置。旧文档中出现的 25 项 Skill、固定 Guideline/Indicators/Plan/Replan 流水线、verified cache、SHA 指纹续跑和 CDR 硬映射均不属于当前运行逻辑。
>
> 医学边界：项目只输出研究用途的 AD/MCI/CN 暂定分类，不构成临床确诊或治疗建议。缺失不等于阴性，技术 QC 通过不等于医学正常；没有可靠参考时，系统保留原始数值和限制，不擅自判异常。

## 1. 一句话说明

ADagent 是一个状态驱动的多模型调查 Agent：它把临床资料与 MRI、Aβ-PET、FDG-PET 注册为病例状态，让 Baichuan 每轮从 10 个受约束工具中动态选择 1 至 2 个动作；本地或远端工具执行后把结果写回状态，必要时由 Hulu-Med 做视觉观察、MedGemma 做医学解释，再由 Reflection 检查是否继续，最后由 Baichuan 综合为 AD/MCI/CN 暂定分类。

当前默认配置的核心事实：

| 项目 | 当前值 |
|---|---:|
| 工作流版本 | `dynamic-investigation-v1` |
| 每病例最大 Planner 轮数 | 48 |
| 每病例最大工具尝试数 | 64 |
| 每轮最大动作数 | 2 |
| 最大 Reflection 次数 | 4 |
| 连续无进展触发 Reflection | 3 轮 |
| 模型结构/语义修复次数 | 2 次修复，即每次逻辑调用最多 3 次生成 |
| 瞬态工具重试次数 | 1 次重试，且重试继续占用 64 次工具预算 |
| 默认定量后端 | `remote_quantitative` |
| 默认模型后端 | `workbench_remote` |
| 模型服务地址 | `http://127.0.0.1:18100`，要求走本机 SSH 隧道 |
| 注册给 Planner 的工具数 | 10 |
| 批量并发 | 实际串行；`batch.concurrency` 当前未参与调度 |
| 失败降级 | 禁止；`allow_configured_fallback=false` |

## 2. 项目整体逻辑链路

```text
main.py
  -> load_project_config()
     -> 顺序合并 9 个 YAML
     -> 展开环境变量
     -> 校验工作流、工具、模型路由、远端 GPU 配置和 token 策略
  -> ADApplication.run()
     -> 创建 outputs/<run_name>，同名目录存在则直接失败
     -> startup_check
        -> PyYAML
        -> 10 项 Skill Registry
        -> 定量后端配置
        -> /health + /status 模型控制面
     -> single: 读取一个 CaseSpec
        batch: 读取清单并逐病例串行执行
     -> execute_case()
        -> 输入预检和精确选择
        -> 建立 CaseState、image_* 文件索引
        -> 根据模态/后端生成 Planner 可见工具目录
        -> 取得背景框架（默认配置；可选模型生成）
        -> 最多 48 轮动态调查
           -> 压缩旧历史
           -> 构造 Planner 上下文
           -> Baichuan PLANNER_STEP
           -> FINISH:
                Reflection 复核
                -> CONTINUE: 回到下一轮
                -> FINISH: 退出调查
              ACT:
                校验 1..2 个动作
                -> 本地工具 / 远端定量 / Hulu / MedGemma
                -> 写 result_*、image_*、history、measurements
                -> 冲突或连续无进展时触发 Reflection
        -> 若尚未做最终 Reflection，再做一次
        -> Baichuan FINAL_DECISION
        -> 校验引用的 result_id
        -> result.json + report.md
     -> batch 每结束一例原子更新 summary.csv
```

系统不是一个固定“每种模态都跑一遍”的流水线。Planner 可以读已有结果、计算新结果、生成视图、看图、做解释，也可以在证据足够时提前结束。它也不能直接运行任意函数，只能选择注册表中当前状态为 `READY` 的工具。

## 3. 代码模块及每一块的作用

| 文件/目录 | 作用 |
|---|---|
| `main.py` | 唯一 CLI 入口；解析 `--mode`、`--run-name`，加载配置并启动应用。 |
| `src/config_loader.py` | 深度合并 9 份 YAML、展开 `${ENV}`、校验所有预算/路由/模型窗口/远端配置、生成脱敏配置快照。 |
| `src/app.py` | 创建运行目录、启动检查、单例/批量调度、病例间故障隔离、日志和 `summary.csv`。 |
| `src/input_loader.py` | 读取 CSV/XLS/XLSX/JSON/TXT 临床文件；精确选择病例/访视；剔除标签字段；唯一解析各模态 NIfTI。 |
| `src/domain.py` | `CaseSpec` 和工具结果领域对象。 |
| `src/case_state.py` | 病例的内存与落盘状态；分配 `image_NNN`、`result_NNN`，维护历史、问题、判断和计数器。 |
| `src/skill_registry.py` | 从 `tools.yaml` 装载 10 个 SkillDescriptor；验证 JSON Schema；根据缺失模态和后端生成 READY/NOT_AVAILABLE。 |
| `src/context_builder.py` | 组装每轮 Planner 上下文；保留最近结果、相关旧结果、索引、历史摘要和剩余预算。 |
| `src/dynamic_workflow.py` | 核心 Agent 循环；模型调用、动作语义校验、重试、Reflection、Final Decision、输出 Schema 和报告。 |
| `src/dynamic_tool_adapter.py` | 10 个工具的分发与实现适配；运行内复用定量 bundle；规范化 ROI；生成复合脑区；调用本地渲染。 |
| `src/image_views.py` | 生成切片、ROI crop、标签/配准叠加、SUVR 图、ROI 数值图和图表。 |
| `src/model_gateway.py` | Windows 侧远端客户端；提交结构化作业、轮询、上传图像、下载定量产物、校验 JSON、写调用 trace/journal。 |
| `src/workflow.py` | 兼容导入层，真实实现来自 `dynamic_workflow.py`。 |
| `src/tool_adapter.py` | 兼容导入层，真实实现来自 `dynamic_tool_adapter.py`。 |
| `server/remote_runtime/server.py` | GPU 节点 FastAPI 控制面；鉴权、路由、上传、作业查询与产物下载。 |
| `server/remote_runtime/schemas.py` | 远端请求/响应的严格 Pydantic wire contract。 |
| `server/remote_runtime/coordinator.py` | 幂等提交异步作业，驱动作业状态 QUEUED/RUNNING/COMPLETED/FAILED。 |
| `server/remote_runtime/job_store.py` | 原子持久化远端作业；服务重启时把中断作业标为失败；默认保留 7 天。 |
| `server/remote_runtime/model_manager.py` | GPU0 排他锁和模型生命周期；Baichuan、Hulu、MedGemma、定量任务之间按需卸载/切换。 |
| `server/remote_runtime/runner.py` | 按作业类型路由；真实 tokenizer 计数；调用 vLLM/Hulu worker/定量引擎；记录诊断信息。 |
| `server/remote_runtime/structured_diagnostics.py` | 结构化文本请求的 Schema 补界、去重压缩、token 预算公式和错误诊断。 |
| `server/remote_runtime/hulu_worker.py` | 独立 Hulu 进程；视觉预处理、真实多模态 token 计数、生成、OOM 64->32 切片回退。 |
| `server/remote_runtime/nifti_preprocessing.py` | Hulu 的 3D/4D NIfTI 适配；4D 使用所有有限帧均值生成临时 3D 文件。 |
| `server/remote_runtime/quantitative_runner.py` | 调用服务器已有 Workbench imaging engine，执行 FastSurfer/ANTs/ROI95/SUVR，并把路径改写成随机 artifact ID。 |
| `scripts/remote_runtime_admin.py` | 从 `models.yaml` 生成服务器环境变量，或检查控制面状态。 |
| `scripts/verify_*.py` | 不加载真实模型的合同、动态工作流、工具注册、远端定量和 token 预算验证。 |

## 4. 配置加载、输入和启动检查

### 4.1 配置加载顺序

`settings.yaml -> models.yaml -> tools.yaml -> paths.yaml -> single_case.yaml -> batch.yaml -> prompts.yaml -> regions.yaml -> display.yaml`

同名嵌套对象深度合并，后加载值覆盖先加载值。相对路径始终以项目根目录解析。包含 `secret/password/token/api_key/credential` 的配置字段写入 `resolved_config.json` 时脱敏，但窗口、输出、margin 等允许审计的 token 配置保留。

### 4.2 临床输入

- 支持 CSV、XLS、XLSX、JSON、TXT；伪装成 `.csv` 的 OOXML ZIP 也会按 Excel 读取。
- 多行表必须配置病例列；如配置访视列，则病例和访视必须共同精确命中 1 行。
- 只允许 `clinical.allowed_input_fields` 中的字段进入 Agent。
- `diagnosis`、`dx`、`ground_truth`、`research_group` 等标签即使在白名单映射前后出现也会被排除。
- 临床选择失败不会立刻终止整个病例，而是记入 `input_errors`；若最终没有任何完成结果，Final Decision 会以 `SUBSTANTIVE_CASE_EVIDENCE_MISSING` 失败。

### 4.3 影像输入

- 每类只接受 `.nii` 或 `.nii.gz`。
- 路径可以是文件或目录；目录必须按该模态配置的 glob 恰好匹配 1 个文件。
- MRI、Aβ-PET、FDG-PET 分别解析，不猜测“某个 PET 是哪一种”。
- 原始文件在 `CaseState` 中得到 `image_001` 等普通引用；Planner 看不到本地 `path`。

### 4.4 启动检查

启动检查是阻断式的。默认模型已启用且不允许 fallback，因此控制面不可用会直接返回退出码 2，不进入病例工作流。控制面 `/health` 在线即可通过；`/status` 中当前是否已有模型常驻只作为信息返回，因为模型按需启动。

## 5. CaseState：Agent 在轮次之间传什么

`CaseState` 是主循环的事实源：

| 字段 | 内容 |
|---|---|
| `clinical` | 白名单过滤后的患者临床字段。 |
| `files` | `image_*`、模态、原始/派生、用途、空间、父引用、格式；本地状态中另有 path。 |
| `results` | `result_*`、工具、问题、输入引用、COMPLETED/FAILED、内容、限制。 |
| `assessment` | Planner 最新的当前判断。 |
| `open_questions` | Planner/Reflection 认为仍未解决的问题。 |
| `history` | 每个动作的轮次、理由、输入、参数、结果和状态。 |
| `history_summary` | 对早期历史的确定性短摘要。 |
| `counters` | rounds、tool_calls、reflection_calls、model_calls。 |

每轮 Planner 收到：

- 固定任务目标与背景；
- 全部安全临床字段；
- 最近 2 个结果的主体；
- 与开放问题文本匹配的更早结果；
- 所有结果的轻量索引；
- 去路径的全部文件索引；
- 当前 assessment/open_questions；
- 最近 6 条 history 和早期 history_summary；
- 10 项工具的可用性目录；
- 剩余轮数、工具调用数、Reflection 次数。

量化结果中的 `all_measurements` 不直接塞进 Planner/模型上下文，只保留已选择的 `measurements` 和 `complete_measurement_count`；需要完整行时 Planner 应调用 `results.read`。

历史压缩当前是本地确定性字符串拼接，不调用 `CONTEXT_SUMMARY`。配置项 `summarize_at_input_fraction=0.75` 当前只被校验，没有参与触发逻辑。

## 6. 动态 Agent 每一步

### 6.1 Background

作用：给调查提供疾病级背景，不对具体患者诊断。

默认 `background.generate_per_case=false`，所以不调用模型，直接使用 `settings.yaml:medical.guideline/indicators` 生成 `background.json`。开启后调用 Baichuan，输入只有 `available_modalities`；输出为最多 24 条 background（每条最多 800 字符）和最多 24 个 questions（每条最多 500 字符）。

### 6.2 Planner Step

Baichuan 根据第 5 节上下文输出：

- `assessment`：最多 2400 字符；
- `open_questions`：最多 24 条，每条最多 800 字符；
- `decision`：`ACT` 或 `FINISH`；
- `actions`：默认最多 2 项；
- `stop_reason`：最多 1600 字符。

每个 action 必须有 `tool/question/inputs/parameters/reason`。question 最多 1200 字符，inputs 最多 32 个，每个引用最多 80 字符，reason 最多 1200 字符。动作参数随后还要通过对应工具 Schema 和代码级语义校验。

同一轮的动作只能引用进入该轮前已经存在的 `image_*`/`result_*`，不能引用同轮前一个动作新生成的结果。因此两个动作必须互不依赖。

### 6.3 动作执行与回灌

动作在执行前写 `steps/action_NNN/request.json`。每个工具尝试完成后写 `attempts.json`；成功或失败都生成新的 `result_NNN`，再写 response/status、history、state。

相同 tool + inputs + parameters + question 的动作在一个病例中第二次执行会变成 `DUPLICATE_ACTION` 失败结果。瞬态网络/超时错误最多重试一次，每次重试都额外增加 `tool_calls`。工具业务错误不重试。

工具返回状态为 FAILED/ERROR/BLOCKED/NOT_AVAILABLE 时，动作状态记为 FAILED；其他状态（包括 REVIEW_REQUIRED）仍记为 COMPLETED，并把限制和 QC 交给后续 Agent 判断。

### 6.4 Reflection

触发条件：

1. Planner 请求 FINISH；
2. 连续 3 轮没有任何 COMPLETED 动作；
3. 新结果内容中出现非空 `conflicting_relations`；
4. 主循环因轮数、工具数或时间预算退出且尚未完成最终 Reflection。

Reflection 最多 4 次。它输出 CONTINUE/FINISH、最多 2400 字符 reason、最多 24 个 unresolved questions（每条 800）、最多 8 个 suggested actions（每条 800）。CONTINUE 只把未解决问题合并回状态；建议动作不是直接执行命令，下一轮仍由 Planner 重新选择并校验。

`reflection_interval_rounds=0` 当前没有代码读取，不存在固定间隔 Reflection。

### 6.5 Final Decision

至少要有一个 COMPLETED 结果，否则不调用最终模型。Baichuan 最终输出：

- `final_class`：只能是 AD/MCI/CN；
- `clinical_stage`：最多 1200 字符；
- `etiologic_impression`：最多 2400 字符；
- `biomarker_summary`：对象，当前没有业务字段 Schema；
- `confidence`：数字或字符串；
- `key_findings`：最多 32 条，每条 1200 字符；
- `supporting_results/conflicting_results`：各最多 64 个 result ID；
- `diagnostic_reason`：最多 6000 字符；
- `limitations`：最多 32 条，每条 1200 字符。

支持/冲突引用必须属于当前病例已经存在的 `result_id`，否则进入模型修复；修复仍失败则病例失败。模型结果中的 `final_class` 原样映射为 `candidate_class`，代码不再使用 CDR 硬映射兜底。

只要存在缺失模态、失败步骤、预算耗尽或任何 limitation，运行状态就是 `COMPLETED_WITH_LIMITATIONS`；否则为 `COMPLETED`。

## 7. 工具注册表：10 个真实工具

注册表来源是 `config/tools.yaml`。可用性先由 required_modalities 与执行后端粗筛，动作执行前再做严格引用和模态校验。

| 工具 | 目标 | 输入/参数上限 | 输出和作用 |
|---|---|---|---|
| `clinical.read` | LOCAL_HANDLER | inputs 必须为空；fields 最多 32；sections 最多 12 | 返回已存在临床事实和缺失字段，不诊断。当前实现读取 fields，但 `sections` 参数尚未参与逻辑。 |
| `mri.analyze` | QUANTITATIVE_WORKER | 恰好 1 个 MRI `image_*`；regions 最多 24；可 `force_rerun` | FastSurfer/ROI95 后返回 MRI 体积、全部测量、QC、派生文件。 |
| `abeta.quantify` | QUANTITATIVE_WORKER | 当前模态集合需有 MRI+Aβ；动作至少含 Aβ image，允许再含 MRI；regions 最多 24 | 返回 Aβ ROI uptake/SUVR、参考区、QC、配准派生文件。 |
| `fdg.quantify` | QUANTITATIVE_WORKER | 当前模态集合需有 MRI+FDG；动作至少含 FDG image，允许再含 MRI；regions 最多 24 | 返回 FDG ROI uptake/SUVR、参考区、QC、配准派生文件。 |
| `results.read` | LOCAL_HANDLER | result_id 必填；regions 最多 32；fields 最多 32 | 精确回读已有结果，可从 `all_measurements` 过滤完整 ROI 行，不重算。 |
| `roi.compare` | LOCAL_HANDLER | 同一 result 的恰好 2 个 region；metric 四选一；DIFFERENCE/RATIO | 只比较同一结果、同一单位的两个操作数；分母不能为 0；不自动判异常。 |
| `image.register` | QUANTITATIVE_WORKER | moving/fixed 必须是已存在 image；moving 为 Aβ/FDG，fixed 为 MRI；purpose 最多 300 字符 | 返回 PET->MRI 配准、变换清单和 QC；远端 bundle 可能已包含并被运行内复用。 |
| `image.render` | LOCAL_HANDLER | 7 种 mode；regions 最多 24；slice_indices 最多 3；另有模式级输入检查 | 输出 PNG 视图和显示说明。模式：slices、roi_crop、label_overlay、registered_overlay、suvr_map、roi_value_map、roi_chart。 |
| `hulu.observe` | HULU | 1..4 个 image；regions 最多 24；target_laterality 可空 | 围绕 action.question 看图，输出观察、发现、使用输入和限制，不负责定量或最终分类。当前实现只把 question 和文件元数据拼进 prompt，regions/target_laterality 不单独拼入。 |
| `medgemma.explain` | MEDGEMMA | result_ids 1..32，且都必须已存在；inputs 会规范化为这些 ID | 解释数值、证据支持/冲突和限制；不执行工具、不输出最终分类。 |

### 7.1 定量工具为何“调用一次，三类结果都可能已经算好”

默认 `remote_quantitative` 按当前动作明确选择的 image ID 上传 MRI，或上传 MRI 与所选 Aβ/FDG-PET，并把 `reference_profile` 随 `/quantitative` 请求传入。客户端按实际输入路径和参考配置复用完整 ROI bundle，查询同一结果中的其他脑区只做本地投影。当前部署的 imaging engine 只公开病例级 `run_imaging_case(bundle, config)`，没有仅运行单一阶段、按脑区裁剪计算或跨作业注入既有 FastSurfer 产物的入口；结果中的 `execution_scope` 会区分已应用的输入/参考配置与未应用的阶段/脑区范围。

这只是单次进程、单病例运行内复用：

- 不按 SHA 查询历史缓存；
- 不自动复用旧 outputs；
- 不做跨运行断点续跑；
- `force_rerun=true` 会重新提交作业并清空本次运行的原始投影缓存。

### 7.2 ROI 规范化

MRI 输出标准化为 `volume_mm3` 和 `volume_ml`；PET 输出标准化为 `mean_value`、`suvr_value`、`zscore_value`。别名映射来自 `regions.yaml`。复合内侧颞叶：

- 体积采用组成脑区求和；
- PET/其他均值采用 voxel_count 加权均值；
- 任一组成项缺失、重复或单位不一致时不生成该复合值；
- 任一组成项 QC 非 PASS 时复合值为 REVIEW_REQUIRED。

## 8. Agent 与数据的完整传输链路

### 8.1 结构化文本模型：Baichuan / MedGemma

```text
dynamic_workflow
  -> StructuredModelGateway.generate
     -> 写本地 model_NNN_<purpose>/request.json
     -> 生成 REQ_<随机 32 hex>
     -> POST /planner | /knowledge | /fusion
        body = request_id + purpose + 2 条 messages + schema
             + temperature + output_policy + stage_max_output_tokens
  -> RemoteInferenceCoordinator
     -> job_id 等于 request_id，幂等落盘
     -> 后台状态 QUEUED -> RUNNING
  -> GpuInferenceRunner
     -> 获取进程内锁 + 跨进程 GPU0 文件锁
     -> 根据 role 切换模型
        planner/fusion -> Baichuan
        knowledge      -> MedGemma
     -> 真实 tokenizer 计算 chat + schema token
     -> 注入无界 Schema 字段上限
     -> 算出 max_tokens
     -> POST vLLM /v1/chat/completions
        guided_json = bounded schema
     -> JSON parse + Schema validate
     -> JobStore 写 COMPLETED 或安全错误码
  -> Windows 每 2 秒 GET /jobs/<job_id>
  -> 取 result.data
  -> 客户端再次 JSON Schema 校验
  -> 语义校验
  -> 写 response/status 并回灌 CaseState
```

实际 messages 始终是 2 条：

1. system：`config/prompts.yaml` 对应提示词；
2. user：把该阶段 payload 用 `json.dumps(..., ensure_ascii=False)` 序列化后的 JSON 文本。

Schema 不是混入 user prompt，而是单独作为 `guided_json` 交给 vLLM；预算器仍把 Schema token 单独计入一次，保守地预留窗口。

传输前 `_model_safe` 会递归移除键名为 path、image_path、output_path、server_path 的字段。它不是通用 PHI 脱敏器；白名单临床字段、病例 ID、数值、问题和结果仍会发送。

### 8.2 Hulu 视觉链路

```text
Planner 选择 hulu.observe + 1..4 个 image_*
  -> 客户端拼接 hulu_observe 提示词 + 当前问题
  -> 对本次运行尚未上传的文件 POST /files/upload
     -> 4 MiB 流式块
     -> 服务端随机 file_*，不接收 Windows 路径
  -> POST /imaging/batch（当前一次只提交 1 个 task）
  -> 获取 GPU0 排他锁，卸载 Baichuan/MedGemma
  -> 启动一次性 Hulu worker
  -> 3D NIfTI 原样；4D 对所有有限帧求均值生成临时 3D
  -> processor 展开 64 个切片和文本，之后才数 token
  -> 单图或联合多图生成
     -> 若 processor 不支持联合多图：逐图观察，再在代码中拼接文字
  -> OOM 时最多 1 次回退到 32 切片
  -> JSON 校验并逐行写 worker output
  -> 卸载 Hulu、释放 GPU
  -> 客户端校验并生成 result_*
```

Hulu 不经过 `StructuredModelGateway.generate`，所以当前 `state.counters.model_calls` 不会计入 Hulu 推理。服务器内部的模型进程恢复/重试也不会增加客户端 model_calls；该计数器是结构化 `generate` 次数，不是所有物理推理次数。

### 8.3 远端定量链路

```text
Planner 选择 mri.analyze / PET quantify / image.register
  -> 客户端把当前病例全部已有 NIfTI 按路径在本次运行去重上传
  -> POST /quantitative（1..3 个互异模态，必须包含 MRI）
  -> GPU0 排他锁
  -> recover_to_none：卸载所有语言/视觉模型
  -> Workbench imaging engine
     -> FastSurfer 容器
     -> ROI95 映射
     -> ANTs PET->MRI 配准
     -> ROI uptake/SUVR/Z-score（取决于配置参考）
  -> 产物保存到服务器 request_id 专属目录
  -> 服务器路径替换为随机 artifact_*
  -> 客户端 GET /artifacts/<job>/<artifact>
  -> 校验文件名、声明大小、累计下载上限
  -> 保存到病例 tool_artifacts
  -> 规范化测量并回灌 state
```

### 8.4 安全与持久化边界

- 控制面只允许绑定 loopback；Windows 默认也只允许连接 loopback URL，跨机通过 SSH 隧道。
- 可配置 Bearer token；密钥不写入 resolved config。
- 上传单文件最大 4 GiB；定量产物单次累计下载最大 4 GiB。
- `file_*` 和 `artifact_*` 都是随机普通标识，不由 SHA 推导。
- 远端作业默认保留 7 天；控制面重启时 QUEUED/RUNNING 作业改为 `REMOTE_RUNTIME_RESTARTED`。
- 作业记录不是权威患者数据库；本地病例目录才是本次 Agent 运行审计记录。

## 9. 每一步的提示词原文

以下文本逐字来自当前 `config/prompts.yaml`。程序不会自动添加额外隐藏的业务提示词；结构化 Schema 通过独立字段传输。

### 9.1 BACKGROUND

```text
你负责提供阿尔茨海默病及相关认知障碍调查的背景框架。围绕临床认知、日常功能、MRI、Aβ-PET、FDG-PET和替代解释，列出可用于调查的医学问题、可能需要的资料及解释时需要注意的条件。区分已有事实、待验证假设和未知信息。不要诊断具体患者，不规定检查顺序，不要求所有问题都执行，不生成没有来源的阈值或正常范围。返回中文 JSON，包含 background 和 questions。
```

附加 user JSON：`{"available_modalities":[...]}`。默认未启用。

### 9.2 PLANNER_STEP

```text
你负责根据当前病例资料和已经取得的结果，选择下一项最有助于回答诊断问题的调查，或决定进入最终综合。先简要说明新结果如何影响当前判断，再列出仍需解决的问题。根据需要选择临床资料、模态、脑区、工具和已有文件；允许改变初步假设及调查方向。Hulu 用于有明确问题的视觉观察，MedGemma 用于当前尚不清楚的数值意义或证据关系；已有资料足够时可以跳过。优先读取已经存在的结果，需要新计算或新视图时再选择相应工具。只使用输入中提供的工具、文件、结果和真实参数；缺失和调用失败也是下一步判断的依据，不补写患者事实。返回中文 JSON：assessment、open_questions、decision、actions、stop_reason。ACT 时，每个 action 包含 tool、question、inputs、parameters、reason；FINISH 时 actions 为空，并说明现有依据及仍有的限制。
```

附加 user JSON：第 5 节列出的完整 Planner context。

### 9.3 REFLECTION

```text
检查当前调查是否足以支持本次暂定判断，以及是否遗漏了可能改变判断的已有资料、重要冲突或可执行检查。使用实际结果和调查历史，区分尚未检查、已经检查但不明确、技术失败和资料缺失。若继续调查有价值，指出具体问题及可利用的工具或资料；若可以结束，说明依据和未解决的限制。不要为了使用某个模态或模型而追加检查，也不要把工具执行成功当成问题已解决。返回中文 JSON：recommendation、reason、unresolved_questions、suggested_actions。
```

附加 user JSON：trigger、assessment、open_questions、全部安全结果、全部 history、工具目录。

### 9.4 HULU_OBSERVATION

```text
请围绕提供的具体问题观察所选图像。结合每张图的模态、用途、方向、脑区和显示说明，描述能够看到的结构、分布、左右差异及图像或分割问题。可以联合原始影像和派生图像回答，但区分直接观察与依据其他结果的解释。看不清、未对齐或输入不支持联合观察时说明原因；精确体积和SUVR使用提供的量化结果，不从颜色或外观编造数值。回答当前视觉问题，不输出患者最终AD/MCI/CN分类。返回中文 JSON：answer、findings、used_inputs、limitations。
```

程序追加：

```text

当前问题：<action.question>
```

Hulu conversation 由 1..4 个 image content item 加上述文本组成，没有单独 system message。

### 9.5 MEDICAL_EXPLANATION

```text
请结合当前问题、患者相关背景和提供的实际结果，解释这些数值或发现意味着什么，以及它们之间是否支持、矛盾或仍不明确。核对输入已有的脑区、单位、示踪剂、参考区、处理条件和质量信息；已有参考资料时说明适用性。没有依据的正常范围或阈值不补造，但仍解释现有事实的一般意义及限制。可以提出进一步核查的问题，不执行工具，不给患者最终AD/MCI/CN分类。返回中文 JSON：answer、used_results、supporting_relations、conflicting_relations、unresolved_questions。
```

附加 user JSON：question、白名单 clinical、所选 result（已去路径和 all_measurements）。

### 9.6 FINAL_DECISION

```text
根据当前病例的真实资料、已完成调查和有效解释，给出当前证据最支持的AD、MCI或CN暂定预测。分别表达临床阶段、AD病因依据、支持与冲突、可信程度及缺失限制。逐项引用实际使用的关键结果，保留重要脑区数值和单位；说明实际调查中哪些发现促使进一步检查、后续结果如何支持或改变判断。部分资料缺失时仍依据现有实质证据给出受限的暂定预测，不能把缺失当作正常。不得把未执行的检查写进过程，也不根据固定CDR映射替代综合分析。返回中文 JSON：final_class、clinical_stage、etiologic_impression、biomarker_summary、confidence、key_findings、supporting_results、conflicting_results、diagnostic_reason、limitations。
```

附加 user JSON：case、clinical、全部安全结果、assessment、open_questions、全部 history、stop_reason。

### 9.7 CONTEXT_SUMMARY

```text
为下一轮调查整理已经发生的历史。保留当前问题、结果支持与冲突、失败原因、尚未解决事项和可回查的结果编号。合并重复叙述，不创造新事实，不改变已有判断。准确数值和单位由程序提供的结果表保留，不在摘要中重新计算。返回中文 JSON：summary、open_questions、important_result_ids。
```

该 purpose 已配置 Baichuan 路由和 4096 token 阶段上限，但当前主工作流没有调用点，也没有为它定义实际输出 Schema，因此它现在是预留能力，不是运行步骤。

### 9.8 模型输出修复提示如何传递

若模型 JSON、Schema 或语义校验失败，最多修复 2 次。system prompt 不变，user payload 追加：

```json
{
  "previous_output_error": {
    "code": "<稳定错误码>",
    "message": "<最多保留 1000 字符>"
  },
  "repair_attempt": 1
}
```

第二次修复的 `repair_attempt` 为 2。修复不是把无效原文整段回传，只回传错误码和截断后的错误说明。

## 10. 输入/输出上限与 token 预算

### 10.1 必须先区分四种“上限”

1. checkpoint/需求目标：模型架构希望支持的窗口。
2. verified effective：当前硬件和服务配置允许预算器使用的窗口。
3. model output limit：模型角色自身允许的最大生成数。
4. stage output limit：某个 Agent 阶段为了结构化任务设置的更小生成上限。

真正请求使用第 2、3、4 项再结合当前输入动态计算，不能把 131072 目标直接当作每次可用输入或输出。

### 10.2 文本模型公式

```text
message_tokens = tokenizer.apply_chat_template(system + user, add_generation_prompt=True)
schema_tokens  = tokenizer.encode(canonical_bounded_schema)
complete_input = message_tokens + schema_tokens
remaining      = verified_window - complete_input - 512
max_tokens     = min(stage_limit, model_output_limit, remaining)
```

如果 `remaining < 1`，请求在调用模型前以 `CONTEXT_LIMIT_EXCEEDED` 失败。生成后不做硬截断，正常 EOS 可以提前结束。服务端重试会重新计算预算。

只有在已经超窗时，服务端才尝试：

1. 删除重复的 processing/derived_artifacts/registrations/prompt/response 元数据；
2. 删除数组中的完全相同记录。

它不会静默丢弃 ROI 数值、QC、引用和比较关系。仍不够则失败。

### 10.3 当前模型最大值

| 模型 | 负责阶段 | checkpoint/目标总窗口 | 当前预算窗口 | 模型输出上限 | 当前阶段实际最大输出 | 至少留 1 token 输出时的 complete_input 绝对上限 |
|---|---|---:|---:|---:|---:|---:|
| Baichuan-M2-32B | BACKGROUND、PLANNER、REFLECTION、FINAL、预留 SUMMARY | 131072 | **65536** | 131072（配置值，仍受窗口限制） | 4096；FINAL 为 8192 | **65023** |
| MedGemma-27B | MEDICAL_EXPLANATION | 131072 | **131072** | 8192 | 8192 | **130559** |
| Hulu-Med-14B | HULU_OBSERVATION | 40960 position | **40960** | 8192 | 客户端 task 上限 **4096** | **40447 processed tokens** |

上表最后一列已扣除当前 512 safety margin 和最低 1 token 输出：

- Baichuan：65536 - 512 - 1 = 65023；
- MedGemma：131072 - 512 - 1 = 130559；
- Hulu：40960 - 512 - 1 = 40447。

对文本模型，65023/130559 指 `message_tokens + schema_tokens`，所以纯消息可用量还要减去该阶段 Schema token 数。若要求拿满阶段输出：

| 模型/阶段 | 满额输出 | complete_input 必须不超过 |
|---|---:|---:|
| Baichuan BACKGROUND/PLANNER/REFLECTION/SUMMARY | 4096 | 60928 |
| Baichuan FINAL_DECISION | 8192 | 56832 |
| MedGemma MEDICAL_EXPLANATION | 8192 | 122368 |
| Hulu HULU_OBSERVATION | 4096 | 36352 processed tokens |

### 10.4 验证口径

- Baichuan checkpoint 声明 131072，但单张 RTX 5880、0.90 GPU memory 下启动 131072 因 KV cache 不足失败；65536 已完成启动和真实请求验证。
- MedGemma 的 131072 服务已启动并完成短 EOS 请求，但尚未做接近窗口上限的内容压力测试。
- Hulu 已验证 processor 限制从旧 16384 提升到 40960、真实视觉 token 计数和短生成，但尚未完成接近 40960 的压力测试以及 64/32 切片 OOM 回退实测。
- 历史 `TOKEN_WINDOW_VALIDATION_20260915.md` 的 Hulu 示例用 256 margin；当前配置和 admin 生成的服务器环境使用 **512**，应以本文公式为准。

### 10.5 各阶段 token 与字段输出限制

| 阶段 | 模型 | token 输出上限 | JSON 字段主要上限 |
|---|---|---:|---|
| BACKGROUND | Baichuan | 4096 | background 24x800；questions 24x500 |
| PLANNER_STEP | Baichuan | 4096 | assessment 2400；questions 24x800；actions 2；每 action question/reason 1200，inputs 32 |
| REFLECTION | Baichuan | 4096 | reason 2400；unresolved 24x800；suggested 8x800 |
| CONTEXT_SUMMARY | Baichuan | 4096 | 当前未接线；若未来接线，无界 string/array 会默认补 4096 字符/64 项 |
| MEDICAL_EXPLANATION | MedGemma | 8192 | answer 5000；used_results 32；三类关系各 24x800 |
| HULU_OBSERVATION | Hulu | 4096 | answer 5000；findings 32x1000；used_inputs 4x256；limitations 24x1000 |
| FINAL_DECISION | Baichuan | 8192 | clinical 1200；etiology 2400；findings 32x1200；support/conflict 各 64；reason 6000；limits 32x1200 |

任意 Schema 中没有显式 `maxLength` 的普通 string 会由远端补为 4096 字符；没有显式 `maxItems` 的 array 补为 64 项。带 enum、const、pattern 的 string 不补 `maxLength`。这限制的是 JSON 值形状，不等于 token 预算。

### 10.6 Wire contract 与文件限制

| 项目 | 上限 |
|---|---:|
| 结构化请求 messages | 1..16；当前客户端固定 2 |
| purpose | 1..64 字符 |
| temperature | 0..1；当前 0.1 |
| Hulu 单 task prompt | 12000 字符 |
| Hulu 单 task 图像输入 | 最多 4 |
| Hulu 单 batch tasks | 最多 8；当前每次只发 1 |
| Hulu wire max_output_tokens | 1..8192；当前发送 4096 |
| Quantitative inputs | 1..3 个互异模态，MRI 必须存在 |
| 单上传文件 | 4 GiB |
| 单定量作业产物累计下载 | 4 GiB |
| 上传流式块 | 4 MiB |
| 客户端普通模型 HTTP 请求 | 120 秒 |
| 客户端普通远端作业总等待 | 3600 秒 |
| 客户端定量作业总等待 | 21600 秒 |
| 远端定量引擎 | 18000 秒 |
| Hulu 单任务 | 600 秒；batch 等待为任务数 x 600 + 30 |

本地工具结果没有统一 token 或字节上限；完整 ROI 表可以落盘，但进入模型上下文时会被投影或移除。

## 11. 预算、停止、失败和重试的精确语义

### 11.1 三类预算

- rounds：每进入一次 Planner 循环占 1，最大 48。
- tool_calls：每个动作先占 1；符合瞬态条件的每次重试再占 1，最大 64。
- reflection_calls：每次实际 Reflection 模型逻辑调用占 1，最大 4。

`max_case_seconds=null` 表示默认没有病例总时长上限。模型调用超时、作业超时、工具自身超时仍各自生效。

### 11.2 model_calls 的含义

`model_calls` 在 `StructuredModelGateway.generate` 开始时加 1，因此包括 Baichuan 和 MedGemma 的每次修复生成，但：

- 不包括 Hulu batch；
- 不包括远端 vLLM 发生 transport error 后的服务器内部一次恢复重试；
- 不包括纯本地和定量工具。

所以它不应该被解释为 GPU 总推理次数。

### 11.3 停止原因

常见停止原因包括 Planner 给出的 stop_reason、`ROUND_BUDGET_EXHAUSTED`、`TOOL_CALL_BUDGET_EXHAUSTED`、`CASE_TIME_BUDGET_EXHAUSTED`、Reflection reason。即使调查因预算停止，只要有实质结果，仍会尝试 Final Decision，并在结果中标为受限。

### 11.4 模型修复和工具重试是两层机制

- 模型修复：JSON/Schema/语义错误，最多 2 次；每次重新生成并计入 model_calls。
- 工具重试：网络断开、HTTP/作业/Hulu 超时等瞬态错误，默认 1 次；计入 tool_calls。
- 远端服务内部恢复：vLLM transport error 时重启对应模型后重发 1 次；不改变客户端计数。

正式配置不提供确定性诊断 fallback。最终模型失败就是病例 FAILED。

## 12. 输出目录和审计文件

```text
outputs/<run_name>/
  run.log
  startup_check.json
  manifest_check.json              # batch
  summary.csv                      # batch，每病例后原子更新
  cases/<case>__<visit>/
    input.json
    input_manifest.json
    resolved_config.json
    skill_registry.json
    background.json
    state.json
    files.json
    history.jsonl
    reflection.json
    result.json
    report.md
    run.log
    steps/
      round_NNN_planner.json
      round_NNN_reflection.json
      action_NNN/
        request.json
        attempts.json
        response.json
        status.json
      model_NNN_<purpose>/
        request.json
        response.json
        status.json
    measurements/
      result_NNN.json
      result_NNN.csv
    images/
      view_NNN.png
    tool_artifacts/
      remote_quantitative/<REQ_...>/*
```

若病例在预检前失败，应用仍会补齐最小 `input_manifest/resolved_config/skill_registry/background/reflection/state/files/result/report`，让失败可审计。批量中单病例失败不会中断后续病例。

## 13. 当前实现中必须知道的非直觉点

1. 旧 `ADAGENT_COMPLETE_TECHNICAL_GUIDE.md` 与 `ADAGENT_WORKFLOW_AUDIT.md` 是历史资料，不能据此推断当前工具数量或固定阶段。
2. `CONTEXT_SUMMARY`、`summarize_at_input_fraction` 已配置但未接入主循环。
3. `reflection_interval_rounds` 未被读取；Reflection 是事件触发。
4. `batch.concurrency` 未被读取；批量当前始终串行。
5. `batch.continue_on_case_error` 未作为分支读取，但实现本身始终逐病例隔离并继续。
6. `batch.auto_resume_by_fingerprint=false` 与行为一致；当前没有任何自动续跑代码。
7. `background.source` 未决定执行路径；真正开关是 `background.generate_per_case`。
8. `clinical.read.sections` 已注册但实现未使用。
9. `hulu.observe.regions/target_laterality` 已注册但当前只通过 Planner 的自然语言 question 间接表达。
10. 工具目录的 availability 只看 required modalities 和后端，是粗筛；动作校验仍可能因引用、模态组合或模式参数失败。
11. `model_calls` 不等于全部模型物理推理次数。
12. `biomarker_summary` 和 `confidence` 的业务形状较宽，分别只是 object、number|string。
13. 当前默认 run_name 采用时间到微秒；显式同名目录不会覆盖，而是创建时报错。
14. 当前目录不是有效 Git worktree；不能依赖 Git 历史来判断文档版本。

## 14. 运行与验证

```powershell
F:\ADAgent\.venv\Scripts\python.exe F:\ADAgent\main.py --mode single
F:\ADAgent\.venv\Scripts\python.exe F:\ADAgent\main.py --mode batch
```

服务器环境变量应由当前配置生成，避免 Python 默认值与 YAML 漂移：

```powershell
F:\ADAgent\.venv\Scripts\python.exe -m scripts.remote_runtime_admin print-env
F:\ADAgent\.venv\Scripts\python.exe -m scripts.remote_runtime_admin status
```

本地确定性验证：

```powershell
F:\ADAgent\.venv\Scripts\python.exe -B -m scripts.verify_dynamic_workflow
F:\ADAgent\.venv\Scripts\python.exe -B -m scripts.verify_dynamic_details
F:\ADAgent\.venv\Scripts\python.exe -B -m scripts.verify_workbench_integration
F:\ADAgent\.venv\Scripts\python.exe -B server\verify_dynamic_token_budget.py
```

这些检查证明合同与预算代码的一致性，不替代真实 GPU、checkpoint、FastSurfer、ANTs、ROI 参考和临床验收。模型服务 `/status` 中出现目标窗口，也不等于完成了接近窗口上限的压力测试。

## 15. 最终理解

这个项目的核心不是“让一个大模型直接看完所有数据并诊断”，而是把职责拆开：

- Baichuan 决定下一步调查和最终综合；
- 注册表限制它能做什么；
- 本地/定量工具产生可追溯事实和测量；
- Hulu 只负责视觉观察；
- MedGemma 只负责解释已有结果；
- CaseState 把每轮输入输出连成可回查的证据链；
- Reflection 防止过早结束或无意义循环；
- JSON Schema、result/image 引用校验、token 预算和 GPU 排他锁共同约束执行。

因此，最终分类的可信度不来自某一个 prompt，而来自“受限动作选择 -> 真实工具结果 -> 状态回灌 -> 冲突检查 -> 引用受控的最终综合”这一整条链路。
