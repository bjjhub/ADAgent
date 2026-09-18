# ADAgent 全流程输入、处理、输出与工具调用说明

## 1. 文档目的

本文说明 ADAgent 整个项目在处理一个病例时的完整运行过程，包括每一步接收什么输入、执行什么逻辑、调用什么模型或工具、得到什么输出、如何判断是否继续、如何形成 AD/MCI/CN 暂定分类、如何处理错误，以及最终会保存哪些文件。本文描述的是项目整体逻辑，不是某一个具体病例的运行记录。

本文是自包含文档：正文直接展开系统中关键数据结构、字段、状态、模型输入、模型输出、工具输入和工具输出。文中提到的 JSON 文件只是说明程序会把同样内容保存到哪里，不要求读者另外打开这些文件才能理解流程；动态生成的病例数值用明确的字段模板表示，不用“详见某文件”代替内容。

ADAgent 的定位是研究用途的动态调查 Agent，不是临床确诊系统，也不是把所有检查固定执行一遍的流水线。系统根据当前病例已经拥有的临床、MRI、Aβ-PET、FDG-PET 资料，动态决定下一步最值得做什么；每次取得新结果后重新判断，直到证据足够、没有更多可获取信息、出现连续无进展，或达到预算上限。

## 2. 总体链路

```text
程序启动
  → 加载和校验配置
  → 创建本次运行目录
  → 检查依赖、工具注册表、模型服务和远端定量路由
  → 加载单病例或批量病例
  → 精确选择临床记录和影像输入
  → 剔除标签字段并建立输入清单
  → 创建病例状态 CaseState
  → 把影像注册成 image_* 引用
  → 生成当前病例可用的工具目录
  → 准备研究背景和调查原则
  → 进入动态 Planner 循环
       → 构造本轮上下文
       → 调用 Baichuan Planner
       → 校验模型 JSON 和动作语义
       → 必要时要求 Planner 修复输出
       → 检查是否为重复动作
       → 执行本地工具、远端定量、Hulu 或 MedGemma
       → 生成 result_* 并立即写回病例状态
       → 判断本轮是否得到新证据或冲突
       → 必要时调用 Reflection
       → 决定继续调查或结束
  → 调用 Baichuan Final Decision
  → 校验最终引用和分类结构
  → 生成 result.json
  → 确定性渲染 report.md
  → 保存完整审计文件
```

## 3. 第一步：程序启动

### 3.1 入口

唯一运行入口是：

```text
F:\ADAgent\main.py
```

单病例运行命令：

```powershell
F:\ADAgent\.venv\Scripts\python.exe F:\ADAgent\main.py --mode single
```

批量运行命令：

```powershell
F:\ADAgent\.venv\Scripts\python.exe F:\ADAgent\main.py --mode batch
```

也可以通过 `--run-name` 指定本次运行目录名称。没有指定时，程序使用当前时间生成名称。

### 3.2 输入

- 命令行参数 `--mode`，可选 `single` 或 `batch`。
- 命令行参数 `--run-name`，可选。
- 项目根目录下的 YAML 配置。

### 3.3 处理

程序调用配置加载器，解析所有配置，创建 `ADApplication`，然后在输出根目录下创建一个全新的运行目录。运行目录必须不存在，避免覆盖已有结果。

### 3.4 输出

- 一个新的运行目录：`outputs/<run_name>`。
- 顶层运行日志：`outputs/<run_name>/run.log`。
- 后续启动检查文件：`outputs/<run_name>/startup_check.json`。

## 4. 第二步：配置加载与校验

### 4.1 配置加载顺序

系统依次加载：

```text
config/settings.yaml
config/models.yaml
config/tools.yaml
config/paths.yaml
config/single_case.yaml
config/batch.yaml
config/prompts.yaml
config/regions.yaml
config/display.yaml
```

后加载配置会深度覆盖先加载配置中的同名字段。所有相对路径都按照项目根目录 `F:\ADAgent` 解析，而不是按照终端当前目录解析。

### 4.2 输入

- 运行模式和工作流预算。
- 模型地址、路由、窗口、输出上限和远端运行时配置。
- 十个工具的注册信息和参数 Schema。
- 单病例或批量输入路径。
- 临床字段白名单和列名映射。
- 提示词、脑区别名、复合脑区和显示参数。

### 4.3 处理

配置加载器检查：

- 模式是否合法。
- 工具后端是否为已支持的后端。
- 启用模型时是否存在模型服务地址。
- 结构化输出策略是否为 `STAGE_AWARE`。
- token 窗口、安全余量和阶段上限是否合法。
- 远端 GPU、FastSurfer、ANTs、ROI95、license、profile 等路径是否完整。
- Hulu、Baichuan、MedGemma 的窗口和输出配置是否有效。
- 工具参数 Schema 是否符合注册表要求。

写入 `resolved_config.json` 时，字段名包含 secret、password、token、api_key、credential 的值会被脱敏，普通窗口、预算和模型配置仍保留，便于审计。

### 4.4 输出

- 内存中的统一配置对象。
- 每个病例目录中的脱敏配置快照 `resolved_config.json`。
- 配置错误时抛出 `ConfigError`，病例或整个运行停止，不会带着非法配置继续执行。

## 5. 第三步：启动检查

### 5.1 输入

- 已合并配置。
- Python 环境。
- 工具注册表。
- 远端模型和定量服务配置。

### 5.2 处理

应用检查：

1. PyYAML 是否可用。
2. 工具注册表是否可以加载，以及工具数量是否正确。
3. 若使用 `remote_quantitative`，是否启用了 `workbench_remote` 模型控制面和服务地址。
4. 若使用 `command_service`，是否配置了可执行命令。
5. 模型服务的 health 和 status 是否可访问。
6. 控制面是否能报告可用模型、当前活动模型、模型健康状态和 GPU 编号。

### 5.3 输出

`startup_check.json` 中记录每项检查的名称、状态、严重级别和配置位置。

只要存在 `BLOCKING` 检查，程序返回启动失败，不进入病例循环。非阻断提示不会停止运行。

## 6. 第四步：选择单病例或批量病例

### 6.1 单病例模式

输入来自 `config/single_case.yaml`，包括：

- `case_id`
- `visit_id`
- 临床表路径
- MRI 路径
- Aβ-PET 路径
- FDG-PET 路径
- 临床记录选择条件

系统构造一个 `CaseSpec` 后直接运行该病例。

### 6.2 批量模式

输入来自 `config/batch.yaml` 指定的病例清单。系统先校验每一行，生成 `manifest_check.json`。非法行记为 `MANIFEST_FAILED`，合法病例逐例串行运行。

当前批量实现特点：

- 实际串行处理，不读取并发参数进行并发调度。
- 一个病例失败不会阻止后续病例。
- 每完成一个病例就原子更新 `summary.csv`。
- 当前没有按输入指纹自动续跑。

### 6.3 输出

- 单病例：返回该病例的最终结果。
- 批量：生成 `summary.csv`，包括病例、访视、候选分类、诊断理由、运行状态、缺失信息、错误原因、耗时和结果路径。

## 7. 第五步：病例输入预检

### 7.1 临床记录输入

临床记录可以来自 CSV 或 Excel。系统按照病例配置中的列名和值选择唯一记录。

当前允许进入工作流的字段包括：

- 年龄、性别、教育年限。
- MMSE、MoCA、global CDR、FAQ、NPI-Q、GDS。
- APOE 两个等位基因。
- 临床日期和访视日期。
- Aβ 和 FDG 示踪剂。
- 允许的临床文本。

配置中的字段映射会把源列名转换为规范名称，例如 `age_at_t1` 转换为 `age_at_visit`。

诊断标签、研究分组、风险目标等字段即使存在于临床表中，也不会进入 Agent 上下文，防止标签泄漏。

### 7.2 影像输入

系统分别解析 MRI、Aβ-PET、FDG-PET：

- 如果配置的是文件，检查文件是否存在。
- 如果配置的是目录，按照模态匹配规则寻找唯一文件。
- 多个候选或找不到文件时记录输入问题。
- 可用文件记录绝对路径和文件大小。

### 7.3 输出

系统生成：

- `input.json`
- `input_manifest.json`

其中记录病例、访视、临床来源、允许使用的字段、被排除的标签字段、各模态状态、路径、文件大小、缺失模态、预检问题和输入错误。

缺失模态不会自动解释为阴性。部分输入可用时，系统可以继续运行，但最终状态通常会带限制。

## 8. 第六步：建立 CaseState

### 8.1 输入

- 预检后的临床记录。
- 可用影像文件。
- 病例和访视标识。

### 8.2 处理

系统创建 `CaseState`，初始保存：

- 病例 ID 和访视 ID。
- 白名单过滤后的临床事实。
- 初始开放问题：“现有资料最支持哪一类临床阶段与病因判断？”
- 空的结果列表。
- 空的动作历史。
- 空的当前 assessment。
- 轮数、工具调用、Reflection、模型调用计数器。

每个可用影像通过 `state.add_file` 注册为普通引用，例如：

```text
image_001
image_002
image_003
```

文件索引同时记录模态、来源类型、用途和实际本地路径。Planner 只接收文件引用和必要元信息，不直接接收 Windows 文件路径。

### 8.3 输出

- `state.json`
- `files.json`
- 后续追加的 `history.jsonl`

每次工具动作完成后都会立即保存状态，降低中途失败时丢失全部进度的风险。

## 9. 第七步：生成当前病例的工具目录

### 9.1 输入

- 当前病例已有模态。
- 临床资料是否存在。
- 已启用的执行目标。
- `config/tools.yaml` 中的工具注册表。

### 9.2 处理

系统只把当前条件下可以使用的工具暴露给 Planner。例如没有 MRI 时，要求 MRI 的定量工具不会处于可执行状态；没有远端模型时，依赖 Hulu 或 MedGemma 的工具也不能正常使用。

### 9.3 输出

`skill_registry.json`，包含：

- 注册表版本。
- 已启用执行目标。
- Planner 当前可以看到的工具。
- 每个工具的用途、所需模态、输入限制、参数 Schema 和复用规则。

## 10. 第八步：准备研究背景

### 10.1 输入

- 当前配置中的医学目标、调查维度和限制。
- 当前可用模态。

### 10.2 处理

当前配置使用固定研究背景，不为每个病例额外调用模型生成指南。背景要求调查：

- 临床认知与日常功能阶段。
- MRI 结构性神经退行证据。
- Aβ 病理证据及示踪剂、参考区和 QC。
- FDG 代谢模式及配准、参考区和 QC。
- 跨模态支持、冲突、替代解释和缺失信息。

### 10.3 输出

`background.json`，供每轮 Planner 使用。

## 11. 第九步：进入动态 Planner 循环

当前实际配置为：

| 项目 | 当前值 |
|---|---:|
| 最大 Planner 轮数 | 16 |
| 最大工具尝试次数 | 24 |
| 每轮最大动作数 | 2 |
| 最大 Reflection 次数 | 2 |
| 连续无进展触发复核 | 2 轮 |
| 模型输出修复次数 | 1 |
| 瞬态错误额外重试次数 | 1 |
| 病例总时间上限 | 未设置 |

每进入一次循环，rounds 计数加一。工具尝试不论成功或失败都会占用工具预算。

## 12. 第十步：构造本轮 Planner 输入

### 12.1 输入

上下文构造器从 CaseState 和配置中收集：

- 当前调查任务。
- 研究背景。
- 临床事实。
- 最近产生的结果。
- 与当前问题相关的较早结果。
- 所有结果的轻量索引。
- 文件索引。
- 上一轮 assessment。
- 当前开放问题。
- 最近三轮完整历史。
- 更早历史的确定性摘要。
- 当前可用工具及其 Schema。
- 剩余轮数、工具调用数和 Reflection 次数。

### 12.2 大结果处理

定量工具可能返回完整 ROI 表。完整表会保存到磁盘和结果内容中，但不会全部塞给 Planner。Planner 上下文主要保留：

- 当前已选择的 measurements。
- `complete_measurement_count`。
- 可用脑区索引。
- 参考配置、QC 和限制摘要。

如果 Planner 需要其他脑区或字段，应调用 `results.read` 精确回读，而不是要求重新计算影像。

### 12.3 输出

一个结构化 Planner payload，随后作为 `PLANNER_STEP` 模型请求发送。

## 13. 第十一步：调用 Baichuan Planner

### 13.1 输入

- Planner system prompt。
- 本轮结构化上下文。
- Planner 输出 JSON Schema。

### 13.2 输出要求

Planner 必须返回：

- `assessment`：对当前证据的阶段性判断。
- `open_questions`：仍未解决的问题。
- `decision`：只能为 `ACT` 或 `FINISH`。
- `actions`：ACT 时包含 1 至 2 个动作，FINISH 时必须为空。
- `stop_reason`：结束原因。

每个动作必须包含：

- `tool`
- `question`
- `inputs`
- `parameters`
- `reason`

同一轮中的两个动作必须互不依赖。如果第二个动作依赖第一个动作刚产生的结果，必须留到下一轮。

### 13.3 模型传输

客户端把请求提交给远端控制面。远端使用 Baichuan 的真实 tokenizer 对完整 chat template 计数，并单独计算 JSON Schema token，然后按照以下原则计算最大输出：

```text
剩余窗口 = 模型有效窗口 - 消息 token - Schema token - 安全余量
max_tokens = 阶段上限、模型输出上限、剩余窗口三者的最小值
```

Planner 当前阶段输出上限为 4096 token。Schema 通过 guided JSON 交给 vLLM，强制生成结构化 JSON。

### 13.4 输出文件

每次模型调用保存：

```text
steps/model_<序号>_planner_step/request.json
steps/model_<序号>_planner_step/response.json
steps/model_<序号>_planner_step/status.json
```

每轮最终采用的 Planner 决定保存为：

```text
steps/round_<轮数>_planner.json
```

## 14. 第十二步：校验 Planner 输出

模型返回 JSON 后，系统执行两层校验。

### 14.1 JSON Schema 校验

检查字段是否存在、类型是否正确、字符串和数组是否超过限制、动作数量是否超过当前每轮上限。

### 14.2 动作语义校验

系统检查：

- 工具是否存在并且当前可用。
- `image_*` 和 `result_*` 是否真实存在。
- `clinical.read` 的 inputs 是否为空。
- `mri.analyze` 是否恰好输入一个 MRI image。
- Aβ 定量是否具有 Aβ 输入且病例具备 MRI。
- FDG 定量是否具有 FDG 输入且病例具备 MRI。
- `results.read` 和 `roi.compare` 是否引用已有结果。
- `image.register` 是否为 PET moving 和 MRI fixed。
- `image.render` 的模式、输入数量和 result_id 是否匹配。
- `hulu.observe` 是否输入 1 至 4 个 image。
- `medgemma.explain` 是否引用 1 至 32 个真实结果。
- Planner 使用的脑区是否来自当前 available_regions 或允许的规范名称。

### 14.3 修复机制

若结构或语义错误，系统不执行错误动作，而是把以下内容加入新的 Planner 请求：

- 上一次输出。
- 错误代码。
- 错误信息。
- 当前修复次数。

当前允许一次修复。修复仍失败时，病例按模型调用失败处理。

## 15. 第十三步：动作去重与复用

### 15.1 输入

经过校验的工具名、inputs 和 parameters。

### 15.2 处理

系统生成动作签名。如果本次病例运行中已经存在完全相同的成功动作，并且没有 `force_rerun=true`，系统不重复执行工具，而是复用原来的 `result_id`。

`results.read` 的复用要求 result_id、regions 和 fields 相同。其他工具按相同执行参数复用。

### 15.3 输出

历史状态记为 `REUSED`，并保存复用说明。复用不会生成新结果，也不算本轮得到新证据。

## 16. 第十四步：执行十个注册工具

## 16.1 `clinical.read`

执行位置：本地。

输入：

- inputs 必须为空。
- `fields` 最多 32 个。
- `sections` 最多 12 个，但当前实现尚未实际使用 sections。

处理：从 CaseState 中读取已经允许进入系统的临床字段。

输出：

- 已存在的临床事实。
- 缺失字段列表。
- `PASS` 或 `NOT_AVAILABLE`。

不会执行诊断，不会从外部数据库补充病史。

## 16.2 `mri.analyze`

执行位置：远端定量 worker。

输入：

- 恰好一个 MRI `image_*`。
- 最多 24 个关注脑区。
- 可选 `force_rerun`。

处理：

- 上传 MRI。
- 卸载当前大模型并取得 GPU 排他锁。
- 执行 FastSurfer 分割。
- 执行 ROI95 映射。
- 计算各 ROI 体积。
- 生成脑掩膜、去颅骨影像、分割、统计表和 QC 信息。

输出：

- MRI measurements。
- `all_measurements` 完整表。
- 可用脑区和缺失脑区。
- 体积数值和单位。
- QC。
- 派生文件及新 `image_*` 引用。
- `result_*`。

它返回测量，不自动判断萎缩或 AD。

## 16.3 `abeta.quantify`

执行位置：远端定量 worker。

输入：

- 至少一个 Aβ-PET image。
- 病例必须具备 MRI，可同时显式传入 MRI image。
- 最多 24 个关注脑区。
- Aβ 独立参考配置，例如 `ABETA_WHOLE_CEREBELLUM_SUVR_V1`。
- 可选 `force_rerun`。

处理：

- 上传 MRI 和 Aβ-PET。
- 执行 MRI 分割和 ROI95。
- 使用 ANTs 把 PET 配准到 MRI。
- 应用 Aβ 的参考区配置。
- 计算 ROI 原始摄取、参考均值和 SUVR。
- 生成配准影像、变换矩阵、参考掩膜、SUVR map、统计表和 QC。

输出：

- Aβ-PET measurements 和完整 ROI 表。
- 参考区域、参考均值和 profile ID。
- 配准和定量 QC。
- 派生文件及 `image_*`。
- `result_*`。

不会提供年龄匹配正常范围，也不会仅凭 SUVR 自动判阳性。

## 16.4 `fdg.quantify`

执行位置：远端定量 worker。

输入：

- 至少一个 FDG-PET image。
- 病例必须具备 MRI。
- 最多 24 个关注脑区。
- FDG 独立参考配置，例如 `FDG_WHOLE_CEREBELLUM_SUVR_V1`。
- 可选 `force_rerun`。

处理过程与 Aβ-PET 类似，但使用独立的 FDG 参考规则，不能把两种 PET 的 profile 混用。

输出：

- FDG 原始摄取、SUVR、完整 ROI 表。
- 参考区和参考均值。
- 配准文件、SUVR map 和 QC。
- `result_*`。

不会在缺少经过验证的正常范围时自动把数值判为低代谢。

## 16.5 `results.read`

执行位置：本地。

输入：

- 必填 `result_id`。
- 最多 32 个脑区。
- 最多 32 个字段，例如 `volume_ml`、`volume_mm3`、`mean_value`、`suvr_value`、`qc`。

处理：从已有结果的 selected measurements 或 `all_measurements` 中精确过滤需要的行。

输出：

- 所请求的测量行。
- 单位、QC、参考配置和来源结果。
- 缺失脑区和缺失字段。
- 新的读取结果 `result_*`。

它不重新运行 FastSurfer 或 ANTs，也不查询正常数据库。

## 16.6 `roi.compare`

执行位置：本地。

输入：

- 一个已有 `result_id`。
- 恰好两个脑区。
- 一个指标：volume_ml、volume_mm3、mean_value 或 suvr_value。
- 一个运算：DIFFERENCE 或 RATIO。

处理：确认两个操作数来自同一结果、指标定义和单位一致，RATIO 时分母不能为零。

输出：

- 两个操作数。
- 差值或比值。
- 单位和来源。
- QC/限制。

它只计算，不判断差异是否异常。

## 16.7 `image.register`

执行位置：远端定量 worker。

输入：

- `moving`：Aβ-PET 或 FDG-PET image。
- `fixed`：MRI image。
- 最多 300 字符的配准目的。
- 可选 `force_rerun`。

处理：执行或复用 PET→MRI 配准。当前病例级定量 bundle 可能已经包含配准结果。

输出：

- 已配准 PET。
- 仿射矩阵。
- 变换清单。
- 配准 QC。
- 新文件引用和 `result_*`。

## 16.8 `image.render`

执行位置：本地。

支持模式：

- `slices`
- `roi_crop`
- `label_overlay`
- `registered_overlay`
- `suvr_map`
- `roi_value_map`
- `roi_chart`

输入可能包括：

- 一个或多个 image。
- result_id。
- 脑区。
- 指标和单位。
- 真实参考均值。
- 色阶。
- 最多三个切片索引。

处理：根据模式生成 PNG。SUVR 图必须使用真实定量记录中的参考均值，不能凭显示颜色生成数值。

输出：

- PNG 文件。
- 显示参数和说明。
- 新的 image 引用。
- `result_*`。

## 16.9 `hulu.observe`

执行位置：Hulu-Med 视觉模型。

输入：

- 1 至 4 个原始或派生 image。
- Planner 的具体视觉问题。
- 每张影像的模态、用途、方向、来源和显示信息。
- 可选关注脑区和左右侧。

处理：

- 客户端上传影像，服务器分配随机文件 ID。
- 当前一次提交一个视觉任务。
- Hulu processor 展开 NIfTI 切片和文本后计算真实多模态 token。
- 默认最多使用 64 个切片，OOM 时可以回退到 32 个切片。
- 模型围绕指定问题观察结构、分布、左右差异、配准或分割问题。

输出：

- `answer`
- `findings`
- `used_inputs`
- `limitations`
- `result_*`

Hulu 不负责精确体积或 SUVR，也不输出最终 AD/MCI/CN 分类。

## 16.10 `medgemma.explain`

执行位置：MedGemma。

输入：

- 1 至 32 个已经存在的 `result_id`。
- 当前临床事实。
- 需要解释的问题。
- 明确说明没有经过验证参考时不得擅自判异常。

处理：解释实际测量的医学意义、参考条件、支持关系、冲突和限制。

输出：

- `answer`
- `supporting_relations`
- `conflicting_relations`
- `unresolved_questions`
- `used_results`
- `result_*`

MedGemma 没有外部检索能力。模型记忆中的阈值不能自动视为本病例已验证阈值。它不运行影像算法，也不负责最终分类。

## 17. 第十五步：远端定量的内部过程

### 17.1 客户端输入

- Planner 选中的 `image_*`。
- 操作类型：MRI_ANALYZE、ABETA_PET_QUANTIFY、FDG_PET_QUANTIFY 或配准。
- reference_profile。
- 请求脑区。
- 随机 request_id。

### 17.2 文件传输

客户端把本地文件流式上传，远端返回随机 `file_*`。请求中不包含 Windows 路径。

### 17.3 GPU 调度

模型推理和定量计算共用 GPU0 排他锁。执行定量前，控制面停止当前 Baichuan、MedGemma 或 Hulu 进程，等待显存释放，然后运行影像计算。

### 17.4 计算

当前部署的 Workbench imaging engine 只公开病例级执行入口，因此：

- 能应用 Planner 选择的输入模态。
- 能应用指定参考 profile。
- 不能保证只计算请求的几个脑区。
- 不能只运行单个内部阶段。
- 不能跨远端作业注入上一作业的 FastSurfer 产物。

因此 MRI、Aβ-PET、FDG-PET 独立作业可能重复执行 MRI 相关预处理。结果中的 `execution_scope` 会记录哪些范围真正应用、哪些范围没有应用。

### 17.5 输出传输

远端把产物路径转换成随机 `artifact_*`，客户端鉴权下载到：

```text
tool_artifacts/remote_quantitative/<request_id>/
```

下载后登记进 `files.json`，得到新的 `image_*` 引用。

## 18. 第十六步：动作状态与结果回灌

### 18.1 工具状态判定

若工具内容状态为以下之一，动作记为 `FAILED`：

```text
FAILED
ERROR
BLOCKED
NOT_AVAILABLE
```

其他状态，包括 `PASS` 和 `REVIEW_REQUIRED`，动作记为 `COMPLETED`。`REVIEW_REQUIRED` 不等于医学正常，只表示计算完成但需要后续审查。

### 18.2 输出

每个真实动作生成目录：

```text
steps/action_<序号>/request.json
steps/action_<序号>/response.json
steps/action_<序号>/attempts.json
steps/action_<序号>/status.json
```

同时生成新的 `result_*`，内容包括：

- 工具名。
- 问题。
- 输入引用。
- 状态。
- 结果内容。
- QC。
- 限制。

随后立即更新：

- `state.json`
- `history.jsonl`
- `files.json`

## 19. 第十七步：判断本轮是否有进展

系统从成功结果提取证据键，可能包括：

- 模态。
- 脑区。
- 指标。
- 数值和单位。
- 新解释。
- 支持或冲突关系。

如果本轮产生以前没有的证据键，视为有进展，连续无进展计数清零。只复用旧结果、重复读取相同值或未产生新信息时，视为无进展。

若 MedGemma 或其他结果产生明确 `conflicting_relations`，可触发重要冲突 Reflection。

## 20. 第十八步：Reflection

### 20.1 触发条件

Reflection 是事件触发，不是固定间隔触发。当前可能触发于：

- Planner 请求 FINISH，需要复核是否真的应结束。
- 新结果出现重要冲突。
- 连续两轮无新证据。
- 预算或时间导致主循环退出，但还没有完成最终复核。

`reflection_interval_rounds` 当前没有实际代码作用。

### 20.2 输入

- 触发原因。
- 当前 assessment。
- 开放问题。
- 全部结果摘要。
- 执行历史。
- 可用工具。

### 20.3 输出

- `recommendation`：CONTINUE 或 FINISH。
- `reason`：复核理由。
- `unresolved_questions`。
- `suggested_actions`。

CONTINUE 时，系统只把未解决问题合并回状态。Reflection 建议的动作不会直接执行，下一轮仍由 Planner 重新选择并通过完整校验。

FINISH 时，reason 成为主要停止原因，主循环结束。

### 20.4 输出文件

```text
steps/model_<序号>_reflection/request.json
steps/model_<序号>_reflection/response.json
steps/model_<序号>_reflection/status.json
steps/round_<轮数>_reflection.json
reflection.json
```

## 21. 第十九步：停止条件

调查可能因为以下原因停止：

- Planner 返回 FINISH。
- Reflection 返回 FINISH。
- 达到最大 Planner 轮数。
- 达到最大工具调用数。
- 达到病例时间预算。
- 连续无进展且 Reflection 后仍无新增证据。
- Reflection 次数耗尽。
- 模型或关键流程发生不可恢复错误。

常见内部停止码包括：

```text
EVIDENCE_SUFFICIENT
NO_FURTHER_ACTIONABLE_INFORMATION
NO_ADDITIONAL_EVIDENCE_AFTER_REVIEW
ROUND_BUDGET_EXHAUSTED
TOOL_CALL_BUDGET_EXHAUSTED
CASE_TIME_BUDGET_EXHAUSTED
NO_FURTHER_INFORMATION_REFLECTION_BUDGET_EXHAUSTED
```

预算结束不等于必须失败。如果已经取得实质证据，系统仍尝试 Final Decision，但最终状态会带限制。

## 22. 第二十步：Final Decision

### 22.1 输入

最终 Baichuan 模型接收：

- 病例和访视。
- 白名单临床事实。
- MRI、Aβ-PET、FDG-PET 的原始输入状态。
- 所有结果的模型安全投影。
- 当前 assessment。
- 开放问题。
- 完整动作历史。
- 停止原因。

### 22.2 判断逻辑

最终分类不是代码按 CDR 或单个 SUVR 硬映射得到。模型必须综合：

- 认知表现。
- 日常功能受损程度。
- MRI 结构测量及其 QC、单位和规范参考是否适用。
- Aβ-PET 摄取、参考区、示踪剂、配准和 QC。
- FDG-PET 代谢模式、参考区、配准和 QC。
- MedGemma 的解释是否有可靠参考支持。
- Hulu 观察是否真正回答了具体问题。
- 各模态之间是支持、冲突还是信息不足。
- 可能的替代解释。
- 缺失资料和执行限制。

系统要求：

- 只能引用真实存在的 `result_id`。
- 没有实质病例证据时不能生成 AD/MCI/CN 三分类。
- 未经输入资料验证的阈值不能当成确定性证据。
- 缺失不能写成阴性。
- 原始影像存在但未定量时，应写“已提供但尚未定量”，不能写“未提供”。
- 临床阶段和病因判断必须分开。

### 22.3 输出

Final Decision 返回：

- `final_class`：AD、MCI 或 CN。
- `clinical_stage`。
- `etiologic_impression`。
- `biomarker_summary`。
- `confidence`。
- `key_findings`。
- `supporting_results`。
- `conflicting_results`。
- `diagnostic_reason`。
- `limitations`。

Final Decision 当前阶段最大输出为 8192 token。

### 22.4 校验

程序校验：

- 分类值是否合法。
- supporting_results 和 conflicting_results 是否引用真实结果。
- 是否存在足够实质证据。
- 诊断理由和限制字段是否满足 Schema。

最终模型失败时，不使用固定规则或 CDR 映射兜底，病例直接失败。

## 23. 第二十一步：确定运行状态

### 23.1 `COMPLETED`

最终判断成功，并且没有缺失模态、未恢复失败、预算耗尽或其他限制。

### 23.2 `COMPLETED_WITH_LIMITATIONS`

最终判断成功，但存在以下任意情况：

- 缺失模态。
- 失败步骤。
- 调查因预算结束。
- 工具或模型结果包含 limitation。
- 缺少规范参考或必要临床资料。

### 23.3 `FAILED`

输入、模型、远端作业、最终综合或其他关键步骤出现不可恢复错误，未形成有效分类。

失败时不会把缺失结果解释为阴性，也不会伪造候选分类。

## 24. 第二十二步：生成最终文件

### 24.1 `result.json`

保存最终结构化结果，包括：

- 病例和访视。
- 候选分类。
- 临床阶段和病因印象。
- 生物标志物摘要。
- 关键发现。
- 支持和冲突结果引用。
- 完整诊断理由。
- 缺失信息和限制。
- 失败步骤。
- 证据指标。
- 停止原因。
- 计数器和耗时。

### 24.2 `report.md`

报告不是再次调用一个报告模型生成，而是程序从已校验的 `result.json` 确定性渲染。报告包括：

- 综合诊断正文。
- 暂定分类和依据。
- 生物标志物摘要。
- 定量指标表。
- 限制。
- 执行和恢复情况。
- 研究用途免责声明。

### 24.3 完整病例目录

典型目录如下：

```text
outputs/<run_name>/cases/<case>__<visit>/
  input.json
  input_manifest.json
  resolved_config.json
  skill_registry.json
  background.json
  state.json
  history.jsonl
  files.json
  reflection.json
  result.json
  report.md
  run.log
  steps/
  measurements/
  images/
  tool_artifacts/
```

## 25. 错误、修复和重试机制

### 25.1 模型输出修复

适用于：

- JSON 不符合 Schema。
- 动作引用不存在的文件或结果。
- 工具参数错误。
- 输入模态不匹配。

系统把错误反馈给同一阶段模型，当前最多修复一次。

### 25.2 瞬态重试

适用于可识别的连接、远端模型启动或临时服务错误。当前额外重试一次。

### 25.3 工具失败

每次尝试写入 `attempts.json`。失败动作仍进入病例状态和历史，后续 Planner 可以选择替代方案或继续处理其他证据。

### 25.4 病例隔离

批量运行中，一个病例异常会生成失败 `result.json` 和失败 `report.md`，然后继续处理其他病例。

## 26. 安全与证据边界

- Planner 不能调用任意 Python 函数或 shell，只能使用注册表中的十个工具。
- 工具参数受 JSON Schema 和语义校验约束。
- 本地路径不会直接传给远端模型服务。
- API token 不进入结果快照。
- 远端上传和产物使用随机 ID。
- 模型、Hulu 和定量作业共享 GPU 排他锁。
- 原始测量和医学解释分开保存。
- QC 通过只表示技术处理符合当前规则，不表示医学正常。
- 没有验证参考时，不应擅自判定异常或正常。
- 缺失不等于阴性。
- 最终输出仅是研究用途候选分类。

## 27. 当前实现的重要限制

1. 当前批量运行始终串行。
2. 当前没有自动按输入指纹续跑。
3. `reflection_interval_rounds` 配置没有实际调用点。
4. `CONTEXT_SUMMARY` 已有模型路由和输出上限，但当前主工作流没有实际调用点。
5. `clinical.read.sections` 已注册，但当前本地处理器不使用该参数。
6. Hulu 的 regions 和 target_laterality 主要依赖 Planner 问题文本表达。
7. 远端定量引擎是病例级入口，不能真正按阶段或少量脑区裁剪底层计算。
8. 跨远端作业不能注入已有 FastSurfer 产物，因此 PET 作业可能重复 MRI 预处理。
9. 系统没有外部医学文献或正常人数据库检索能力。
10. 模型记忆中的常见阈值必须经过输入参考资料核实后才能作为病例证据。

## 28. 一句话总结

ADAgent 的完整逻辑是：先把经过白名单和路径校验的临床及多模态影像建立为可审计病例状态，再由 Baichuan 在严格注册的十个工具中动态选择下一步，工具、远端定量、Hulu 和 MedGemma 只负责各自边界内的计算、观察或解释，每个真实结果立即保存并回灌，系统通过动作合同、结果引用、重复复用、进展检测、Reflection、token 预算和 GPU 排他调度控制整个调查，最后 Baichuan 只能基于已经存在的 `result_*` 综合临床阶段、MRI、Aβ、FDG、支持、冲突和限制形成 AD/MCI/CN 研究候选，并由程序生成结构化结果、报告和完整过程审计文件。

## 29. 完整输入数据结构

本节把病例进入系统后实际形成的输入内容直接展开。下面不是外部文件引用，而是输入清单本身包含的完整字段。

### 29.1 病例输入顶层内容

```text
case_id
  病例唯一标识，例如 sub-XXX。

visit_id
  访视标识，例如 init、baseline 或 t1。

clinical
  status
    AVAILABLE、MISSING、EMPTY_AFTER_ALLOWLIST 或 ERROR。
  source
    临床表的绝对路径。
  selected_row_count
    选择器匹配到的记录数，正常情况下为 1。
  allowed_fields_used
    实际进入系统的白名单字段列表。
  configured_field_mapping
    源表列名到规范字段名的映射。
  excluded_label_fields_present
    在源表中发现但被明确排除的标签字段。
  record
    经过映射、白名单和类型规范化后的临床事实。

modalities
  MRI
    status
    selection_rule
    path
    size_bytes
  ABETA_PET
    status
    selection_rule
    path
    size_bytes
  FDG_PET
    status
    selection_rule
    path
    size_bytes

missing_modalities
  不可用模态名称列表。

preflight_issues
  清单层面已经发现的问题。

input_errors
  临床选择或影像解析阶段产生的错误代码和说明。
```

### 29.2 临床 record 的完整允许字段

```text
age_at_visit
sex
education_years
mmse
moca
global_cdr
faq_total_score
npi_q_total_score
gds_total_score
gdscale_total_score
apoe_a1
apoe_a2
clinical_acq_date
visit_date
abeta_tracer
fdg_pet_tracer
clinical_text
```

源记录中不在这个集合内的字段不会自动进入模型。即使标签字段碰巧与白名单字段同表存在，标签字段仍会被独立排除。

### 29.3 一个完整的通用输入实例

下面只使用示意值，目的是完整展示结构，不代表任何真实病例：

```yaml
case_id: sub-example
visit_id: init
clinical:
  status: AVAILABLE
  source: F:\dataset\clinical.csv
  selected_row_count: 1
  allowed_fields_used:
    - age_at_visit
    - sex
    - mmse
    - global_cdr
    - faq_total_score
    - apoe_a1
    - apoe_a2
    - abeta_tracer
    - fdg_pet_tracer
  configured_field_mapping:
    age_at_t1: age_at_visit
    global cdr: global_cdr
  excluded_label_fields_present:
    - final_label
    - research_group
  record:
    age_at_visit: 70
    sex: F
    mmse: 27
    global_cdr: 0.5
    faq_total_score: 3
    apoe_a1: 3
    apoe_a2: 4
    abeta_tracer: 18F-AV45
    fdg_pet_tracer: 18F-fluorodeoxyglucose
modalities:
  MRI:
    status: AVAILABLE
    selection_rule: EXPLICIT_FILE
    path: F:\dataset\sub-example\mri\t1.nii.gz
    size_bytes: 9000000
  ABETA_PET:
    status: AVAILABLE
    selection_rule: EXPLICIT_FILE
    path: F:\dataset\sub-example\pet\abeta.nii.gz
    size_bytes: 3500000
  FDG_PET:
    status: AVAILABLE
    selection_rule: EXPLICIT_FILE
    path: F:\dataset\sub-example\pet\fdg.nii.gz
    size_bytes: 3000000
missing_modalities: []
preflight_issues: []
input_errors: []
```

## 30. 完整文件索引记录

每个原始或派生文件在 CaseState 中形成一条完整记录，内容如下：

```text
file_id
  image_001、image_002 等普通引用。

path
  本机真实绝对路径，只在本地状态和审计文件中保存。

modality
  MRI、ABETA_PET 或 FDG_PET。

source_kind
  ORIGINAL、DERIVED、RENDERED 等来源类型。

purpose
  原始 MRI、配准 PET、SUVR map、分割标签图、QC 预览等用途说明。

source_result_id
  如果是工具派生产物，记录产生它的 result_id。

artifact_id
  如果来自远端下载，记录随机远端 artifact 标识。

size_bytes
  本地文件大小。

metadata
  方向、显示模式、参考配置或其他附加信息。
```

Planner 获得的是 `file_id、modality、source_kind、purpose、metadata` 等安全投影，不获得本地绝对路径。

## 31. 完整 CaseState 内容

CaseState 是整个 Agent 的唯一持续状态，完整逻辑字段如下：

```yaml
case: 病例 ID
visit: 访视 ID
clinical:
  允许使用的临床事实键值对
files:
  image_001:
    modality: MRI
    source_kind: ORIGINAL
    purpose: 原始 MRI 影像
  image_002:
    modality: ABETA_PET
    source_kind: ORIGINAL
    purpose: 原始 Aβ-PET 影像
results:
  - result_id: result_001
    tool: mri.analyze
    question: MRI 结构测量与 QC
    inputs:
      - image_001
    status: COMPLETED
    content:
      工具实际返回内容
    limitations:
      工具披露的限制
assessment:
  Planner 最新阶段性判断
open_questions:
  - 仍未解决的问题
history:
  - round: 1
    action_id: action_001
    tool: mri.analyze
    question: MRI 结构测量与 QC
    reason: 为什么执行
    inputs:
      - image_001
    parameters:
      regions: []
      force_rerun: false
    result_id: result_001
    status: COMPLETED
history_summary:
  较早历史的压缩摘要
counters:
  rounds: 1
  tool_calls: 1
  reflection_calls: 0
  model_calls: 1
```

其中 `results` 和 `history` 只追加，不用新结果覆盖旧结果；assessment 和 open_questions 会随轮次更新；counters 用于预算判断。

## 32. 完整 Planner 请求内容

每轮 Planner 实际接收的业务 payload 包含以下全部字段：

```yaml
task:
  依据当前病例真实资料动态调查并形成 AD/MCI/CN 暂定分类

background:
  source: CONFIGURED 或 MODEL_GENERATED
  background:
    objective: 研究目标
    dimensions:
      - 临床认知与日常功能阶段
      - Aβ 病理证据及示踪剂、参考区和 QC
      - MRI 结构测量与 QC
      - FDG-PET 代谢测量与 QC
      - 跨模态支持、冲突、替代解释和缺失信息
    limitations:
      - 原始测量与医学解释分开保存
      - 没有验证参考时不判异常
      - 缺失不是阴性
      - 技术 QC 通过不等于医学正常
      - 研究分类不是临床确诊
  questions:
    当前背景要求回答的问题

clinical:
  当前允许进入模型的全部临床字段

latest_results:
  最近产生的结果安全投影

relevant_previous_results:
  与开放问题相关的较早结果

result_index:
  - result_id
  - tool
  - modality
  - status
  - available_regions
  - produced_metrics
  - limitation 摘要

files:
  - file_id
  - modality
  - source_kind
  - purpose
  - source_result_id
  - metadata

assessment:
  上轮阶段性判断

open_questions:
  当前未解决问题

recent_history:
  最近三轮完整动作历史

history_summary:
  更早历史的确定性摘要

available_tools:
  当前病例可用工具及其描述、模态要求、参数 Schema 和复用规则

remaining_budget:
  rounds
  tool_calls
  reflection_calls
```

外围模型请求还包含：

```text
purpose = PLANNER_STEP
model = 当前路由记录的模型名称
system_prompt = Planner 完整系统提示
payload = 上述业务内容
output_schema = Planner JSON Schema
output_policy = STAGE_AWARE
stage_max_output_tokens = 4096
temperature = 配置温度
```

## 33. Planner 完整行为约束

Planner 的系统指令可以归纳为以下完整规则：

1. 根据当前病例、已有结果和未解决问题选择下一步最有价值的调查。
2. 先说明新结果如何影响当前判断，再决定补充什么。
3. 已有测量直接使用，尚未展开的脑区或字段使用 `results.read`。
4. 需要新测量时调用定量工具。
5. 具体视觉问题交给 Hulu。
6. 数值意义、参考条件或证据关系不清楚时调用 MedGemma。
7. 每个动作必须说明问题、理由和预计新增信息。
8. 可以寻找支持证据，也必须允许核查反对证据和替代解释。
9. 不同模态不要求机械使用同一组脑区。
10. 每轮最多两个互不依赖动作。
11. 依赖当轮新结果的动作必须留到下一轮。
12. 重复读取相同数字不会得到新的正常范围。
13. 当前无法取得的信息应记为限制，不要无限重复尝试。
14. Hulu 和 MedGemma 按需要调用，不设固定顺序。
15. 没有值得继续的动作时选择 FINISH。
16. 只能使用上下文中真实存在的工具、文件、结果和参数。
17. 不得补写患者事实。
18. 只能返回符合既定字段的中文 JSON。

## 34. Planner 完整响应内容

```yaml
assessment:
  当前证据支持什么、反对什么、还不能判断什么。

open_questions:
  - 仍需要解决的问题一
  - 仍需要解决的问题二

decision:
  ACT 或 FINISH

actions:
  - tool: 工具名称
    question: 本动作回答的具体问题
    inputs:
      - image_* 或 result_*
    parameters:
      该工具 Schema 允许的参数
    reason: 为什么该动作现在最有价值

stop_reason:
  FINISH 时说明证据足够、无法继续取得信息，还是预算耗尽；ACT 时通常为空。
```

ACT 时 actions 必须有 1 至 2 项；FINISH 时 actions 必须为空。响应在执行前仍要经过动作语义校验。

## 35. 完整动作请求内容

任何实际工具动作都统一包含：

```yaml
tool: 工具名称
question: 要回答的问题
inputs:
  - 输入引用
parameters:
  工具专属参数
reason: Planner 给出的执行理由
```

工具专属参数全集如下：

| 工具 | 参数全集 |
|---|---|
| clinical.read | fields、sections |
| mri.analyze | regions、force_rerun |
| abeta.quantify | regions、reference_profile、force_rerun |
| fdg.quantify | regions、reference_profile、force_rerun |
| results.read | result_id、regions、fields |
| roi.compare | result_id、regions、metric、comparison |
| image.register | moving、fixed、purpose、force_rerun |
| image.render | mode、result_id、regions、metric、unit、reference_mean、color_min、color_max、slice_indices |
| hulu.observe | regions、target_laterality |
| medgemma.explain | result_ids |

## 36. 完整工具结果外层结构

每个工具无论类型如何，都被包装成统一结果：

```yaml
result_id: result_001
tool: 实际工具名
question: Planner 原始问题
inputs:
  - 实际输入引用
status: COMPLETED 或 FAILED
content:
  工具专属完整内容
limitations:
  - 工具或证据限制
```

其中 result_id 由 CaseState 顺序生成。失败也会生成结果记录，确保后续 Planner 知道已经尝试过什么以及为什么失败。

## 37. MRI 定量结果完整内容

`mri.analyze` 的 content 可包含：

```yaml
status: PASS、REVIEW_REQUIRED 或错误状态
modality: MRI
measurements:
  当前动作选出的测量行
all_measurements:
  底层返回的全部 MRI ROI 测量行
available_regions:
  可供后续 results.read 使用的脑区
requested_regions:
  Planner 请求的脑区
missing_regions:
  请求但没有匹配到的脑区
produced_metrics:
  实际产生的指标
unavailable_metrics:
  当前结果不能提供的指标及原因
reference_region: null
reference_mean: null
suvr_profile_id: null
suvr_profile_ids: []
normative_profile_ids:
  实际应用的规范参考 ID；没有则为空
reference_profile_requested: null
tracer: null
reference_configuration:
  与本次计算有关的配置摘要
processing_method:
  FastSurfer、ROI95 等处理说明
analysis_run_id:
  远端计算标识
execution_scope:
  requested_operation
  input_modalities
  input_modality_scope_applied
  requested_regions
  requested_regions_scope_applied
  reference_profile_requested
  reference_profile_applied
  applied_suvr_profile_ids
  operation_stage_scope_applied
  limitation
qc:
  总体和阶段 QC
warnings:
  警告列表
derived_files:
  派生产物说明
file_ids:
  下载后注册的 image_* 列表
```

每条 MRI measurement 完整字段为：

```yaml
region: 规范脑区名
source_region: 底层分割名称
label_id: 分割标签 ID
component_label_ids: 复合脑区包含的标签，可空
component_regions: 复合脑区组成，可空
voxel_count: 体素数
laterality: LEFT、RIGHT、MIDLINE 或组合
metric: volume_mm3、volume_ml 或 whole_brain_volume_ml
value: 数值
unit: mm3 或 mL
aggregation: 复合方式，可空
qc: PASS 或 REVIEW_REQUIRED
```

## 38. PET 定量结果完整内容

`abeta.quantify` 和 `fdg.quantify` 的 content 与 MRI 结果共用大部分字段，并额外使用参考配置：

```yaml
status
modality: ABETA_PET 或 FDG_PET
measurements
all_measurements
available_regions
requested_regions
missing_regions
produced_metrics
unavailable_metrics
reference_region:
  参考分割标签或参考区描述
reference_mean:
  实际计算得到的参考区均值
suvr_profile_id:
  实际使用的 profile ID
suvr_profile_ids:
  结果包中存在的 profile ID
normative_profile_ids:
  实际应用的规范参考 ID
reference_profile_requested:
  Planner 或适配器提交的 profile
tracer:
  Aβ 或 FDG 示踪剂
reference_configuration:
  参考区、示踪剂和计算规则
processing_method:
  PET 预处理、ANTs 配准、ROI95 和 SUVR 方法
analysis_run_id
execution_scope
qc
warnings
derived_files
file_ids
```

每条 PET measurement 完整字段为：

```yaml
region
source_region
label_id
voxel_count
laterality
metric: mean_value 或 suvr_value
value
unit: native uptake 或 ratio
reference_region
reference_mean
suvr_profile_id
qc
```

SUVR 的逻辑含义是目标 ROI 平均摄取除以当前 profile 定义的参考区均值。计算完成不等于该 SUVR 已获得临床阳性或阴性解释。

## 39. results.read 完整输出内容

```yaml
modality
measurements:
  按 regions 和 fields 过滤出的行
available_regions
requested_regions
missing_regions
produced_metrics
unavailable_metrics
reference_region
reference_mean
suvr_profile_id
suvr_profile_ids
normative_profile_ids
reference_profile_requested
tracer
reference_configuration
processing_method
analysis_run_id
execution_scope
qc
warnings
complete_measurement_count:
  源结果完整测量总数
requested_fields
missing_fields
status
source_result_id
source_result_status
```

它复制必要的来源元数据，保证后续模型不会只看到孤立数字而失去单位、模态、参考配置和 QC。

## 40. roi.compare 完整输出内容

```yaml
status
source_result_id
metric
comparison: DIFFERENCE 或 RATIO
operands:
  - region
    value
    unit
    qc
  - region
    value
    unit
    qc
value:
  差值或比值
unit:
  DIFFERENCE 沿用原单位，RATIO 为 ratio
limitations:
  计算边界和解释限制
```

## 41. image.register 完整输出内容

```yaml
status
moving_file_id
fixed_file_id
registered_file_id
transform_file_id
transform_manifest_file_id
processing_method
registration_qc:
  status
  metric 或底层 QC 信息
execution_scope
warnings
limitations
```

## 42. image.render 完整输出内容

```yaml
status
mode
output_path
file_id
source_inputs
source_result_id
regions
metric
unit
reference_mean
display_parameters:
  color_min
  color_max
  slice_indices
description
limitations
```

## 43. Hulu 完整请求与输出

### 43.1 业务请求

```yaml
case_id
task_id
artifact_ref
modality
inputs:
  - artifact_ref
    image_path
    role
    source_kind
    modality
prompt:
  Hulu 系统约束、Planner 问题和每张图的用途信息
output_schema:
  answer、findings、used_inputs、limitations
```

发送到远端前，`image_path` 会被上传得到的随机 file_id 替换，远端请求不包含 Windows 路径。

### 43.2 模型输出

```yaml
answer:
  围绕具体视觉问题的综合回答
findings:
  - finding: 直接观察到的结构或分布
    input_ref: 对应 image 引用
    confidence: 观察可信度，可选
used_inputs:
  - 实际使用的 image 引用
limitations:
  - 看不清、未对齐、输入不支持联合观察等限制
```

Hulu 返回内容随后被包装为普通 `result_*`。

## 44. MedGemma 完整请求与输出

### 44.1 输入

```yaml
question:
  Planner 要求解释的具体问题
clinical:
  白名单临床事实
results:
  - result_id
    tool
    modality
    measurements
    reference_configuration
    qc
    warnings
    limitations
reference_note:
  无可靠参考时不得擅自判异常；模型常见范围必须标明未经核实
```

### 44.2 输出

```yaml
status: PASS
answer:
  对实际结果的医学解释
supporting_relations:
  - 哪些结果彼此支持以及原因
conflicting_relations:
  - 哪些结果相互冲突以及原因
unresolved_questions:
  - 仍需什么参考或资料
used_results:
  - 实际使用的 result_id
```

## 45. 完整历史记录内容

每个动作无论执行还是复用，都会形成一条历史：

```yaml
round: 所属 Planner 轮次
action_id: action_001 或 reuse_004_01
tool: 工具名
question: 要回答的问题
reason: 执行理由
inputs:
  - 输入引用
parameters:
  工具参数
result_id: 对应结果
status: COMPLETED、FAILED 或 REUSED
reused: true 或不出现
reuse_note: 复用时说明没有生成新结果
```

历史既用于下一轮 Planner，也用于最终模型解释调查过程。

## 46. 完整 Reflection 输入与输出

### 46.1 输入

```yaml
trigger:
  IMPORTANT_CONFLICT、NO_PROGRESS、PLANNER_FINISH 或预算结束原因
assessment:
  当前阶段性判断
open_questions:
  当前未解决问题
results:
  全部结果的模型安全内容
history:
  动作历史
available_tools:
  当前仍可使用的工具
```

### 46.2 输出

```yaml
recommendation: CONTINUE 或 FINISH
reason:
  为什么应继续或结束
unresolved_questions:
  - 仍未解决的问题
suggested_actions:
  - 建议下一轮调查的方向；不是可直接执行的工具命令
```

## 47. 完整 Final Decision 输入

```yaml
case:
  case_id
  visit_id
clinical:
  全部允许使用的临床事实
input_modalities:
  MRI: AVAILABLE、MISSING 或 ERROR
  ABETA_PET: AVAILABLE、MISSING 或 ERROR
  FDG_PET: AVAILABLE、MISSING 或 ERROR
results:
  - 每个 result_* 的工具、问题、输入、状态、测量、参考配置、QC、解释和限制
assessment:
  Planner 最后一次阶段性判断
open_questions:
  结束时仍未解决的问题
history:
  全部执行和复用历史
stop_reason:
  主循环停止原因
```

Final Decision system prompt 还明确要求：输出详细中文综合诊断；区分临床阶段与病因；保留重要实际数值和单位；说明支持、冲突、替代解释和不确定性；不得补造病史、异常、参考值或未执行检查；不得照抄未经输入资料核实的模型阈值；只能在支持或冲突字段中填写真实 result_id。

## 48. 完整 Final Decision 输出

```yaml
final_class:
  AD、MCI 或 CN

clinical_stage:
  对认知与功能阶段的中文描述

etiologic_impression:
  对病因倾向的描述，可以保留不确定性

biomarker_summary:
  MRI: MRI 证据摘要
  Aβ-PET: Aβ 证据摘要
  FDG-PET: FDG 证据摘要
  APOE: 如有则记录基因信息

confidence:
  low、moderate 或 high 等允许值

key_findings:
  - 临床、影像和跨模态关键发现

supporting_results:
  - 实际支持结论的 result_id

conflicting_results:
  - 实际构成冲突的 result_id

diagnostic_reason:
  完整综合诊断正文，说明实际证据、数值、医学意义、支持、冲突、替代解释、限制和最终分类原因

limitations:
  - 缺失模态
  - 无正常参考
  - QC 或配准限制
  - 缺少随访或生物标志物
  - 模型解释未经外部参考核实等
```

程序在上述模型输出基础上补充：

```yaml
candidate_class:
  等于 final_class
candidate_scope:
  研究用途 AD/MCI/CN 暂定分类，不是临床确诊
missing_information:
  根据输入和结果整理的缺失信息
failed_steps:
  失败动作及恢复情况
evidence_metrics:
  从支持结果中提取的重要数值、单位、模态和脑区
run_status:
  COMPLETED、COMPLETED_WITH_LIMITATIONS 或 FAILED
stop_reason:
  调查停止原因
counters:
  rounds
  tool_calls
  reflection_calls
  model_calls
elapsed_seconds:
  病例总耗时
case_result_dir:
  病例结果目录
```

## 49. 完整动作状态和尝试内容

每次工具尝试记录：

```yaml
attempt: 第几次尝试
status: COMPLETED 或 FAILED
elapsed_seconds: 本次尝试耗时
error_code: 失败时的错误码
message: 失败时的错误说明
transient: 是否属于可重试瞬态错误
```

动作最终状态记录：

```yaml
status: COMPLETED 或 FAILED
attempt_count: 实际尝试次数
elapsed_seconds: 动作总耗时
error: 最终失败时的错误摘要
```

模型状态记录：

```yaml
status: COMPLETED 或 FAILED
elapsed_seconds: 模型调用总耗时
error: 模型失败时的错误类型、代码和说明
```

## 50. 完整失败结果内容

如果病例无法完成 Final Decision，系统仍形成自包含失败结果：

```yaml
case_id
visit_id
candidate_class: null
candidate_scope: 研究用途 AD/MCI/CN 候选分类，不是临床确诊
diagnostic_reason: 运行失败，未形成有效判断
supporting_evidence: []
conflicting_evidence: []
missing_information: []
limitations:
  - 本次执行失败，不能把缺失结果解释为阴性
run_status: FAILED
stop_reason: 错误代码
failed_steps:
  - step_id
    code
    message
    location
elapsed_seconds
```

## 51. 报告正文包含的全部内容

最终 Markdown 报告会把结构化结果展开为以下正文，而不是只放一个 result 文件名：

1. 病例和访视。
2. 综合诊断完整正文。
3. 暂定 AD/MCI/CN 分类。
4. 临床阶段。
5. 可信程度。
6. 病因判断。
7. 支持结果 ID。
8. 冲突结果 ID。
9. 生物标志物摘要。
10. 重要定量指标表，包含结果、模态、脑区、指标、数值和单位。
11. 所有限制。
12. 执行失败和恢复情况。
13. 运行状态和停止原因。
14. 研究用途、不构成临床确诊或治疗建议的声明。

因此，读者只看报告可以看到最终医学结果；读者只看本文档可以理解整个系统如何得到这些结果、各阶段具体接收和产生什么数据，而不需要再打开任何 JSON 文件才能理解逻辑。
