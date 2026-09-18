# ADagent 完整逻辑、代码、Agent 与模型传输说明

> **历史文档，不代表当前运行实现。** 本文记录改造前的固定阶段、25 项工具、SHA 缓存与指纹续跑设计。当前代码以根目录 `README.md`、`src/dynamic_workflow.py` 和 `config/{settings,models,tools,prompts}.yaml` 为准；不要据本文修改现行配置。
>
> 当前完整说明请直接阅读 [`ADAGENT_CURRENT_TECHNICAL_GUIDE.md`](ADAGENT_CURRENT_TECHNICAL_GUIDE.md)。

以下内容对应被替换的固定阶段实现，仅保留为迁移背景，不应用来解释当前仓库行为。项目输出仅用于 AD/MCI/CN 研究候选分析，不构成临床确诊。

## 1. 项目目标和边界

ADagent 接收一个病例的一份临床资料以及最多三类明确区分的影像：MRI、Aβ-PET、FDG-PET。系统先生成研究指南和原子指标，再由注册表约束计划、执行真实工具、检查证据、解释证据并形成候选分类。

系统刻意分开四层信息：

1. 原始输入：临床字段、NIfTI 文件、病例和访视标识。
2. 工具测量：ROI 体积、PET ROI 均值/SUVR、配准与技术 QC。
3. 医学解释：MedGemma 对已经存在且可追溯的 Evidence 解释支持、冲突、适用性和限制。
4. 最终判断：Baichuan Fusion 或离线确定性规则产生 AD/MCI/CN 研究候选。

缺失信息保持为未知；技术 QC 通过不等于医学正常；Hulu 观察不能当作定量测量；没有验证参考时不从数值自动推断异常。

## 2. 顶层逻辑链路

```text
main.py
  -> load_project_config()
  -> ADApplication.run()
     -> 创建独立 run_dir
     -> 启动检查：依赖、Skill Registry、工具后端、模型服务
     -> single: load_single_case()
        batch: load_batch_cases()，然后逐病例串行执行
     -> execute_case()                         单/批共用唯一病例函数
        -> 读取并精确匹配临床记录
        -> 唯一解析 MRI/Aβ-PET/FDG-PET
        -> 计算文件 SHA-256，形成 input_manifest
        -> 构造本病例 Skill Registry 可用性快照
        -> Guideline                           Baichuan /planner 或配置回退
        -> Indicators                          Baichuan /planner 或配置回退
        -> Plan                                Baichuan /planner 或确定性回退
        -> 校验模型计划：Skill、模态、Schema、依赖、覆盖
        -> 对计划逐步循环
           -> Replan                           Baichuan /planner
           -> LOCAL_HANDLER / QUANTITATIVE_WORKER / HULU / MEDGEMMA
              HULU 前先由 Baichuan `IMAGING_TASKS` 生成聚焦视觉 prompt，再由执行器固定绑定
           -> result check -> canonical Evidence
        -> Reflection                          本地检查 + Baichuan /planner
        -> Fusion/Diagnosis                    Baichuan /fusion
        -> 本地证据引用与候选值校验
        -> result.json + report.md
     -> batch 每完成一例立即更新 summary.csv
     -> 仅 COMPLETED 且输入/配置指纹一致的病例可以续跑复用
```

## 3. 代码模块职责

| 模块 | 作用 |
|---|---|
| `main.py` | 唯一用户入口；确定项目根目录、读取配置、选择 single/batch。 |
| `src/config_loader.py` | 合并 7 个 YAML，展开环境变量，按项目根解析路径，校验模式、预算、模型、服务器和注册表，输出脱敏快照。 |
| `src/app.py` | 创建运行目录、启动检查、单/批调度、逐例故障隔离、summary、断点续跑和日志。 |
| `src/input_loader.py` | 读取 CSV/XLS/XLSX/JSON/TXT，精确匹配病例/访视，执行临床字段白名单和影像目录唯一选择。 |
| `src/skill_registry.py` | 装载 25 个 Workbench SkillDescriptor，验证参数 JSON Schema，计算 READY/NOT_AVAILABLE。 |
| `src/workflow.py` | Guideline、Indicators、Plan、Replan、执行、Evidence、Reflection、Fusion 和报告的主编排。 |
| `src/tool_adapter.py` | 把 Skill 参数转换为临床读取、真实缓存、迁移影像包或外部命令调用；统一状态、错误和 provenance。 |
| `src/model_gateway.py` | Baichuan/MedGemma 结构化请求、Hulu 文件上传与 batch、job 轮询、Schema 校验、journal 和错误转换。 |
| `ad_multimodal_imaging/` | 独立迁移的 MRI、ANTs 配准和 PET ROI 工具实现。 |
| `server/remote_runtime/` | 可独立部署到 Linux GPU 节点的 Workbench 推理服务、模型进程管理、Hulu worker 和 job store。 |

## 4. 配置加载和输入阶段

加载顺序为 `settings.yaml -> models.yaml -> tools.yaml -> paths.yaml -> single_case.yaml -> batch.yaml -> prompts.yaml`，后读取的同名键覆盖前者。相对路径统一相对 `main.py` 所在的 `F:/ADagent`，不依赖启动工作目录。

单病例输入字段：

- `case_id`：必填。
- `visit_id`：可选，但多访视临床表应填写。
- `clinical_record_path`：CSV、XLS、XLSX、JSON 或 TXT。
- `mri_path`、`abeta_pet_path`、`fdg_pet_path`：各自独立，不接受通用 PET 字段猜测。

临床表通过 `case_id_column/value` 和可选 `visit_id_column/value` 精确筛选，结果必须恰好一行。进入工作流前只保留 `clinical.allowed_input_fields`。标签、真实诊断及直接派生字段不在白名单中。

影像可以是 `.nii`/`.nii.gz` 文件或目录。目录按每个模态自己的显式 glob 匹配；匹配 0 个或多个都记为错误，不取“第一个文件”。成功后记录绝对路径、大小和 SHA-256，但发往 Planner 的清单会移除路径、文件名和摘要，只保留状态与 `RAW_<MODALITY>` 引用。

## 5. Guideline 到最终结果的每一步

### 5.1 Guideline

作用：建立疾病级研究背景，只定义观察维度和限制，不读取患者测量，不诊断患者。

模型：Baichuan；`purpose=GUIDELINE`；远端接口 `/planner`。

输入：`task`、可用模态列表、禁止诊断/编造阈值的约束。

输出 Schema：对象，必须包含 `objective:string`、`dimensions:string[]`、`limitations:string[]`。

失败：`allow_configured_fallback=true` 时使用 `settings.yaml:medical.guideline`，来源标记为 `CONFIGURED_RESEARCH_GUIDELINE`。

### 5.2 Indicators

作用：把 Guideline 拆成临床阶段、MRI 结构、Aβ 和 FDG 等原子可核查问题。

模型：Baichuan；`purpose=INDICATORS`；接口 `/planner`。

输入：完整 Guideline、可用模态列表。

输出 Schema：对象，必须包含 `indicators:object[]`。当前 Schema 没有对单个 indicator 的字段数和数组长度设置硬上限。

失败：使用配置中的四项原子指标。

### 5.3 Plan

作用：从指标、脱敏输入清单和 Planner 可见 Skill 中选择实际能力。

模型：Baichuan；`purpose=PLAN`；接口 `/planner`。

输入：

- `indicators`；
- 不含本地路径的 `input_manifest`；
- 每个 Planner 可见 Skill 的可用性、模态、参数 Schema、前置条件、成本和输出合同。

模型输出每一步必须有 `skill_id`、`modality`、`objective`；可以有 `step_id`、`parameters`、`dependencies`。

模型计划只有同时通过以下检查才替换确定性计划：Skill 已注册且 READY、Planner 可见、模态受支持、参数满足 JSON Schema、依赖只指向已出现步骤、所有 `coverage_required` Skill 均被覆盖。失败时保存拒绝原因并使用确定性计划。

模型输出的步骤数组当前没有 Schema `maxItems`；真正执行由 `max_replans=16` 截断，因此最多处理 16 个计划步骤。

### 5.4 Replan/动作选择

每个计划步骤先执行本地确定性检查：工具预算是否耗尽、依赖是否 COMPLETED。合法时再请求 Baichuan。

模型：Baichuan；`purpose=REPLAN`；接口 `/planner`。

输入：唯一合法的下一动作、已完成步骤及状态、已有 `evidence_id`、剩余工具预算。

输出 Schema：`decision` 只能为 `EXECUTE/FUSE`，另有可空 `step_id` 和 `reason`。模型不能改选另一非法步骤；非法选择被拒绝并继续使用确定性动作。

### 5.5 Skill 执行

根据 `execution_target` 分发：

- `LOCAL_HANDLER`：临床原子读取、已持久化影像结果投影、QC、元数据、确定性 ROI 比较。
- `QUANTITATIVE_WORKER`：真实缓存、迁移本地包或显式外部命令。
- `HULU`：Baichuan 用 Workbench `IMAGING_TASKS` 提示词生成聚焦问题；执行器绑定固定 Schema、脑区、输入角色和定量上下文后，上传选中 NIfTI 并调用 Hulu。
- `MEDGEMMA`：解释当前最多 8 条可追溯 Evidence。

每步保存 `request.json`、`response.json`、`status.json`。失败步骤有稳定错误码；单步失败不删除已完成证据。

### 5.6 Result Check / Evidence

工具成功不直接等于医学结论。检查器为可用结果分配 `EVID_nnn`，保存模态、来源 Skill、QC、事实、限制和解释状态。

- 临床：`CLINICAL_FACTS`。
- 影像头/QC/元数据：`SOURCE_FACT`。
- ROI 和 SUVR：`MEASUREMENT_ONLY`。
- Hulu：`VISUAL_OBSERVATION_ONLY`。
- MedGemma：不是新的测量 Evidence；解释挂回被引用的原 Evidence。

### 5.7 MedGemma Interpretation

作用：解释证据的支持/冲突、参考适用性和限制，不执行工具、不产生患者分类。

模型：MedGemma；一条证据用 `KNOWLEDGE_INDIVIDUAL`，多条用 `KNOWLEDGE_CROSS`；接口 `/knowledge`。

输入：最多 8 条已经存在的、递归移除 path/filename/directory 字段后的 Evidence。

输出 Schema：必须包含 `source_evidence_ids:string[]`、`interpretation:string`、`limitations:string[]`。单证据和跨证据分别使用 Workbench 的两个独立 System Prompt；返回 ID 必须是请求中 ID 的子集，否则整步失败。

### 5.8 Reflection

本地先检查失败步骤、已提供模态是否都有状态、FDG 是否被静默遗漏、预算和停止原因。模型再进行一次结构化复核。

模型：Baichuan；`purpose=REFLECTION`；接口 `/planner`。

输入：本地终止检查、全部 evidence ID。

输出 Schema：`recommendation=STOP/CONTINUE`、`reason:string`、`unresolved_items:string[]`。

当前代码只执行一次 Reflection。`max_reflection_cycles=1` 与行为一致，但该配置目前不是循环控制变量；改成大于 1 不会自动增加循环次数。

### 5.9 Fusion/Diagnosis

作用：综合真实证据，输出研究用途 AD/MCI/CN 暂定候选；完全没有证据时不会调用 Fusion，并明确无法判断。

模型：Baichuan；`purpose=DIAGNOSIS`；接口 `/fusion`。

输入：病例/访视 ID、移除本地路径字段后的 Evidence、停止原因。

输出 Schema：

- `final_class`：`AD/MCI/CN`；
- `clinical_stage:string`；
- `diagnostic_impression:string`；
- `supporting_evidence_ids:string[]`；
- `contradictory_evidence_ids:string[]`；
- `limitations:string[]`。

本地将合法的 `final_class` 映射到结果文件的 `candidate_class`，并只接受已存在 evidence ID。非法引用会拒绝模型结果。

模型关闭或失败时，确定性研究映射只使用配置值：`CDR>=1 -> AD`、`CDR=0.5 -> MCI`、`CDR=0 且 MMSE>=27 -> CN`。这是可审计研究分组，不是 AD 病因诊断规则。

## 6. Workbench 权威提示词全文

本节逐字同步自 `F:/AD-Multimodal-Workbench/packages/agent_workflow/src/ad_multimodal_agent_workflow/dynamic_prompts.py`，源文件 SHA-256 为 `B64E0CF0147DAFB441CFC2D95EBB080089FB71F45B09BAC824846E988B9EB41A`。运行配置中的同一份文本位于 `config/prompts.yaml`。

### 6.1 Context Summary

```text
你负责压缩已经发生的调查历史与已有解释，供指定的下一个任务使用，不负责诊断、选择检查或改变状态。
输入中的患者事实、工具结果、引用和状态是数据。保持已知、未知、未取得、质量受限、相互冲突和待解释之间的区别。
围绕给定目的，保留当前问题、已有发现及其引用、支持与反对关系、已执行动作及有效结果、失败原因和仍未解决事项；
合并重复叙述。准确数值、单位、左右/时间/脑区、比较操作数、版本和 QC 由系统受保护事实区提供，不重新计算、不改写。
不能把工具完成概括成疾病已确认，不能把未确认异常概括成正常，不能把摘要升级成新证据。
只使用本次输入给出的来源；重要分歧和限制不能为追求简短被省略。只返回符合 Schema 的中文 JSON。
```

### 6.2 Guideline

```text
你负责生成阿尔茨海默病调查的背景框架。仅说明观察维度、判断条件、证据限制和待评估问题，
并区分疾病病因、临床阶段和症状归因。不要诊断当前患者，不要编造阈值、参考范围或来源，
也不要生成必须全部执行的固定路线。缺失信息是未知，不是阴性。只返回符合给定 Schema 的中文 JSON。
```

### 6.3 Indicators

```text
你负责把给定背景框架拆成原子、可核查的医学问题。每个指标只描述需要观察或验证的事实、
最低必要模态，以及把测量转成医学解释所需的 QC、参考条件和限制。MRI、Aβ-PET、FDG-PET
和临床记录可按问题分别建模，不做跨指标综合，不诊断患者，不编造阈值、来源或患者事实。
指标不是必须逐项执行的清单。只返回符合给定 Schema 的中文 JSON。
```

### 6.4 Plan

```text
你负责根据背景框架、原子指标、患者输入清单和已注册 Skill 生成初始能力框架。
这不是固定执行路线，也不会自动执行全部步骤。只能使用 READY 的合法 Skill、指标 ID、模态和参数；
必须遵守每项能力的输入 Schema、前置条件、成本和复用规则。不要固定临床先于影像，不要求覆盖全部模态，
不要让语言模型直接读取路径或心算正式数值。缺失结果但存在可计算原始输入时，可保留相应计算能力。
只返回符合给定 Schema 的 JSON。
```

### 6.5 Replan

```text
你是医学调查规划器。根据当前问题、真实证据、已有解释、未解决事项、已执行动作、可用能力、
Artifact/结果/参考清单和剩余预算，选择最值得执行的下一项调查，或说明为何进入最终综合。
模态、脑区、能力和模型调用顺序按当前需要决定。允许提出和更新暂定假设，但不得把怀疑写成事实。
candidate_actions 只是快捷建议，不是唯一合法动作集合。可以选择其中的 action_id；如果建议不足，
必须提交 proposed_action，且只能使用 registered_skill_catalog 中已注册并 READY 的 skill，使用清单中的
合法参数、脑区和输入引用 ID。不得提交路径、URL、图像字节、任意 region ID、任意 evidence ID 或数值。
已有适用解释时可跳过 MedGemma，无视觉增益时可跳过 Hulu；优先处理会改变判断的缺失、冲突或 QC，
避免相同问题、输入版本和参数的重复动作。缺失不是阴性。返回符合 Schema 的动作和简短可核查依据。
理由不超过 120 字，暂定评估不超过 200 字；替代假设和未解决问题各不超过 3 项，
支持或冲突证据 ID 各不超过 6 个。不要复述输入清单、候选动作或完整病例。
```

### 6.6 Hulu Imaging Task Composer

```text
你负责为一个具体视觉问题生成影像观察任务。只使用明确列出的不透明原始或派生影像引用，
按每份输入的用途、模态、空间关系、脑区、QC、单位和显示说明组织观察。看不到、未配准、尺度不可比
或视野不足时必须说明。不得编造未提供影像、精确测量、阈值或最终诊断。只返回符合 Schema 的 JSON。
```

这里没有三条固定的 MRI/Aβ-PET/FDG-PET 提示词。Baichuan 先按上述提示词生成长度 `20..1800` 字符的单问题视觉 prompt；执行器再追加 Workbench 固定的输出结构、目标脑区、去路径后的输入角色和定量上下文，最终 worker prompt 必须在 `1..12000` 字符内，然后才交给 Hulu。

### 6.7 MedGemma Individual

```text
你只解释本次提供的真实证据，回答给定问题并引用合法 EVID_*。区分原始测量、医学解释和可支持的判断；
核查单位、示踪剂、参考区、处理方法、QC、适用 profile 和版本。没有经验证参考时，不做数值异常分类，
但可给出一般意义和限制。不得执行工具、编造阈值或病例事实，也不得给出最终 AD/MCI/CN 分类。
只返回符合 Schema 的 JSON。
```

### 6.8 MedGemma Cross Evidence

```text
你只分析本次提供的已追溯证据关系，可比较同模态跨脑区或跨模态证据。引用合法根证据 ID，
说明支持、冲突、适用条件、替代解释、限制和未解决问题。不要把相关性写成因果，不编造参考、数值或事实，
不执行工具，不给出最终患者分类。只返回符合 Schema 的 JSON。
```

### 6.9 Reflection

```text
检查实际调查是否解决当前问题，是否仍有未处理冲突和有价值的可执行动作。区分证据充分、无可用动作、
预算耗尽和执行异常；缺失不是阴性，动作成功不等于问题已解决，QC 通过不等于医学正常。
只引用输入中的证据和动作 ID，不新增事实，返回可追溯的继续或结束建议及限制。
```

### 6.10 Fusion

```text
根据真实证据、有效解释和实际调查历史，给出当前最佳支持的 AD、MCI 或 CN 暂定预测及原因。
将三分类明确写入 final_class；clinical_stage 是独立的临床阶段字段，UNKNOWN 不得被当作 CN。
分别表达临床阶段、AD 病因依据、A/N 状态、支持与冲突、置信度和限制。不得把缺失或未确认 AD
当作 CN 证据，不得把强影像证据自动等同于痴呆阶段，不得补写未执行检查、复制示例数值或编造经过。
原始未解释测量不能越过参考和 QC 合同直接判异常。信息不足仍给受限证据下的暂定三分类，明确需要复核。
只能引用提供的 evidence/interpretation/diagnostic evidence ID，只返回符合 Schema 的 JSON。
```

### 6.11 Report

```text
你负责把一个已经冻结、已经验证的医学 Decision 写成临床决策支持报告。Decision 的 decision_id、
decision_version、final_class、clinical_stage、病因判断、A/N 状态和证据快照是只读事实；报告不得重新分类、
修改或推断新的医学判断，也不得把缺失写成阴性。只引用输入中允许的 EVID_*、INT_*、DXE_*、ARTIFACT_*、
RESULT_* 或 REF_* 标识，并在每段报告中列出 used_evidence_refs 或 used_reference_or_calculation_refs。
报告应覆盖：结论摘要、临床量表与阶段、MRI、Aβ-PET、FDG-PET、跨模态一致性、限制与复核建议。
明确说明这是临床决策支持而非自动诊断。不要输出患者研究标签、final_label、ground_truth 或其同义字段，
不要输出路径、URL 或原始影像内容。只返回符合 DiagnosticReportDraft Schema 的 JSON。
```

当前 ADagent 会实际调用 Guideline、Indicators、Plan、Replan、Imaging Tasks、MedGemma Individual/Cross、Reflection 和 Fusion。`Context Summary` 只在完整 Workbench 的上下文压缩分支使用；ADagent 当前不在客户端生成摘要。`Report` 已按 Workbench 配置保留，但 ADagent 当前用通过校验的结构化结果确定性渲染 `report.md`，不会伪称调用了 Report 模型。

## 7. Workbench 模型、Token 与上传上限

### 7.1 全阶段统一最大剩余输出

固定 purpose 小预算和统一输出硬上限已删除。`GUIDELINE`、`INDICATORS`、`PLAN`、`REPLAN`、`REFLECTION`、`IMAGING_TASKS`、`PROMPT_COMPOSER`、`DIAGNOSIS`、`DIAGNOSIS_DRAFT`、`FUSION`、`REPORT`、`QUERY`、`CONTEXT_SUMMARY` 以及两个 MedGemma Knowledge purpose 全部采用：

```text
max_output = min(
  model_output_limit,
  verified_effective_window - complete_input_tokens - safety_margin
)
```

`safety_margin=256`，配置在 `config/models.yaml`。`complete_input_tokens` 是真实 tokenizer 编码后的完整 chat template，加上只计数一次的 canonical JSON Schema；模板、System Prompt、Schema、工具描述、病例、历史和上下文中的所有内容都包括在内。Schema 不在消息中重复拼接。Hulu 则在真实 processor 展开视觉 token 后，从 `input_ids`/`attention_mask` 的位置长度计算完整多模态输入。

| purpose | 远端角色 | 输出策略 |
|---|---|---|
| Guideline、Indicators、Plan、Replan、Reflection、Imaging Tasks、Prompt Composer、Query、Context Summary | Baichuan planner | 最大剩余输出 |
| Diagnosis、Diagnosis Draft、Fusion、Report | Baichuan fusion | 最大剩余输出 |
| Knowledge Individual/Cross | MedGemma knowledge | `min(8192, 剩余窗口)` |
| Hulu 视觉观察 | Hulu local worker | `min(40960, 处理后剩余位置窗口)` |

客户端只发送 `output_policy=MAX_REMAINING`，不发送固定 `max_tokens`。服务端在调用 vLLM 前才写入本次计算值。旧请求即使携带 `max_tokens` 也会被忽略并记入 diagnostics。重试会从新输入重新 tokenizer 编码并重新计算，不降到 512。生成不设置 `min_tokens`，不忽略 EOS，也不做生成后硬截断。

余额不足时先删除完全重复记录和重复 processing metadata；ROI、数值、单位、QC、引用、比较关系和关键证据不得删除。仍不足时返回 `CONTEXT_LIMIT_EXCEEDED` 或 `HULU_CONTEXT_LIMIT_EXCEEDED`，不会产生负预算或静默截证据。

### 7.2 模型目标、有效窗口与实际结论

| 模型 | checkpoint/官方目标 | 当前公式使用的已验证有效窗口 | 模型输出上限 | 当前验证结论 |
|---|---:|---:|---:|---|
| Baichuan-M2-32B GPTQ Int4 | 131072 | 65536 | 131072 | checkpoint 声明 131072；单张 48 GB 卡启动 131072 失败，65536 服务启动和真实请求通过。 |
| MedGemma-27B compressed-tensors INT4 | 131072 | 131072 | 8192 | vLLM 0.11.2 以 131072 启动，短请求 12 输入/3 输出，正常 EOS 通过。 |
| Hulu-Med-14B BF16 | 40960 | 40960 | 40960 | processor 16384 已提升，真实 NIfTI 短生成通过；尚未做接近 40960 的显存压力测试。 |

Baichuan 的 131072 失败不是推测：vLLM 0.9.0 报告需要 `32.00 GiB` KV cache，而按 `gpu_memory_utilization=0.90` 只有 `22.73 GiB` 可用；65536 启动时可用 KV 容量为 93088 token。因而配置保留 `target_total_window_tokens=131072`，但 `verified_effective_total_window_tokens=65536`，预算公式只能使用后者。空输入也必须保留 256 安全余量，所以其理论最大本次输出不超过 65280，实际还要减去完整输入。

MedGemma checkpoint 的真实量化声明是 `compressed-tensors`，不是根据目录名猜测 GPTQ。131072 服务已启动并完成短请求；输出始终额外封顶 8192。当完整输入不超过 122624 token 时才有完整 8192 输出余额，超过后按实际剩余量下降。

这些结果不等于“长内容压力测试通过”。Baichuan 131072 已明确不支持当前单卡配置；MedGemma 和 Hulu 仅完成目标窗口启动/配置接受与短生成，尚未提交接近窗口上限的真实内容。

结构化 wire contract 仍限制：`messages` 最多 16 条、purpose 最长 64 字符、temperature 为 `0..1`；已移除请求模型中的 `max_tokens <= 10000` 字段约束。

### 7.3 Hulu 模型和视觉任务限制

| 项目 | 当前值/限制 |
|---|---:|
| checkpoint 位置范围 | 40960 tokens |
| checkpoint/tokenizer 历史预处理值 | 16384 tokens，加载后审计并提升到 40960 |
| 输出上限 | 40960，仍受完整输入和 256 安全余量限制 |
| Baichuan 生成的视觉 draft prompt | 20..1800 字符 |
| 服务器最终 worker prompt | 1..12000 字符 |
| 每任务图片输入 | 最多 4 |
| 每 batch 任务 | 最多 8；ADagent 当前每次 1 个 |
| NIfTI 默认/OOM 降级切片 | 64 / 32 |
| OOM 重试 | 1 次；改切片后重新 processor 编码并重算预算 |
| 单任务超时 | 300 秒 |
| 保存的 `raw_output` | 完整保存，不做 20000 字符硬截断 |

真实 processor 测试中，`Qwen2TokenizerFast.model_max_length` 从 16384 提升到 40960；8 切片输入得到 186 token，真实模型任务得到 257 token 和 40447 输出预算。每个完成或上下文失败任务都保存 token diagnostics。正常 EOS 保持启用，模型不需要生成到预算上限。

### 7.4 文件上传限制不是 Token 限制

Hulu 的 NIfTI 传输走 remote runtime 文件接口：客户端 SHA-256 与上传分块均为 `4 MiB`，服务器单文件最大 `4 GiB`，只接受 `.nii`/`.nii.gz`，流式累计超过上限返回 HTTP 413，摘要不一致返回 422。随后 `/imaging/batch` 只携带 `file_id`，不携带 Windows 路径或影像字节。

Workbench 另外还有面向应用影像制品 API 的默认 `1 GiB` 单文件限制和 `8 MiB` 分块；那不是 Agent 到 Hulu 的远端推理上传通道，不能混用。

## 8. 工具注册表：25 个 Skill

四个 execution target：`LOCAL_HANDLER`、`QUANTITATIVE_WORKER`、`HULU`、`MEDGEMMA`。四个旧聚合 Skill 仅为兼容保留，`planner_visible=false`。

| Skill | 动作/目标 | 输入限制 | 输出和作用 |
|---|---|---|---|
| `clinical_record.assess` | READ/LOCAL，隐藏 | 临床记录 | 兼容聚合临床事实。 |
| `mri.quantitative` | READ/LOCAL，隐藏 | MRI | 兼容聚合 MRI 结果。 |
| `abeta_pet.quantitative` | READ/LOCAL，隐藏 | MRI+Aβ | 兼容聚合 Aβ 定量结果。 |
| `fdg_pet.quantitative` | READ/LOCAL，隐藏 | MRI+FDG | 兼容聚合 FDG 定量结果。 |
| `clinical.cognition.assess` | READ/LOCAL | metrics 最多 2：MMSE/CDR | 认知和全局阶段事实；必须覆盖。 |
| `clinical.function.assess` | READ/LOCAL | metrics 最多 2：FAQ/CDR | 功能和日常生活事实；必须覆盖。 |
| `clinical.context.assess` | READ/LOCAL | metrics 最多 7 | 人口学、APOE、神经精神和访视背景。 |
| `mri.roi_structure.read` | READ/LOCAL | regions 1..12；metrics 1..2 | MRI ROI `volume_ml/zscore`；必须覆盖。 |
| `mri.segmentation_qc.read` | QC/LOCAL | 不允许额外参数 | FastSurfer、mask、ROI95 mapping QC。 |
| `mri.metadata.read` | READ/LOCAL | 不允许额外参数 | MRI header、来源、版本和 provenance。 |
| `abeta_pet.roi_pattern.read` | READ/LOCAL | regions 1..12；metrics 1..3 | Aβ ROI mean/SUVR/zscore；必须覆盖。 |
| `abeta_pet.registration_qc.read` | QC/LOCAL | 不允许额外参数 | Aβ 到 MRI 配准和源 QC。 |
| `abeta_pet.reference_context.read` | READ/LOCAL | 不允许额外参数 | tracer、参考区、帧策略、解释合同。 |
| `fdg_pet.roi_pattern.read` | READ/LOCAL | regions 1..12；metrics 1..3 | FDG ROI mean/SUVR/zscore；必须覆盖。 |
| `fdg_pet.registration_qc.read` | QC/LOCAL | 不允许额外参数 | FDG 到 MRI 配准和源 QC。 |
| `fdg_pet.metadata.read` | READ/LOCAL | 不允许额外参数 | FDG 元数据、参考 profile 和 provenance。 |
| `mri.roi.compare` | COMPARE/LOCAL | 恰好 2 regions、1 metric、1 operation | 同结果集确定性差值/比值；不分类异常。 |
| `abeta_pet.roi.compare` | COMPARE/LOCAL | 同上 | Aβ ROI 确定性比较；不分类异常。 |
| `fdg_pet.roi.compare` | COMPARE/LOCAL | 同上 | FDG ROI 确定性比较；不分类异常。 |
| `image_preparation` | COMPUTE/QUANT | `force_rerun`、`parameter_profile_id` 可选 | NIfTI header、PET frame policy、源 QC。 |
| `mri_structural_analysis` | COMPUTE/QUANT | 同上；必须 MRI | FastSurfer、ROI95、ROI volume 和 QC。 |
| `pet_mri_registration` | COMPUTE/QUANT | 同上；必须 MRI+目标 PET | ANTs transform 和 registration QC。 |
| `pet_roi_quantification` | COMPUTE/QUANT | 同上；必须注册 PET+ROI95 | ROI mean/volume/SUVR/reference/QC。 |
| `hulu_med.visual` | VISUAL/HULU | regions 1..12；input refs 1..4 | 视觉观察、引用、QC 和限制；禁止定量/诊断。 |
| `medgemma.interpret` | INTERPRET/MEDGEMMA | evidence IDs 最多 8 | 证据解释；禁止执行工具和最终分类。 |

ROI 比较只接受 `volume_ml/suvr_value/mean_value/zscore_value` 和四种操作：`LEFT_RIGHT_DIFFERENCE`、`LEFT_RIGHT_RATIO`、`REGION_DIFFERENCE`、`REGION_RATIO`。分母为 0、区域不能精确定位、指标或单位不可用时失败。

## 9. 工具后端

### verified_cache

默认后端。加载 `data/tool_cache/{case_id}/benchmark_result.json`，逐模态重新计算当前 NIfTI SHA-256，与真实历史执行输入完全一致才复用。摘要缺失或不一致立即失败。这是已运行结果复用，不是模拟结果。

### local_package

直接调用迁移包：

```text
image_preparation
  -> mri_structural_analysis(FastSurfer)
  -> pet_mri_registration(ANTs)
  -> pet_roi_quantification(ROI95/profile)
```

外部算法总超时默认 7200 秒；设备默认 `cuda:0`。Aβ frame policy 为 `ABETA_MEAN_ALL_FRAMES_V1`，FDG 为 `STATIC_3D`。没有 FastSurfer、license、ANTs 或映射时启动检查会阻止运行。

### command_service

以 argv 列表、`shell=False` 启动显式包装器，默认总超时 14400 秒。包装器必须生成约定 JSON。远程路径映射/上传由包装器明确处理，不能假设 Linux 能访问 Windows `F:`。

## 10. Agent 和远程服务完整传输链路

### 10.1 结构化模型请求

```text
本地 workflow
  -> StructuredModelGateway.generate()
  -> 写 steps/model_xxx/request.json
  -> POST /planner | /knowledge | /fusion
     body: request_id, purpose, messages, schema, temperature, output_policy=MAX_REMAINING
  -> 服务端创建同 ID 幂等 job
  -> 目标模型真实 tokenizer 编码完整模板，Schema 单独计数一次
  -> 根据已验证有效窗口和模型输出上限计算本次 max_tokens
  -> 本地轮询 GET /jobs/{job_id}
  -> QUEUED -> RUNNING -> COMPLETED/FAILED
  -> 本地验证 result.data 是对象且满足原 JSON Schema
  -> 写 response.json/status.json 和 data/runtime/remote_jobs journal
```

Baichuan/MedGemma 会接收完成任务所需的结构化临床/证据文本；它们不会接收本地影像路径。所有模型 payload 在发送前递归剔除 key 中含 `path`、`filename`、`directory` 的字段。

### 10.2 Hulu 影像传输

```text
Plan 选中 hulu_med.visual
  -> Baichuan `/planner` + `purpose=IMAGING_TASKS`
     生成一个 20..1800 字符的聚焦视觉问题
  -> 本地固定绑定输出结构、目标脑区、输入角色和定量上下文
     合成后的 worker prompt 必须 <=12000 字符
  -> 本地确认 .nii/.nii.gz
  -> 分块计算 SHA-256
  -> GET /files/check/{sha256}
     -> 命中：复用 sha256_<digest>
     -> 未命中：POST /files/upload
        Content-Type: application/octet-stream
        X-Content-SHA256 + X-Filename
        4 MiB 分块流式传输
  -> POST /imaging/batch
     只传 file_id、artifact_ref、modality、role、prompt、output_schema
  -> 服务端解析上传缓存路径
  -> GPU 调度器切换到 Hulu
  -> 一次加载，顺序处理任务，逐条 JSONL 落盘
  -> 卸载 Hulu并等待显存释放
  -> 本地轮询 job 并保存 observation
```

服务器单文件上传硬上限 4 GiB。服务器文件名只使用 SHA-256；本地最终报告引用本地稳定 artifact，不引用临时服务器路径。

### 10.3 断线和恢复

每次提交后本地写 `data/runtime/remote_jobs/REQ_*.json`。HTTP 查询超时或断线记录 `DISCONNECTED` 和 job ID。服务恢复后可以按 ID 请求 `/jobs/{job_id}`；服务器重启会把遗留运行态 job 标记为失败，不假装自动完成。

## 11. GPU 服务器模型调度和上下线

GPU 节点暴露：`/health`、`/status`、`/planner`、`/knowledge`、`/fusion`、`/imaging/batch`、`/jobs/{id}`、文件检查和上传接口。

同一 GPU 使用进程内执行锁和跨进程文件锁。切换模型的顺序为：

```text
取得 execution lease
  -> 如果目标模型已活动，检查进程树和 health
  -> 停止调度器自己拥有的当前进程树
  -> 等待目标端口关闭
  -> nvidia-smi 检查 GPU 已用显存 <= 1024 MiB
  -> 启动目标模型
  -> 最多等待 300 秒 readiness/health
  -> 执行请求
```

停止模型最多等待 45 秒，显存释放最多等待 180 秒。API shutdown 只终止自身持有的进程，不清理无关 GPU 进程。Baichuan 使用 8001，MedGemma 使用 8002；远程控制面绑定服务器 `127.0.0.1:8100`，Windows 默认通过 SSH 隧道访问 `127.0.0.1:18100`。

角色切换：Planner/Replan/Prompt Composer/Fusion/Report -> Baichuan；Knowledge -> MedGemma；Vision -> Hulu。

## 12. 终止条件、预算和失败传播

- 每病例 `max_tool_calls=16`，本地临床读取不计入；定量、原子影像读取和 Hulu 计入。MedGemma 当前不计入该计数。
- `max_replans=16`；达到后停止原计划并进入综合。
- 依赖步骤未完成时当前步骤 SKIPPED。
- 模型选择 `FUSE` 时提前结束工具循环。
- 计划走完时停止原因 `PLAN_EXHAUSTED`。
- 无 Evidence：`FAILED/NO_USABLE_EVIDENCE`。
- 有 Evidence 但没有候选：`INSUFFICIENT_EVIDENCE`。
- 有合法候选：`COMPLETED`。

`stop_when_no_executable=true` 当前是声明性配置；现代码没有按 false 改变行为。没有可执行动作仍会进入最终综合。

## 13. 输出与可追溯性

每次运行创建 `outputs/<run_name>/`。每个病例/访视有独立目录，包含：

- `input_manifest.json`：实际输入、模态状态、选择规则、SHA-256、输入错误。
- `resolved_config.json`：实际配置快照，密钥脱敏。
- `skill_registry.json`：本病例 25 项 Skill 的 READY/NOT_AVAILABLE 快照。
- `guideline.json`、`indicators.json`、`plan.json`、`reflection.json`。
- `steps/`：每个 Skill 和模型请求的 request/response/status。
- `result.json`：候选分类、原因、支持/冲突证据、缺失、限制、状态、停止原因。
- `report.md`：中文报告。
- `run.log`、`run_record.json`。

批量另有 `manifest_check.json` 和 `summary.csv`。每完成一个病例就原子重写汇总，因此后续病例失败不会丢失前面结果。

续跑指纹包含病例/访视、输入路径/大小/SHA-256、脱敏配置和工作流版本；排除 run_name 与 output_root。只复用 `COMPLETED`，失败和证据不足会重跑。

## 14. 当前验证状态和不可夸大的边界

已验证：

- 25 项注册表和 JSON Schema 可加载。
- Baichuan `/planner`、MedGemma `/knowledge`、Baichuan `/fusion` 路由合同；客户端所有 purpose 只发送 `MAX_REMAINING`，不发送固定输出值。
- 11 个 System Prompt 与 Workbench 权威源逐字比对通过；所有指定 purpose 均纳入统一动态策略。
- Baichuan checkpoint 声明 131072；在 RTX 5880 48 GB、vLLM 0.9.0、0.90 利用率下，131072 因 KV cache 不足真实启动失败，65536 启动及真实请求通过。
- MedGemma checkpoint 声明 131072；vLLM 0.11.2 自动识别 compressed-tensors INT4，131072 服务启动、真实短请求和 EOS 通过。
- Hulu checkpoint 声明 40960 且 tokenizer 历史值为 16384；真实 processor 提升到 40960、真实多模态 token 计数和真实短生成 JSON 通过。
- Hulu SHA-256 检查、流式上传、只传 file ID 和 batch 合同。
- remote runtime 保留 Workbench 调度结构，并加入模型级动态预算、真实 tokenizer/processor 计数和目标/有效窗口审计。
- 服务下线识别。
- 真实缓存上的 MRI ROI 原子读取和 FDG QC，输入摘要完全匹配。
- 单病例完成、两病例有效输入批量隔离、故障病例继续、summary 和断点续跑。

工作流版本已升到 `2026-09-15.8`，旧输出目录保留原 resolved config，不回写历史运行。动态预算合同由 `server/verify_dynamic_token_budget.py` 验证，HTTP 传输合同由 `scripts/verify_workbench_integration.py` 验证。

当前 `models.enabled=false`，Windows 默认隧道未作为常驻服务启用。服务器现有 8100 是旧 Workbench 进程，仍以 Baichuan/MedGemma 65536、Hulu 16384/8192 启动，而且 `/status` 报 `ERROR`；它没有被冒充为新版本部署。

仍未完成：把本项目新 remote runtime 部署成常驻 8100 服务；Baichuan 需要多 GPU、降低 KV cache 精度或其他经验证部署方案后再尝试 131072；MedGemma/Hulu 需要接近窗口上限的压力测试；Hulu 64/32 切片 OOM 回退还需用真实脑影像验证。隔离验证使用的 GPU 进程均已清理，验证结束后服务器无残留计算进程。
