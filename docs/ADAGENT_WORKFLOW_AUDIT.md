# ADagent 工作流移植与验证审计

> **历史审计，不代表当前运行实现。** 本文保留旧工作流的移植证据，其中固定计划、25 项工具、verified cache 和 SHA 指纹续跑均已被动态调查架构替代。当前行为以根目录 `README.md` 与现行代码/配置为准。

## 参考调用链

对 `F:\MedAgent-Pro-main` 的真实代码追踪结果：

1. `Task_level.py` 调用 `RAG_Module.query` 取得疾病指南，再由 `Planner.plan` 生成带步骤 ID、工具 ID、输入依赖和输出类型的计划。
2. `Case_level.py` 读取 task/plan/toolset，按计划顺序解析原始输入或前序输出。
3. 定量步骤调用注册函数；定性步骤调用 Analyzer，再由 `Summary_Module` 生成逐指标摘要。
4. 所有 `final indicator` 被送入 `Pro_Decider` 得出最终结果。异常被逐步骤捕获，因此病例内步骤和病例间循环可以继续。

对 `F:\AD-Multimodal-Workbench` 的 AD 实现追踪结果：

1. `ResumableAlzheimerDiagnosticWorkflow.prepare` 依次产生 guideline、indicators、plan 并做合同过滤。
2. `DiagnosticAgentOrchestrator` 在预算内循环调用 `replan`，一次选择一个本地能力或 Hulu 影像动作。
3. 每次执行后保存 evidence/state，调用知识解释，更新问题状态；失败转为安全错误并保留进度。
4. 反思/终止条件区分证据充分、无可执行动作、预算耗尽和失败，最后 `complete` 做证据融合。
5. Workbench 真实影像工具链是 `image_preparation → mri_structural_analysis(FastSurfer/ROI95) → pet_mri_registration(ANTs) → pet_roi_quantification(ROI/SUVR)`，Aβ-PET 与 FDG-PET 独立路由。

## 本项目对应实现

`src/workflow.py` 保留同一阶段顺序、步骤依赖、逐动作选择、结果检查、反思和终止预算。`src/tool_adapter.py` 把 Workbench 四工具封装为统一结果，并提供现场迁移包、命令服务和内容哈希验证的真实结果复用。`src/model_gateway.py` 提供 Workbench 结构化作业接口与 OpenAI 兼容接口。

没有照搬旧项目的 glaucoma 提示词、动态生成 Python 函数或眼底图执行逻辑。AD 指南、指标、三模态计划、医学边界和输出合同均已替换；单病例与批量只调用同一个 `execute_case`。

## 真实验证边界（2026-09-14）

- 本机存在 `F:\ADNI_ATN_complete_4modal_90d_v2` 的真实 MRI、Aβ-PET、FDG-PET NIfTI。
- `sub-002_S_1155` 和 `sub-003_S_6833` 的缓存来自 Workbench 已完成的真实 FastSurfer、ANTs、ROI95、SUVR 执行。当前输入在复用前逐模态 SHA256 校验。
- 本机 `127.0.0.1:18100` 没有远端模型服务监听，因此未声称完成本轮 Baichuan/Hulu 在线推理；默认明确关闭模型并保存 `NOT_USED`。
- 本地没有全局 Python；使用项目独立 `.venv`。未在 Windows 上重新运行 FastSurfer/ANTs，也未假定 GPU 服务器能读取 `F:` 路径。
- 单病例验证使用 `sub-002_S_1155/t1`，完成 9 个步骤并得到 MCI 研究候选。
- 批量验证使用两例真实影像病例和一个故障样例。一个病例失败时，其余结果及 `summary.csv` 仍保存。
- `sub-003_S_6833` 只有年龄/性别临床字段。系统保留真实影像测量，但因没有足够临床阶段信息且不允许擅自套阈值，返回 `INSUFFICIENT_EVIDENCE`，未把证据缺失误写成 CN。
