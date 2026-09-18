# ADAgent：动态 AD 辅助调查工作流

ADAgent 面向研究用途，根据病例当前已有的临床、MRI、Aβ-PET 和 FDG-PET 资料，动态选择下一项调查并形成 `AD/MCI/CN` 暂定分类。它不是固定的 Guideline/Indicators/Plan 流水线，也不会用 CDR 硬映射代替最终综合。

> 医学边界：输出不构成临床确诊或治疗建议。缺失不等于阴性，技术 QC 通过不等于医学正常；没有可靠参考时，系统保留原始数值和限制，不擅自判异常。

当前架构、代码链路、10 项工具注册表、完整提示词和输入输出上限见
[`docs/ADAGENT_CURRENT_TECHNICAL_GUIDE.md`](docs/ADAGENT_CURRENT_TECHNICAL_GUIDE.md)。

## 运行

项目入口是 [main.py](main.py)。默认读取 `config/settings.yaml` 中的 `runtime.mode`：

```powershell
F:\ADAgent\.venv\Scripts\python.exe F:\ADAgent\main.py --mode single
F:\ADAgent\.venv\Scripts\python.exe F:\ADAgent\main.py --mode batch
```

重新创建环境：

```powershell
C:\Users\ASUS\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m venv F:\ADAgent\.venv
F:\ADAgent\.venv\Scripts\python.exe -m pip install -r F:\ADAgent\requirements.txt
```

启用模型时，默认通过 `http://127.0.0.1:18100` 的 SSH 隧道访问 GPU 服务器。模型服务不可用或最终模型失败时，病例会如实失败，不会降级为硬编码分类。

## 动态调查

每个病例只使用一条状态驱动主循环：

```text
输入预检 -> 背景资料 -> Planner
                         | ACT: 执行 1 至 2 个互不依赖动作 -> 立即写入状态 -> 回到 Planner
                         | FINISH: Reflection 结束检查 -> 最终模型综合
```

默认单病例预算为 48 轮、64 次工具尝试、每轮最多 2 个动作和 4 次 Reflection。结构或参数错误最多回传模型修复两次；连接/超时类瞬态工具错误额外重试一次，重试同样计入 64 次工具预算。Reflection 由准备结束、连续三轮无进展或新解释出现明确冲突触发，不按固定间隔调用。

Planner 每轮实际收到临床资料、最近结果、相关旧结果、完整结果索引、文件索引、当前判断、开放问题、近期历史、历史摘要、可用工具及剩余预算。旧历史采用确定性压缩；配置保留可选 `CONTEXT_SUMMARY` 路由，但它不是必经阶段。

最终结论必须由 `FINAL_DECISION` 模型生成，并只能引用已存在的 `result_id`。没有任何实质病例证据时不生成三分类。

## 工具

Planner 只看到 `config/tools.yaml` 中这 10 个真实入口：

- `clinical.read`：读取已有临床字段和缺失项。
- `mri.analyze`：运行或复用本次 MRI 分割与体积测量。
- `abeta.quantify`、`fdg.quantify`：分别处理两类 PET，保留独立参考配置。
- `results.read`：按普通 `result_id` 回读完整结果。
- `roi.compare`：在单位一致时计算区域差值或比值。
- `image.register`：执行 PET 到 MRI 的空间配准。
- `image.render`：生成切片、真实 ROI 裁剪/标签叠加/配准叠加/SUVR 图/ROI 数值图或图表。
- `hulu.observe`：围绕 Planner 的具体问题观察 1 至 4 个 NIfTI/PNG/JPEG 输入。
- `medgemma.explain`：解释一项或多项已有结果的意义、支持、冲突和限制。

定量后端支持：

- `remote_quantitative`（默认）：通过现有 `workbench_remote` 控制面把 Planner 明确选择的 MRI 或 MRI+PET 输入流式上传到 GPU 服务器，并把定量参考配置传入现有 Workbench imaging engine。服务端仍在同一个 GPU0 排他锁内执行 FastSurfer、ANTs、ROI95、SUVR/Z-score；同一输入和参考配置产生的完整 ROI 表在当前病例内复用，后续读取其他脑区不重算。当前部署 engine 没有按阶段执行或跨作业注入既有 FastSurfer 产物的公开入口，执行结果会明确记录这一限制。
- `command_service`：通过 argv 调用独立影像计算服务并读取结果包。

没有 `verified_cache` 后端，也不会根据输入 SHA 或配置指纹自动复用历史病例。一次运行内已经取得的定量结果由适配器复用，除非动作明确设置 `force_rerun`。

## 配置

- `config/settings.yaml`：模式、动态循环、重试、上下文和临床字段白名单。
- `config/models.yaml`：客户端路由、分阶段输出上限、远端模型与 GPU0 调度参数。
- `config/tools.yaml`：10 个工具合同及定量后端。
- `config/prompts.yaml`：背景、Planner、Reflection、Hulu、MedGemma、最终综合和可选摘要提示词。
- `config/regions.yaml`：真实图谱名称别名和显式复合区域定义。
- `config/display.yaml`：图像显示参数。
- `config/paths.yaml`：输入匹配、输出和参考资料路径。
- `config/single_case.yaml`、`config/batch.yaml`：单病例与批量输入。

所有相对路径按项目根目录解析。模型和定量计算共用 `models.base_url`（默认 `http://127.0.0.1:18100` SSH 隧道）及同一认证头，不再依赖本地 Workbench 8000 端口。密钥来自 `${ADAGENT_MODEL_API_KEY}` / `${ADAGENT_REMOTE_API_TOKEN}`，写入运行快照时会脱敏。

## 模型与远端运行时

Baichuan 负责 `BACKGROUND`、`PLANNER_STEP`、`REFLECTION`、可选 `CONTEXT_SUMMARY` 和 `FINAL_DECISION`；MedGemma 负责 `MEDICAL_EXPLANATION`；Hulu-Med 负责视觉观察。

结构化文本请求采用 `STAGE_AWARE`：远端用对应 checkpoint 的真实 tokenizer 计算完整输入和 Schema，再取“模型输出上限、剩余窗口、阶段上限”三者的最小值。Planner/Reflection 默认上限 4096，MedGemma/最终综合默认上限 8192，正常 EOS 可以提前结束。Hulu 在 processor 展开视觉 token 后计算预算。

Hulu 和定量影像按需流式上传，服务端分配随机 `file_*` 标识；客户端只在同一次运行内按本地路径复用上传回执，不发送 Windows 路径，也不按 SHA 查询远端缓存。定量派生产物通过受鉴权的随机 `artifact_*` 标识下载。

服务器启动示例：

```bash
python -m venv .venv
.venv/bin/pip install -r server/remote_runtime/requirements.txt
export PYTHONPATH="$PWD/server"
# 应用 scripts/remote_runtime_admin.py print-env 输出的 REMOTE_QUANTITATIVE_* 配置；
# REMOTE_QUANTITATIVE_PACKAGE_ROOT 指向服务器已有 Workbench imaging 源码。
.venv/bin/uvicorn remote_runtime.asgi:app --host 127.0.0.1 --port 8100
```

配置检查和环境变量生成：

```powershell
F:\ADAgent\.venv\Scripts\python.exe -m scripts.remote_runtime_admin print-env
F:\ADAgent\.venv\Scripts\python.exe -m scripts.remote_runtime_admin status
```

## 输出

结果位于 `outputs/<run_name>/cases/<case>__<visit>/`。病例目录包括：

- `input.json`、`input_manifest.json`、`resolved_config.json`
- `state.json`、`history.jsonl`、`files.json`
- `skill_registry.json`、`background.json`、`reflection.json`
- `steps/` 中每轮 Planner、动作请求/响应/尝试状态和模型调用记录
- `measurements/*.json` 与 `*.csv`、`images/*.png`
- `result.json`、`report.md`、`run.log`

批量模式每完成一例就原子更新 `summary.csv`；单例失败不会阻止后续病例。批量不会自动按指纹续跑。

## 本地验证

以下检查不需要真实 checkpoint：

```powershell
F:\ADAgent\.venv\Scripts\python.exe -B -m scripts.verify_dynamic_workflow
F:\ADAgent\.venv\Scripts\python.exe -B -m scripts.verify_dynamic_details
F:\ADAgent\.venv\Scripts\python.exe -B -m scripts.verify_workbench_integration
F:\ADAgent\.venv\Scripts\python.exe -B server\verify_dynamic_token_budget.py
```

安装 `server/remote_runtime/requirements.txt` 的服务器环境还可运行 `python -B -m scripts.verify_remote_quantitative_contract`，验证请求 Schema、路径边界以及“卸载模型后执行 engine、完成后释放 GPU 锁”的顺序。

这些验证覆盖动态循环、修复/重试计数、复合脑区、ROI 出图、HTTP/上传/产物合同和 token 预算公式，但不替代真实 GPU、checkpoint、FastSurfer、ANTs 与临床数据验收。
