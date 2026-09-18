# 模型窗口与动态输出验证记录（2026-09-15）

本记录只描述实际执行过的检查。`target` 表示 checkpoint/需求目标，`verified effective` 表示当前 ADagent 预算公式允许使用的窗口。短请求通过不等于接近窗口上限的压力测试通过。

## 环境与 checkpoint

- 主机：`ps-MZF2-AC0-00`
- GPU：2 x NVIDIA RTX 5880 Ada Generation，每张 49140 MiB
- Baichuan vLLM：0.9.0
- MedGemma vLLM：0.11.2
- Baichuan checkpoint：`max_position_embeddings=131072`、GPTQ 4 bit
- MedGemma checkpoint：`max_position_embeddings=131072`、`quant_method=compressed-tensors`、4 bit
- Hulu checkpoint：`max_position_embeddings=40960`、`tokenizer_model_max_length=16384`
- Hulu tokenizer 配置：`model_max_length=16384`

## Baichuan

以 GPU 1、独立端口 8201、`gpu_memory_utilization=0.90` 启动 131072：失败。vLLM 报告模型权重占 18.1675 GiB；131072 至少需要 32.00 GiB KV cache，但可用 KV cache 只有 22.73 GiB。

随后以相同环境启动 65536：通过。vLLM 报告 KV cache 容量 93088 token、单个 65536 请求最大并发 1.42；`/v1/models` 返回 `max_model_len=65536`，两次真实 chat completion 返回 HTTP 200。服务参数显示 `ignore_eos=False`、`min_tokens=0`，但这两个短请求均达到人为设置的 8/64 输出测试上限，因此没有把它们记成提前 EOS 验证。

结论：目标 131072 保留；当前单卡已验证有效窗口设为 65536。要使用 131072，必须先改变并验证硬件/并行或 KV cache 方案。

## MedGemma 27B

以 GPU 1、独立端口 8202、`gpu_memory_utilization=0.85` 启动 131072：通过。vLLM 自动识别 `compressed-tensors`，没有按目录名强行猜测 GPTQ；权重占 15.3028 GiB，服务报告 `max_seq_len=131072` 并完成启动。

真实 chat completion：12 prompt token、3 completion token、`finish_reason=stop`、`stop_reason=106`，证明正常 EOS 可在输出上限前结束。模型级输出上限按需求和官方范围设为 8192，预算为 `min(8192, remaining)`。

结论：当前已验证有效窗口设为 131072；尚未完成接近 131072 的内容压力测试。

## Hulu-Med-14B

真实 `HulumedProcessor/Qwen2TokenizerFast` 加载后读取到 16384。适配器把 `tokenizer.model_max_length` 和 `init_kwargs.model_max_length` 都提升到 40960并复核。

真实 processor 测试：服务器 nibabel 4D NIfTI 测试文件，经确定性均值帧处理和 8 切片输入后，序列长度 186，预算为 `40960 - 186 - 256 = 40518`。

真实模型短任务：Hulu BF16 权重加载成功；处理后序列长度 257，预算为 `40960 - 257 - 256 = 40447`；模型约 3.9 秒提前结束并返回满足 MRI Schema 的 JSON。任务结束后 GPU 自动释放。

结论：目标和当前有效位置窗口均设为 40960；已验证 processor 修正、真实视觉 token 计数和短生成，尚未完成接近 40960 的显存压力测试及 64/32 切片 OOM 回退测试。

## 清理与现有服务

所有隔离验证均使用 GPU 1 和临时端口，结束后按精确 PID 清理；最终 `nvidia-smi --query-compute-apps` 无计算进程。

服务器原有 8100 控制面未被替换。它仍使用旧环境：Baichuan/MedGemma 65536、Hulu 16384/8192；`/status` 返回 `model_status=ERROR`、`model_healthy=false`。因此它不属于 ADagent 2026-09-15.8 的部署验收。
