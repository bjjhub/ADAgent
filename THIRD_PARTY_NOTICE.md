# Implementation Provenance

Quantitative imaging is delegated through ADAgent's remote control plane to
the existing Workbench imaging runtime on the GPU server. No copy of the
Workbench imaging or artifact packages is shipped in this repository.

The orchestration behavior is based on `F:\MedAgent-Pro-main\Task_level.py`, `Case_level.py`, and `Planner.py`, with the AD-specific resumable behavior audited against Workbench `packages/agent_workflow`.
