"""AD 辅助诊断项目唯一用户入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.app import ADApplication
from src.config_loader import load_project_config


PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description="运行 AD/MCI/CN 研究用途辅助诊断工作流")
    parser.add_argument("--mode", choices=("single", "batch"), help="临时覆盖 config/settings.yaml")
    parser.add_argument("--run-name", help="可选的本次运行名称")
    args = parser.parse_args()
    config = load_project_config(PROJECT_ROOT, mode_override=args.mode, run_name=args.run_name)
    return ADApplication(PROJECT_ROOT, config).run()


if __name__ == "__main__":
    raise SystemExit(main())
