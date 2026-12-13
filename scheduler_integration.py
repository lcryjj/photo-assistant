"""Run photography Plans through the external scheduler's real A/B/C stack.

The scheduler repository is a sibling dependency, not copied or modified here.
The offline switch is only an integration-test executor; normal runs use the
photography assistant's existing model, image and exposure code.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parent
AGENT_ROOT = PROJECT_ROOT / "scheduler_agents"


def scheduler_root() -> Path:
    configured = os.environ.get("PHOTO_SCHEDULER_ROOT")
    root = (Path(configured).resolve() if configured else
            PROJECT_ROOT.parent / "edge-semantic-router-slm-scheduler"
            / "edge-semantic-router-slm-scheduler")
    if not (root / "agent_runtime" / "service.py").is_file():
        raise FileNotFoundError(
            f"找不到完整调度器：{root}。请设置 PHOTO_SCHEDULER_ROOT 为其项目根目录。")
    return root


def _scheduler_modules():
    root = scheduler_root()
    os.environ["PHOTO_SCHEDULER_ROOT"] = str(root)
    for path in (root, root / "scheduler" / "src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from agent_runtime import AgentRegistry, ContractCatalog, PlanStore, SchedulerRuntime
    return AgentRegistry, ContractCatalog, PlanStore, SchedulerRuntime


class PhotographyScheduler:
    """One running scheduler host; keep it open across follow-up answers."""

    def __init__(self, db_path=":memory:", *, offline=False,
                 caller_id="photography-user", session_id="photography-session"):
        Registry, Catalog, Store, Runtime = _scheduler_modules()
        self.store = Store(str(db_path))
        self.catalog = Catalog(self.store)
        config = {
            "timeout_seconds": 90,
            "inspection_timeout_seconds": 20,
            "worker_threads": 3,
            "followup_limit": 5,
            "history_limit": 20,
            "roots": {"photography": {"schema_module": "schemas",
                                      "card_globs": ["*/agent_card.json"]}},
            "agents": {
                name: {"constructor": {"offline": offline}, "read_only_actions": ["run"]}
                for name in ("shooting_plan_design", "exposure_control", "post_processing_guide")
            },
        }
        try:
            self.registry = Registry(agent_root=AGENT_ROOT, config=config,
                                     runtime_dir=PROJECT_ROOT / "runtime" / "scheduler_agents")
            self.registry.load()
            self.snapshot_id = self.catalog.register_files(
                sorted((AGENT_ROOT / "photography").glob("*/agent_card.json")))
            self.runtime = Runtime(self.store, self.registry, self.catalog).start()
            self.service = self.runtime.service(caller_id=caller_id, session_id=session_id)
            self.session_id = session_id
        except BaseException:
            if getattr(self, "registry", None) is not None:
                self.registry.close()
            self.store.close()
            raise

    def submit(self, plan: dict, *, request_id: str | None = None) -> dict:
        return self.service.submit_run_plan(plan, {
            "request_id": request_id or "photo-" + uuid4().hex,
            "session_id": self.session_id,
            "contract_snapshot_id": self.snapshot_id,
        })

    def wait(self, plan_id: str, *, timeout=120) -> dict:
        self.runtime.wait_plan(plan_id, timeout=timeout)
        return self.service.get_plan_report(plan_id)

    def answer(self, plan_id: str, step_id: str, question_id: str, text: str,
               *, request_id: str | None = None) -> dict:
        return self.service.provide_step_input(
            plan_id, step_id, question_id, request_id or "answer-" + uuid4().hex,
            text, request_context={"session_id": self.session_id})

    def close(self):
        if not self.runtime.close(timeout=10):
            raise RuntimeError("仍有未确认的执行结果；保留注册中心与数据库以供核对")
        self.registry.close()
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def main():
    parser = argparse.ArgumentParser(description="通过完整调度器执行摄影助手四字段 Plan")
    parser.add_argument("plan", type=Path, help="四字段 Plan JSON 文件")
    parser.add_argument("--offline", action="store_true", help="离线联调，不调用模型或修改照片")
    parser.add_argument("--db", default=str(PROJECT_ROOT / "runtime" / "scheduler" / "plans.sqlite3"),
                        help="SQLite 路径；默认持久化到本项目 runtime/scheduler/")
    parser.add_argument("--session-id", default="photography-session")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    with PhotographyScheduler(args.db, offline=args.offline, session_id=args.session_id) as host:
        submitted = host.submit(plan)
        if not submitted["accepted"]:
            print(json.dumps(submitted, ensure_ascii=False, indent=2))
            return 1
        report = host.wait(submitted["plan_id"])
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["status"] in {"success", "waiting"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
