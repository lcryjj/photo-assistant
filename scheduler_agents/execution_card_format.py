"""Use the scheduler's own Card v2 converter for photography execution cards."""

import importlib.util
import os
from pathlib import Path


def _scheduler_root() -> Path:
    configured = os.environ.get("PHOTO_SCHEDULER_ROOT")
    if configured:
        return Path(configured).resolve()
    return (Path(__file__).resolve().parents[2]
            / "edge-semantic-router-slm-scheduler"
            / "edge-semantic-router-slm-scheduler")


source = _scheduler_root() / "Agent" / "execution_card_format.py"
if not source.is_file():
    raise ImportError(f"找不到调度器的 Card 转换器：{source}")
spec = importlib.util.spec_from_file_location("_photo_scheduler_card_format", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
read_card_json = module.read_card_json
runtime_card = module.runtime_card
