"""业务测试隔离在线意图服务；语义解析另做契约及真实 API 测试。"""
import unittest
from unittest.mock import patch

from dialogue_intent import TurnIntent


class OfflineDialogueTestCase(unittest.TestCase):
    def setUp(self):
        intent_patch = patch("conversation.interpret_turn", return_value=TurnIntent())
        self.intent = intent_patch.start()
        self.addCleanup(intent_patch.stop)
