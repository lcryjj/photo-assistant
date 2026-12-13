"""命令行问答入口。

首次运行前：
1. 设置环境变量 DEEPSEEK_API_KEY
2. python ingest.py  # 入库知识库

用法：python main.py
"""
from config import API_KEY
from conversation import reply
from photo_workflow import WorkflowState


def main():
    if not API_KEY:
        print("[提示] 未检测到 DEEPSEEK_API_KEY 环境变量。")
        print("       请先设置：$env:DEEPSEEK_API_KEY = \"sk-你的密钥\"")
        return

    state = WorkflowState()
    print("=" * 50)
    print("摄影创作助手")
    print("先说拍摄目标；Z30 看图用 /scene，自动曝光曲线用 /exposure-edit，风格修图用 /edit。输入 /help 查看示例。")
    print("输入「退出 / quit / exit」结束对话。")
    print("=" * 50)

    while True:
        try:
            user_input = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not user_input:
            continue
        if user_input.lower() in {"退出", "quit", "exit"}:
            print("再见！")
            break

        try:
            answer, state = reply(user_input, state)
        except Exception as e:
            print(f"\n[出错] {e}")
            continue

        print(f"\n助手：\n{answer}")


if __name__ == "__main__":
    main()
