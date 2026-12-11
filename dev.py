"""Start the frontend and engine together with uv run dev.py."""

import subprocess
import sys
import time


def main() -> int:
    children = []
    try:
        for module in ("wllm.frontend", "wllm.engine"):
            children.append(
                subprocess.Popen([sys.executable, "-m", module], start_new_session=True)
            )

        while True:
            for child in children:
                status = child.poll()
                if status is not None:
                    print(f"{child.args[-1]} exited ({status})", file=sys.stderr)
                    return status if status >= 0 else 128 - status
            time.sleep(0.1)
    except KeyboardInterrupt:
        return 0
    finally:
        for child in children:
            child.terminate()
        for child in children:
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    sys.exit(main())
