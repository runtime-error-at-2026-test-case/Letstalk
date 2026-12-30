"""Entry point: ``python app.py --help``. The app lives in src/letstalk/app.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from letstalk.app import main  # noqa: E402

if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # old consoles and log files may not know Bangla letters
    main()
