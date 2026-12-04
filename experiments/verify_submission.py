"""Run the unchanged CPU course verifier against the maintained RvS player."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    with TemporaryDirectory() as directory:
        work = Path(directory)
        for name in ("verify.py", "mario_env.py"):
            shutil.copyfile(ROOT / "baseline" / name, work / name)
        (work / "agent.py").write_text("from rvs.submission import load_policy\n")
        with ZipFile(ROOT / "artifacts/course-policy.zip") as archive:
            checkpoint = work / "final.pt"
            checkpoint.write_bytes(archive.read("submission/final.pt"))
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        subprocess.run(
            [sys.executable, "verify.py", str(checkpoint)],
            cwd=work,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
