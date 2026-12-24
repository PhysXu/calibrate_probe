"""Package the Qt app on macOS. Run with a clean, native-architecture Python."""

import os
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

NAME = "Calibrate Probe"
ROOT = Path(__file__).resolve().parent


def build(dest):
    if sys.platform != "darwin":
        raise SystemExit("需要在 macOS 上打包。")
    dest = dest.resolve()
    target = dest / f"{NAME}.app"
    if target.exists() or (dest / NAME).exists():
        raise SystemExit("目标目录已有同名应用或文件夹，请另选目录。")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt5.QtWidgets import QApplication

    from probe_view import logo

    app = QApplication([])
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        # Each ICNS entry stores a rendered PNG and a big-endian record size.
        records = bytearray()
        for key, n in zip(
            (b"icp4", b"icp5", b"icp6", b"ic07", b"ic08", b"ic09", b"ic10"),
            (16, 32, 64, 128, 256, 512, 1024),
        ):
            path = tmp / f"icon_{n}.png"
            if not logo(n).pixmap(n, n).save(str(path)):
                raise OSError(f"无法写入 {path}")
            data = path.read_bytes()
            records.extend(struct.pack(">4sI", key, len(data) + 8) + data)
        (tmp / "probe.icns").write_bytes(
            struct.pack(">4sI", b"icns", len(records) + 8) + records
        )
        app.quit()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "PyInstaller",
                "--onedir",
                "--windowed",
                "--name",
                NAME,
                "--icon",
                tmp / "probe.icns",
                "--osx-bundle-identifier",
                "io.github.physxu.calibrateprobe",
                "--distpath",
                dest,
                "--workpath",
                tmp / "work",
                "--specpath",
                tmp,
                ROOT / "calibrate_probe.py",
            ],
            env=dict(os.environ, PYINSTALLER_CONFIG_DIR=str(tmp / "cache")),
            check=True,
        )
    subprocess.run(["codesign", "--verify", "--deep", "--strict", target], check=True)
    subprocess.run(
        [target / "Contents" / "MacOS" / NAME, "--self-test"], check=True, timeout=180
    )
    print(f"已通过自检  {target}")


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist")
