#!/bin/bash
set -eu
cd "$(dirname "$0")"
for py in "$PWD/.venv/bin/python" "${CONDA_PREFIX:-/nonexistent}/bin/python" "$HOME/hyperspy-bundle/bin/python" python3; do
    if "$py" -B -c 'import numpy, scipy, h5py, yaml, threadpoolctl, PyQt5.QtWidgets' >/dev/null 2>&1; then
        exec "$py" -B calibrate_probe.py "$@"
    fi
done
echo "需要安装运行环境。请按 README 中的说明创建 .venv，然后重新打开。"
read -r -p '按回车关闭…' unused
