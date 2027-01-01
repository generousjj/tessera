# sourced by the FarmShare jobs: make a Python environment in $W/env with whatever this machine offers
PK="torch numpy scipy numba pillow opencv-python-headless"
if [ ! -f "$W/env/ready" ]; then
  type module >/dev/null 2>&1 || for f in /etc/profile.d/*lmod*.sh /etc/profile.d/*modules*.sh; do [ -r "$f" ] && . "$f" || true; done
  command -v uv >/dev/null || module load uv >/dev/null 2>&1 || true
  ok=
  if command -v uv >/dev/null; then
    echo "installing with uv"
    uv venv --clear --python 3.12 "$W/env" && uv pip install --python "$W/env/bin/python" $PK && ok=1 || true
  fi
  if [ -z "$ok" ]; then
    echo "installing with python3 -m venv"; rm -rf "$W/env"
    python3 -m venv "$W/env" && "$W/env/bin/python" -m pip install -q $PK && ok=1 || true
  fi
  if [ -z "$ok" ]; then
    echo "installing with the python module"; rm -rf "$W/env"; module load python || true
    python3 -m venv "$W/env" && "$W/env/bin/python" -m pip install -q $PK && ok=1 || true
  fi
  [ -n "$ok" ] && "$W/env/bin/python" -c "import torch,numpy,scipy,numba,PIL,cv2" || { echo "could not set up Python: send this log to Claude"; exit 1; }
  touch "$W/env/ready"
fi
echo "Python is ready: $("$W/env/bin/python" --version)"
