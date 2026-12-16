#!/usr/bin/env bash
# Source for one-step setup and activation. Running with bash only prepares the files.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  bash "${BASH_SOURCE[0]}" "$@" || return $?
  if [[ " $* " != *" --help "* && " $* " != *" -h "* ]]; then
    source "$(dirname -- "${BASH_SOURCE[0]}")/env_v11.sh" || return $?
  fi
  return 0
fi

set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ " $* " == *" --help "* || " $* " == *" -h "* ]]; then
  exec "${CFEG_PYTHON:-python3}" scripts/restore_v11.py --help
fi
if [[ -n "${CFEG_V11_HOME:-}" && "$CFEG_V11_HOME" != /* ]]; then
  echo 'Set CFEG_V11_HOME to an absolute path.' >&2
  exit 2
fi

py=.venv-v11/bin/python
check_python() {
  "$1" -c 'import sys
if not (3, 11) <= sys.version_info[:2] <= (3, 13):
    sys.exit("V11 requires Python 3.11–3.13. Set CFEG_PYTHON before first setup.")'
}
if [[ ! -x "$py" ]]; then
  check_python "${CFEG_PYTHON:-python3}"
  "${CFEG_PYTHON:-python3}" -m venv .venv-v11
fi
check_python "$py"
if ! "$py" -c 'import importlib.metadata as m
for line in open("requirements-v11.txt"):
    if "==" in line:
        package, version = line.strip().split("==")
        if m.version(package).partition("+")[0] != version:
            raise SystemExit(1)' 2>/dev/null; then
  if [[ " $* " == *" --offline "* ]]; then
    echo 'The V11 environment is incomplete. Run the setup online once.' >&2
    exit 1
  fi
  "$py" -m pip install --disable-pip-version-check --index-url https://download.pytorch.org/whl/cpu \
    "$(grep '^torch==' requirements-v11.txt)"
  "$py" -m pip install --disable-pip-version-check -r requirements-v11.txt
fi
"$py" scripts/restore_v11.py "$@"
source scripts/env_v11.sh
"$py" scripts/decode_episodic_v11.py --bundle "$CFEG_V11_MODELS/soft.pt" --describe
echo 'V11 ready. For a new shell run: source scripts/env_v11.sh'
