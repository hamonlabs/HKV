#!/bin/sh
# Print the first Python 3.12-3.14 interpreter on PATH (for `"$PY" -m venv .venv`).
# If none is found, print the exact command to install one and exit 1. Non-interactive.
#
#   PY=$(sh scripts/hamon_pick_python.sh) || exit 1
for py in python3.14 python3.13 python3.12 python3; do
    if command -v "$py" >/dev/null 2>&1 \
        && "$py" -c 'import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] <= (3, 14) else 1)' 2>/dev/null; then
        command -v "$py"
        exit 0
    fi
done
found=$(python3 --version 2>/dev/null || echo "not installed")
echo "No Python 3.12-3.14 found on PATH (python3 is: $found)." >&2
if command -v brew >/dev/null 2>&1; then
    echo "Install one with:  brew install python@3.12" >&2
else
    echo "Install Homebrew (https://brew.sh), then:  brew install python@3.12" >&2
    echo "or install Python 3.12 from https://www.python.org/downloads/macos/" >&2
fi
echo "Then run the setup block again." >&2
exit 1
