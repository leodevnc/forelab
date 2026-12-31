#!/bin/zsh
set -eu
cd "${0:A:h}"
if [[ ! -x .venv/bin/python ]]; then
    echo 'Python environment missing. Follow the setup instructions in README.md.'
    exit 1
fi
exec .venv/bin/python app.py --open
