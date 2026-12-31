#!/bin/zsh
set -eu
cd "${0:A:h}"
if [[ ! -x .venv/bin/python ]]; then
    echo '파이썬 환경을 찾지 못했습니다. README.md의 환경 복구 절차를 확인하세요.'
    exit 1
fi
exec .venv/bin/python app.py --open
