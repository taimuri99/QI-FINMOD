#!/bin/bash
set -e
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then bash setup.sh; fi
if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then open http://127.0.0.1:8000; exit; fi
(sleep 3; open http://127.0.0.1:8000) &
exec bash run.sh
