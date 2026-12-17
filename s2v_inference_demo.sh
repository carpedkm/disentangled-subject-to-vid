#!/usr/bin/env bash
# Run a bundled example. The same command is available as python s2v.py demo NAME.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# == 0 ]]; then
  set -- pig-surf
fi
exec python s2v.py demo "$@"
