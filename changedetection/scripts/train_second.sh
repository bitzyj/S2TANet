#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python -m changedetection.train --config changedetection/configs/second.yaml "$@"
