#!/bin/bash
set -euo pipefail

# ── CI dependency installer for macOS ─────────────────────────────────────────

brew install opencv little-cms2 zlib

echo "=== macOS dependency installation complete ==="
