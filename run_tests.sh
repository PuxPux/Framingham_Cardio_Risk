#!/bin/bash
set -e

echo "Running Framingham test suite..."
./venv/bin/python -m pytest -v
echo "All tests passed!"