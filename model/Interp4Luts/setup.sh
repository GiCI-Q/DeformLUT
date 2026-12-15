#!/usr/bin/env bash
set -e

python setup.py build_ext --inplace

if [ -d "build" ]; then
    rm -rf build
fi
