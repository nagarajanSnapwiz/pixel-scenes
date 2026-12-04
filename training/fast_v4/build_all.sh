#!/bin/zsh
O=../runs/quant/v4_fast
b() { nice -n 15 ../.venv-export/bin/python build_fast.py "$@" 2>&1 | grep -v Warning | tail -3; }
b $O/dq8_sub.onnx --layers dq8 --head sub
b $O/nb8b64_sub.onnx --layers nb8:64 --head sub
b $O/nb8b32_sub.onnx --layers nb8:32 --head sub
b $O/dq8_last.onnx --layers dq8 --head last
b $O/fp32_sub.onnx --layers fp32 --head sub
b $O/nb8b64_subnb8.onnx --layers nb8:64 --head subnb8
