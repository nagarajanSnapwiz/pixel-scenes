#!/bin/zsh
# Build web/models/smollm2-scene-v5-fast/ from an mlx-lm v5 checkpoint, the same way as smollm2-scene-v4-fast:
#   1. mlx_to_hf.py: merge the trained tensors into the fp32 base -> runs/smollm2-scene-v5_epN (HF, rope_theta 100000)
#   2. export_browser.py: optimum fp32 ONNX (rope theta checked in the graph) + model_int8wo.onnx (QUANT_v4 decision: int8 weight-only)
#   3. fast_v4/build_fast.py --layers dq8 --head sub: the same int8 per-channel weights (DequantizeLinear) as int8wo, int8 tied table for the
#      embedding, last-position logits over the v5 token subset (build_vocab_subset_v5.py, 18,097 ids)
#   4. fast_v4/split_chunks.py: 10 chunk graphs (3 decoder layers each) + chunks.json (bytes + sha256 added here)
#   5. tokenizer / config files copied from the v4 bundle (identical tokenizer), planner.json + README.md written by write_planner_v5.py
# usage: build_bundle_v5.sh EPOCH_ITER   (e.g. 0003303)          run throttled: nice -n 15 taskpolicy -b zsh build_bundle_v5.sh 0003303
set -e
IT=$1; EP=$2
T=${0:A:h}; PIX=${T:h}; SG=~/experiments/scene-project/experiments/scene_graph
PY=$SG/.venv/bin/python; PYX=$SG/.venv-export/bin/python
HF=$T/runs/smollm2-scene-v5_ep$EP; Q=$T/runs/quant_v5; B=$PIX/web/models/smollm2-scene-v5-fast
mkdir -p $Q $B/onnx
[ -f $HF/model.safetensors ] || (cd $T && $PY mlx_to_hf.py runs/smollm2-scene-v5/adapters/${IT}_adapters.safetensors $HF)
[ -f $Q/onnx/model.onnx ] || $PYX $T/export_browser.py $HF $Q --recipe int8wo --tok $PIX/web/models/smollm2-scene-v4-fast
[ -f $Q/vocab_subset.json ] || $PY $T/build_vocab_subset_v5.py $Q/vocab_subset.json
$PYX $T/fast_v4/build_fast.py $Q/dq8_sub.onnx --fp32 $Q/onnx/model.onnx --layers dq8 --head sub --subset $Q/vocab_subset.json
rm -f $B/onnx/model_c*.onnx(N)
$PYX $T/fast_v4/split_chunks.py $Q/dq8_sub.onnx $B/onnx 10
$PY - $B/onnx/chunks.json <<'EOF'
import hashlib, json, os, sys
p = sys.argv[1]; d = os.path.dirname(p); m = json.load(open(p))
for c in m:
    c["bytes"] = os.path.getsize(f"{d}/{c['file']}"); c["sha256"] = hashlib.sha256(open(f"{d}/{c['file']}", "rb").read()).hexdigest()
json.dump(m, open(p, "w"), indent=1)
EOF
cp $Q/vocab_subset.json $B/vocab_subset.json
for f in config.json generation_config.json merges.txt special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do cp $PIX/web/models/smollm2-scene-v4-fast/$f $B/$f; done
cmp -s $HF/config.json $B/config.json || echo "note: HF config.json differs from the v4 bundle's (kept the v4 bundle's: same architecture)"
du -sh $B
