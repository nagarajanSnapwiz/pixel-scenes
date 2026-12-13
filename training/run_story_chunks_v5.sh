#!/bin/zsh
# Generate + label training stories in seed chunks (resumable: every API response is cached).  usage: run_story_chunks_v5.sh START N CHUNK
PY=${PY:-$HOME/experiments/scene-project/experiments/scene_graph/.venv/bin/python}
cd "$(dirname "$0")"
start=$1; n=$2; chunk=${3:-1000}
for ((s=start; s<start+n; s+=chunk)); do
  $PY gen_stories_v5.py --start $s --n $chunk --out ../data/story_v5/train_chunks/gen_$s.jsonl --effort none || exit 1
  $PY label_story_v5.py --inputs ../data/story_v5/train_chunks/gen_$s.jsonl --out ../data/story_v5/train_chunks/labels_$s.jsonl --effort low || exit 1
done
