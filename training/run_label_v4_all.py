"""Full v4 relabel: test, dev, probes, train_extra, train -> data/scene_graph/labels_v4/<name>.jsonl (+ _dropped, _summary). Resumable (disk cache)."""
import json, os, sys
import label_v4 as L
S = L.DATA
JOBS = [("test", f"{S}splits/test_inputs.jsonl"), ("dev", f"{S}splits/dev_inputs.jsonl"), ("probe", f"{S}splits_v4/horizon_probe.jsonl"),
        ("train_extra", f"{S}splits_v4/train_extra.jsonl"), ("train", f"{S}splits/train_inputs.jsonl")]
if __name__ == "__main__":
    L.check_examples()
    for name, path in JOBS:
        if len(sys.argv) > 1 and name not in sys.argv[1:]:
            continue
        L.run_file(path, f"{L.OUT}{name}.jsonl", run=f"full-{name}")
    print("ALL_DONE", flush=True)
