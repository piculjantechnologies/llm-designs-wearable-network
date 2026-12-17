#!/usr/bin/env python3
"""Write the three maps from anonymous participant ids to OpenMHC user ids that src/build_nn_raw.py and
src/score_predictions.py read.

In the study these maps were written by scripts that are not part of this repository. This
script applies the same rule and was checked to give the author's three maps, row for row:

  the participants of a split who are in the cohort of at least one of the 32 tasks are sorted by OpenMHC user id
  and get 'tr', 'va' or 'te' followed by their five-digit rank, starting at 00000.

The maps hold OpenMHC user ids. They are participant-level data: keep them on the machine that holds the data and
never commit them.

Usage (from the repository root):
    python -I tools/make_id_maps.py BUNDLE_ROOT [--out-root DIR]
Writes, under the current folder or DIR:
    data/derived/labeltrained/train_index.csv                               custom_id, user_id
    data/derived/requests_zs_v0.2_<version>/{validation,test}_index.csv     custom_id, user_id, n_days
(n_days = the number of eligible days of the first task that includes the participant.) Prints counts only.
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import pandas as pd
from openmhc_data import load_lookup, load_split, task_index, task_types

if __name__ == "__main__":
    args = sys.argv[1:]
    out_root = "."
    if "--out-root" in args:
        i = args.index("--out-root"); out_root = args[i + 1]; del args[i:i + 2]
    if len(args) != 1:
        sys.exit(__doc__)
    bundle = args[0]
    version = json.load(open(os.path.join(bundle, "dataset_version.json")))["version"]
    split, lookup = load_split(bundle), load_lookup(bundle)
    idx = {t: task_index(lookup, t) for t in task_types(bundle)}
    paths = {"train": os.path.join(out_root, "data", "derived", "labeltrained", "train_index.csv"),
             "validation": os.path.join(out_root, "data", "derived", f"requests_zs_v0.2_{version}", "validation_index.csv"),
             "test": os.path.join(out_root, "data", "derived", f"requests_zs_v0.2_{version}", "test_index.csv")}
    for s, code in (("train", "tr"), ("validation", "va"), ("test", "te")):
        users = sorted(u for u in map(str, split[s]) if any(u in idx[t] for t in idx))
        rows = []
        for i, u in enumerate(users):
            first = next(t for t in idx if u in idx[t])
            rows.append((f"{code}{i:05d}", u, len(idx[first][u][1])))
        d = pd.DataFrame(rows, columns=["custom_id", "user_id", "n_days"])
        if s == "train":
            d = d[["custom_id", "user_id"]]
        os.makedirs(os.path.dirname(paths[s]), exist_ok=True)
        d.to_csv(paths[s], index=False)
        print(f"{s}: {len(d):,} participants -> {paths[s]}")
