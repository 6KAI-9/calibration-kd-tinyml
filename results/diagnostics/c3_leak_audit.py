"""Leak audit for C3 (looks-too-good rule). CPU only, reads no sealed shard, trains nothing.

A. Recompute accuracy and top-label adaptive-15 ECE for C1/C3 from the saved per-image predictions,
   with labels re-read from the manifests (independent of src/metrics).
B. C1 and C3 artifacts and predictions are different objects.
C. Both logit caches cover exactly the training records, all from train_quality shards.
D. Exact-duplicate images (sha1 of encoded bytes) between training records and each eval set.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path("/mnt/c/Users/chakr/Desktop/calibration-kd-tinyml")
sys.path.insert(0, str(REPO))
from src.data import loader, vww  # noqa: E402

ART = REPO / "artifacts"
manifest = json.loads((REPO / "manifests/splits_v1.json").read_text())
ok = True


def say(flag: bool, msg: str) -> None:
    global ok
    ok &= flag
    print(("PASS " if flag else "FAIL ") + msg, flush=True)


def ece_top_adaptive(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf = np.maximum(p, 1 - p)
    correct = ((p > 0.5).astype(int) == y).astype(float)
    order = np.argsort(conf, kind="stable")
    total = 0.0
    for chunk in np.array_split(order, bins):
        total += abs(correct[chunk].mean() - conf[chunk].mean()) * chunk.size
    return total / p.size


# A
labels = {
    "wv_validation": loader.split_records(manifest, "wv_validation").labels.astype(int),
    "vww_test": vww.read_vww_manifest().labels.astype(int),
}
for stem in ("c1_s1_int8_cleanrep", "c3_s1_int8_cleanrep", "c1_s1_fp32", "c3_s1_fp32"):
    for split, y in labels.items():
        d = np.load(ART / f"{stem}_{split}_predictions.npz")
        res = json.loads((REPO / f"results/{stem}_{split}.json").read_text())["metrics"]
        say(
            np.array_equal(d["labels"].astype(int), y),
            f"{stem} {split}: stored labels == manifest labels (n={y.size})",
        )
        acc = float(((d["p_person"] > 0.5).astype(int) == y).mean())
        ece = ece_top_adaptive(d["p_person"].astype(np.float64), y)
        say(
            abs(acc - res["accuracy"]) < 1e-6,
            f"{stem} {split}: accuracy recomputed {acc:.4f} vs reported {res['accuracy']:.4f}",
        )
        rep = res["ece"]["top_label_adaptive15"]
        say(
            abs(ece - rep) < 2e-3,
            f"{stem} {split}: top-label adaptive ECE recomputed {ece:.4f} vs reported {rep:.4f}",
        )

# B
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
say(
    sha(ART / "c1_s1_int8_cleanrep.tflite") != sha(ART / "c3_s1_int8_cleanrep.tflite"),
    "C1 and C3 INT8 files differ",
)
pa = np.load(ART / "c1_s1_int8_cleanrep_wv_validation_predictions.npz")["p_person"]
pb = np.load(ART / "c3_s1_int8_cleanrep_wv_validation_predictions.npz")["p_person"]
print(
    f"INFO C1 vs C3 INT8 p(person) on WV val: corr {np.corrcoef(pa, pb)[0, 1]:.3f}, "
    f"mean |diff| {np.abs(pa - pb).mean():.3f}"
)
for stem in ("c1", "c3"):
    kd = json.loads((ART / f"{stem}_s1_fp32.history.json").read_text())["provenance"][
        "kd"
    ]
    print(
        f"INFO {stem}: teacher {kd['teacher']}, cache {kd['cache']}, tau {kd['temperature']}, lambda {kd['lambda_kd']}"
    )

# C
train = loader.split_records(manifest, "wv_train_quality")
shards = manifest["source"]["shards"]
for t in ("teacher_a_s1_fp32", "teacher_b_s1_fp32"):
    c = np.load(ART / "logits" / f"{t}.npz")
    say(
        np.array_equal(c["shard"], train.shard) and np.array_equal(c["row"], train.row),
        f"{t} cache: (shard,row) == training records, n={c['shard'].size}",
    )
    splits = {shards[s]["split"] for s in set(c["shard"].tolist())}
    say(splits == {"train_quality"}, f"{t} cache: shard splits {sorted(splits)}")
val = loader.split_records(manifest, "wv_validation")
say(
    not (set(train.shard.tolist()) & set(val.shard.tolist())),
    "train and validation shards disjoint",
)


# D
def hashes(records: loader.Records) -> set[str]:
    out: set[str] = set()
    for s in sorted(set(records.shard.tolist())):
        assert shards[s]["split"] != "test", "refusing to read a sealed shard"
        rows = records.row[records.shard == s]
        imgs = pl.read_parquet(loader.DATA_DIR / shards[s]["path"], columns=["image"])[
            "image"
        ].struct.field("bytes")
        out.update(hashlib.sha1(imgs[int(r)]).hexdigest() for r in rows)
    return out


h_train = hashes(train)
h_val = hashes(val)
h_vww = {
    hashlib.sha1(b).hexdigest()
    for b in vww.iter_image_bytes(vww.VAL2014_ZIP, vww.read_vww_manifest().file_names)
}
print(
    f"INFO unique images: train {len(h_train)}, wv_val {len(h_val)}, vww_test {len(h_vww)}"
)
say(not (h_train & h_val), f"exact duplicates train/wv_val: {len(h_train & h_val)}")
say(not (h_train & h_vww), f"exact duplicates train/vww_test: {len(h_train & h_vww)}")
print("AUDIT_OK" if ok else "AUDIT_FAIL")
