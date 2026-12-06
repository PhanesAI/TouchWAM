"""Constants from the audited metadata-only Bench2Dex publication."""
import hashlib

REGIONS = [f"{s}.{f}.tip" for s in ("right", "left")
           for f in ("thumb", "index", "middle", "ring", "pinky")]
SITES = [r.replace(".tip", "_elastomer").replace(".", "_") for r in REGIONS]
UNIFY = ["0-8", "10-12", "14-26", "28-31", "34-42", "44-46", "48-60", "62-65"]
SCHEMA = "bench2dex_touchwam_native_v1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()

