"""Compare already color-managed 8-bit 4K outputs without resizing."""

import json
from build import artifact
from metrics import compare

results = {
    label: compare(artifact / "p150-4k.png", artifact / file)
    for label, file in [("vs_proxy", "timing4k.png"), ("vs_original", "metal.png")]
}
print(results)
(artifact / "quality4k.json").write_text(json.dumps(results, indent=2) + "\n")
