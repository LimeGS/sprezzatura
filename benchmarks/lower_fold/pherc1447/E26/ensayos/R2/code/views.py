"""Post-hoc stability of five positive candidates across the eight planar symmetries."""

from test_atlas_cpu import cv2, export, json, model, np, root, splines, torch

torch.set_num_threads(2)
cv2.setNumThreads(1)
net = model.load(root / "model.safetensors", device="cpu")
if net.weights_sha256 != json.loads((root / "test.json").read_text())["weights_sha256"]:
    raise ValueError("weights")
rows = {}
for tag in ("seam-91--2", "seam-91--4", "seam-91-+2", "seam-91-+4", "control-90-+2"):
    image = np.load(root / tag / "input.npz")["image"]
    fields = model.predict(net, image, views=8)
    lines = splines.trace(fields, image > 0, **net.thresholds)
    export.export(
        root / tag / "eight",
        image,
        fields,
        lines,
        settings={"views": 8, "device": "cpu", "weights_sha256": net.weights_sha256},
    )
    rows[tag] = len(lines)
    print(tag, len(lines), flush=True)
(root / "eight.json").write_text(json.dumps(rows, indent=2))
