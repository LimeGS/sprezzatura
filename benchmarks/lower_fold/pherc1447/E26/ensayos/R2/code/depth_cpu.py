from test_atlas_cpu import cv2, json, model, predict, root, torch

torch.set_num_threads(2)
cv2.setNumThreads(1)
net = model.load(root / "model.safetensors", device="cpu")
if net.weights_sha256 != json.loads((root / "test.json").read_text())["weights_sha256"]:
    raise ValueError("weights")
output = {}
for group in ("control", "seam"):
    for n in (90, 91):
        for d in (0, -2, 2, -4, 4):
            tag = f"{group}-{n}-{d:+d}"
            output[tag] = predict(tag, net)
            (root / "depth-results.json").write_text(json.dumps(output, indent=2))
