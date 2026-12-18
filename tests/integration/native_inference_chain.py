"""Run both CPU model workers and the disk solver on the same synthetic CT.

Only this test driver uses Python. No training framework, installed SDK,
external models, network, or scientific Python packages are needed.
"""

import argparse
import ast
import hashlib
import itertools
import json
import math
import socket
import struct
import subprocess
import tempfile
import zipfile
import zlib
from pathlib import Path


def require(condition: bool, message: object) -> None:
    if not condition:
        raise AssertionError(message)


def digest(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


class Weights:
    """Build compact CPU float tensors with explicit convolution weights."""

    def __init__(self) -> None:
        self.tensors: dict[str, tuple[tuple[int, ...], list[float]]] = {}

    def add(self, name: str, *shape: int) -> list[float]:
        values = [0.0] * math.prod(shape)
        self.tensors[name] = (shape, values)
        return values

    def conv(
        self, name: str, inputs: int = 8, outputs: int = 8, size: int = 1
    ) -> list[float]:
        return self.add(name + ".weight", outputs, inputs, size, size, size)

    def norm(self, name: str, channels: int = 8) -> None:
        self.add(name + ".weight", channels)[:] = [1.0] * channels
        self.add(name + ".bias", channels)

    def save(
        self,
        path: Path,
        group: str,
        *,
        cfg: dict[str, str | float | bytes] | None = None,
        ema: "Weights | None" = None,
    ) -> None:
        # Write the same stored zip and protocol-2 tensor records as the
        # checkpoint reader test in engine/tests/nn.cpp. Never unpickle data.
        def text(value: str) -> bytes:
            return b"X" + struct.pack("<I", len(value)) + value.encode("ascii")

        def integer(value: int) -> bytes:
            return b"J" + struct.pack("<i", value)

        def numbers(shape: list[int] | tuple[int, ...]) -> bytes:
            return b"(" + b"".join(map(integer, shape)) + b"t"

        with zipfile.ZipFile(path, "x") as archive:
            data = bytearray(b"\x80\x02}(")
            if cfg:
                data += text("cfg") + b"}("
                for key, value in cfg.items():
                    if isinstance(value, bytes):
                        data += text(key) + value
                        continue
                    data += text(key) + (
                        text(value)
                        if isinstance(value, str)
                        else b"G" + struct.pack(">d", value)
                    )
                data += b"u"
            data += text(group) + b"}("
            items = list(self.tensors.items())
            if ema:
                items.extend(ema.tensors.items())
            for index, (name, (shape, values)) in enumerate(items):
                if index == len(self.tensors):
                    data += b"u" + text("ema_model") + b"}("
                strides = [math.prod(shape[i + 1 :]) for i in range(len(shape))]
                data += text(name) + b"ctorch._utils\n_rebuild_tensor_v2\n(("
                data += text("storage") + b"ctorch\nFloatStorage\n" + text(str(index))
                data += text("cpu") + integer(len(values)) + b"tQ" + integer(0)
                data += (
                    numbers(shape)
                    + numbers(strides)
                    + b"\x89ccollections\nOrderedDict\n)RtR"
                )
                archive.writestr(
                    zipfile.ZipInfo(f"tiny/data/{index}"),
                    struct.pack(f"<{len(values)}f", *values),
                )
            archive.writestr(zipfile.ZipInfo("tiny/data.pkl"), data + b"uu.")
            archive.writestr(zipfile.ZipInfo("tiny/version"), b"3\n")


def fibre_checkpoint(path: Path, *, both: bool = False) -> None:
    # The bright ridge passes through the encoder skip into class one.
    w = Weights()

    def unit(name: str, inputs: int = 1) -> list[float]:
        w.norm(name + ".norm", 1)
        return w.conv(name + ".conv", inputs, 1)

    unit("encoder.stem.convs.0")[0] = 1
    for stage in range(2):
        for layer in (1, 2):
            unit(f"encoder.stages.{stage}.blocks.0.conv{layer}")
    w.conv("decoder.transpconvs.0", 1, 1, 2)
    unit("decoder.stages.0.convs.0", 2)[1] = 1
    head = w.conv("decoder.seg_layers.0", 1, 4)
    bias = w.add("decoder.seg_layers.0.bias", 4)
    head[1] = 2
    bias[0] = 5
    if both:
        head[2] = -1
        bias[2] = 4
    w.save(path, "fibre_unet")


def winding_checkpoint(
    path: Path,
    *,
    surface: bool = False,
    fault: str = "",
    ramp: bool = False,
    turns: float | str | bytes | None = "0.25",
    ct_norm: str | bytes | None = None,
) -> None:
    # Keep the retired architecture only as a negative fixture.
    # One attention block and the remaining residual branches have zero weights.
    w = Weights()

    def unit(name: str, inputs: int = 8) -> None:
        w.conv(name + ".conv", inputs)
        w.norm(name + ".norm")

    def block(name: str, inputs: int = 8) -> list[float]:
        w.conv(name + ".first", inputs)
        w.norm(name + ".norm_first")
        w.conv(name + ".second")
        w.norm(name + ".norm_second")
        if inputs != 8:
            return w.conv(name + ".skip", inputs)
        return []

    base = "backbone." if surface else "atlas.backbone."
    enc = base + "down_projection."
    unit(enc + "stem.convs.0", 1)
    for i in range(4):
        stage = f"{enc}stages.{i}.blocks.0."
        unit(stage + "conv1")
        unit(stage + "conv2")
        if i:
            unit(stage + "skip.0")
    w.conv(enc + "final_proj")
    w.add(base + "cls_token", 1, 1, 8)
    w.add(base + "reg_token", 1, 1, 8)
    w.norm(base + "norm")
    attn = base + "blocks.0."
    for name in ("norm1", "norm2", "attn.q_norm", "attn.k_norm"):
        w.norm(attn + name)
    for name, width in (
        ("attn.qkv", 24),
        ("attn.proj", 8),
        ("mlp.fc1", 16),
        ("mlp.fc2", 8),
    ):
        w.add(attn + name + ".weight", width, 8)
    w.add(attn + "rope_embed.radii", 1, 4)
    w.add(attn + "rope_embed.angles", 1, 4, 2)
    if surface:
        # v2 has an orientation tensor and a pooled phasor head. Set Q to
        # diag(-1,-1,2) in ZYX, with a constant quarter-turn refinement.
        for name in (
            "tokens_proj",
            "proj_24",
            "proj_48",
            "proj_96",
            "skip1_proj",
            "skip2_proj",
            "skip0_proj",
        ):
            w.conv("decoder." + name + ".0", 9 if name == "skip0_proj" else 8)
            w.norm("decoder." + name + ".1")
        for name in ("bottom1", "bottom2", "block_48", "block_96", "block_192"):
            block("decoder." + name, 16 if name.startswith("block") else 8)
        for name in ("band", "phi_24", "delta_phi_48", "delta_phi_96"):
            w.conv("heads." + name, outputs=1)
        w.conv("heads.Q.0")
        w.norm("heads.Q.1")
        w.conv("heads.Q.3", outputs=5)
        w.add("heads.Q.3.bias", 5)[:2] = [-1, -1]
        block("heads.phasor.e0", 23)
        block("heads.phasor.e1")
        block("heads.phasor.u0", 16)
        for name in ("ev_proj", "out_proj"):
            w.conv("heads.phasor." + name, outputs=1)
        w.add("heads.phasor.ev_proj.bias", 1)
        w.add("heads.phasor.out_proj.bias", 1)[0] = 10  # tanhf(10) rounds to 1
        cfg: dict[str, str | float | bytes] = {"pooled_phasor_grid": "4"}
        if ct_norm is not None:
            cfg["ct_norm"] = ct_norm
        if turns is not None:
            cfg["pooled_phasor_max_turns"] = turns
        # Leave a complete raw model with a different band prediction. The
        # averaged parameters must win, or fail if the EMA group is damaged.
        ema = Weights()
        ema.tensors = w.tensors.copy()
        ema.add("heads.band.bias", 1)
        if ramp:
            # Route CT contrast through the half-resolution skip to the phase
            # residual. Bias keeps the ramp positive through both ReLUs.
            # Small projections keep channel normalisation in its linear range.
            def values(key: str) -> list[float]:
                return ema.tensors[key][1]

            for unit_name in ("stem.convs.0", "stages.1.blocks.0.skip.0"):
                values(enc + unit_name + ".conv.weight")[0] = 0.0003
                values(enc + unit_name + ".norm.bias")[0] = 1
            values("decoder.skip1_proj.0.weight")[0] = 1
            values("decoder.skip1_proj.1.bias")[0] = 4
            values("decoder.block_96.skip.weight")[8] = 1
            # Place the -1.65 level on the affine ramp, clear of the ridge.
            values("heads.delta_phi_96.weight")[0] = 6
            values("heads.band.bias")[0] = 4
        w.add("heads.band.bias", 1)[0] = 2
        if fault == "shape":
            # Same number of values, incompatible dimensions in the raw model.
            w.add("heads.band.bias", 1, 1)
        elif fault == "extra":
            ema.add("heads.phi_24.bias", 1)
        elif fault:
            del ema.tensors[fault]
        w.save(path, "model", cfg=cfg, ema=ema)
        return
    dec = "atlas.decoder."
    for name in ("tokens", "skip0", "skip1", "skip2", "normal"):
        w.conv(dec + name + ".0")
        w.norm(dec + name + ".1")
    for name in ("up1", "up2"):
        w.conv(dec + name, size=2)
    w.conv(dec + "up0", outputs=16, size=2)
    block(dec + "bottom")
    block(dec + "block2", 16)
    w.conv(dec + "block1.first", 16)
    w.norm(dec + "block1.norm_first")
    w.conv(dec + "block1.second", outputs=16)
    w.norm(dec + "block1.norm_second", 16)
    block(dec + "block0", 17)[16] = 1
    w.add(dec + "block0.skip.bias", 8)[0] = 4
    block(dec + "refine")
    w.conv(dec + "band", outputs=1)
    w.add(dec + "band.bias", 1)[0] = 4
    w.conv(dec + "normal.3", outputs=3)
    w.add(dec + "normal.3.bias", 3)[0] = 1
    w.conv("token_ctx.0")
    w.norm("token_ctx.1")
    block("embed_head.0", 16)
    w.conv("embed_head.1")
    block("phase_head.0", 16)[0] = 1
    block("phase_head.1")
    w.conv("phase_head.2", outputs=1)[0] = 1
    w.save(path, "model")


def check_surface(path: Path) -> None:
    # Check all reduced nodes, including the XYZ conversion of the Q eigenvector.
    with zipfile.ZipFile(path) as archive:
        require("embedding.npy" not in archive.namelist(), path)
        for name, fmt, values in (
            ("surface_prob", "f", (0.5,)),
            ("normal_xyz", "f", (1.0, 0.0, 0.0)),
            ("phase", "f", (0.25,)),
            ("grad_phi_xyz", "d", (0.0, 0.0, 0.0)),
        ):
            data = archive.read(name + ".npy")
            require(data[:8] == b"\x93NUMPY\x01\x00", name)
            start = 10 + struct.unpack_from("<H", data, 8)[0]
            nodes = struct.unpack(f"<{16**3 * len(values)}{fmt}", data[start:])
            require(nodes == values * 16**3, (name, nodes[:3]))


def field_values(path: Path, checksum: str) -> tuple[float, ...]:
    """Check the actual grid values as well as the solver receipt."""
    require(digest(path) == checksum, path)
    data = path.read_bytes()
    require(data[:8] == b"\x93NUMPY\x01\x00", path)
    start = 10 + struct.unpack_from("<H", data, 8)[0]
    header = ast.literal_eval(data[10:start].decode("ascii"))
    require(
        header == {"descr": "<f8", "fortran_order": False, "shape": (16, 16, 16)}, path
    )
    values = struct.unpack("<4096d", data[start:])
    require(all(map(math.isfinite, values)), path)
    return values


def pixels(path: Path, shape_yx: list[int], fmt: str = "f") -> list[float]:
    """Read the single deflated tile in this small native TIFXYZ product."""
    raw = path.read_bytes()
    require(raw[:4] == b"II*\0", path)
    offset = struct.unpack_from("<I", raw, 4)[0]
    count = struct.unpack_from("<H", raw, offset)[0]
    entries = raw[offset + 2 : offset + 2 + 12 * count]
    tag = {t: v for t, _, _, v in struct.iter_unpack("<HHII", entries)}
    width, height, stride = tag[256], tag[257], tag[322]
    require([height, width] == shape_yx, path)
    sample = struct.Struct("<" + fmt)
    require(0 < width <= stride and 0 < height <= tag[323], path)
    require(tag[259] == 8 and tag[258] == 8 * sample.size, path)
    data = zlib.decompress(raw[tag[324] : tag[324] + tag[325]])
    return [
        sample.unpack_from(data, (row * stride + col) * sample.size)[0]
        for row in range(height)
        for col in range(width)
    ]


def check_render(directory: Path, meta: dict) -> dict[int, tuple[float, float]]:
    # Trilinear sampling in the ramp reproduces the affine CT intensity.
    # The extracted level stays clear of the synthetic ridge at X=23.
    shape = meta["shape_yx"]
    mask = pixels(directory / "mask.tif", shape, "B")
    valid = [i for i, flag in enumerate(mask) if flag]
    require(len(valid) == meta["geometry_pixels"] > 0, meta)
    require(
        meta["ct_pixels"] == [len(valid)] * 3
        and meta["depth_offsets_um"] == [-8, 0, 8],
        meta,
    )
    require(meta["physical_acceptance"] is False, meta)
    x, z, nx, nz = (
        pixels(directory / f"{name}.tif", shape)
        for name in ("x", "z", "normal-x", "normal-z")
    )
    center = {}
    for j, depth in enumerate((-1, 0, 1)):
        layer = pixels(directory / f"layers/{j:04d}.tif", shape)
        layer_mask = pixels(directory / f"layers/{j:04d}-mask.tif", shape, "B")
        for i in valid:
            require(
                layer_mask[i] and math.isfinite(x[i]) and math.isfinite(layer[i]),
                (i, j),
            )
            u, v = x[i] + depth * nx[i], z[i] + depth * nz[i]
            require(0 <= u < 22 and 0 <= v <= 31, (i, u, v))
            expected = 10 + 3 * u + v
            # Allow one float32 rounding at these intensities.
            require(abs(layer[i] - expected) <= 2**-17, (i, j, layer[i], expected))
            if depth == 0:
                center[i] = (x[i], layer[i])
    return center


def check_surface_config(worker: Path, root: Path) -> None:
    quant = worker.with_name("sprezzatura-nn-quant")
    for i, norm in enumerate(("zscore_nonzero", "unknown", b"N")):
        path = root / f"norm-{i}.pt"
        winding_checkpoint(path, surface=True, ct_norm=norm)
        result = subprocess.run(
            [worker, "surface-maps", "cpu", path, "32"],
            check=False,
            input=b"",
            capture_output=True,
            env={"SPREZZATURA_NN_CHECKPOINT_SHA256": digest(path)},
        )
        require(result.returncode and b"ct_norm" in result.stderr, result.stderr)
    for i, turns in enumerate(
        (b"N", b"}", b"]", None, 8.0000004, math.inf, math.nan, "1bad", 0.0000004, 8.0)
    ):
        path = root / f"turns-{i}.pt"
        winding_checkpoint(path, surface=True, turns=turns)
        valid = turns in (None, 0.0000004, 8.0)
        commands = [[worker, "surface-maps", "cpu", path, "32"]]
        if quant.exists() and not valid:
            commands.append([quant, "cpu", "winding", path, "32", "bf16"])
        for cmd in commands:
            result = subprocess.run(
                cmd,
                check=False,
                input=bytes(32**3),
                capture_output=True,
                env={"SPREZZATURA_NN_CHECKPOINT_SHA256": digest(path)},
                timeout=30,
            )
            if valid:
                require(result.returncode == 0, result.stderr)
            else:
                require(
                    result.returncode and b"invalid phasor record" in result.stderr,
                    (turns, result.stderr),
                )


def check_stream(worker: Path, root: Path, weights: Path) -> None:
    check_surface_config(worker, root)
    stage = root / "stream-check"
    stage.mkdir()
    env = {"PATH": "/nonexistent", "SPREZZATURA_NN_CHECKPOINT_SHA256": digest(weights)}
    args = ["--stream", "64", "16", "2", "fp32", "eager", "both"]
    invalid = root / "invalid.pt"
    for fault in ("cannot open the file", "SHA-256 mismatch"):
        for command in (
            ["fibre-unet", "cpu", invalid, stage, *args],
            ["surface-maps", "cpu", invalid, "32"],
        ):
            proc = subprocess.run(
                [worker, *command],
                check=False,
                env=env
                if command[0] == "fibre-unet"
                else {
                    "PATH": "/nonexistent",
                    "SPREZZATURA_NN_CHECKPOINT_SHA256": digest(root / "surface.pt"),
                },
                cwd=stage,
                input=b"",
                capture_output=True,
                timeout=15,
            )
            require(proc.returncode and fault.encode() in proc.stderr, proc.stderr)
            require(not proc.stdout and not any(stage.iterdir()), "output on failure")
        require(invalid.exists() == (fault == "SHA-256 mismatch"), fault)
        invalid.write_bytes(b"invalid zip")

    # Independent scalar reference for the two-level skip fixture. The bright
    # voxel repeats every eight columns. Shift pairs of rows and planes by
    # different even offsets to preserve pooling and expose Y/Z transposes.
    def volume(line: bytes, step: int, side: int) -> bytes:
        data = bytearray()
        for z in range(0, side, step):
            for y in range(0, side, step):
                offset = (2 * (y // 2) + 6 * (z // 2)) % 8 // step
                data.extend((line[offset:] + line[:offset]) * (side // 8))
        return bytes(data)

    def reference(pattern: bytes) -> bytes:
        row = list(map(float, pattern))
        for i in range(3):
            mean = sum(row) / 8
            var = sum((v - mean) ** 2 for v in row) / 8
            scale = max(10, math.sqrt(var)) if i == 0 else math.sqrt(var + 1e-5)
            row = [(v - mean) / scale for v in row]
            if i:
                row = [v if v >= 0 else v * (0.01 ** (3 - i)) for v in row]
        result = bytearray()
        for step in (1, 2):
            for family in (1, 2):
                p = []
                for v in row:
                    logits = [5, 2 * v, 4 - v, 0]
                    p.append(math.exp(logits[family]) / sum(map(math.exp, logits)))
                line = bytes(
                    round(255 * sum(p[j : j + step]) / step) for j in range(0, 8, step)
                )
                result.extend(volume(line, step, 32))
        return bytes(result)

    host, child = socket.socketpair()
    with (
        host,
        child,
        subprocess.Popen(
            [worker, "fibre-unet", "cpu", weights, stage, *args],
            env=env,
            stdin=child,
            stdout=subprocess.DEVNULL,
        ) as worker_process,
    ):
        child.close()
        host.settimeout(30)
        try:
            with host.makefile("rb") as stream:
                require(stream.read(1) == b"R", "stream startup")
                patterns = [
                    bytes([0] * i + [v] + [0] * (7 - i))
                    for i, v in ((0, 2), (3, 40), (6, 210))
                ]
                expected_maps = {pattern: reference(pattern) for pattern in patterns}
                for expected in expected_maps.values():
                    offset = 0
                    for side in (32, 16):
                        size = side**3
                        first = expected[offset : offset + size]
                        second = expected[offset + size : offset + 2 * size]
                        offset += 2 * size
                        require(
                            max(abs(x - y) for x, y in zip(first, second, strict=True))
                            > 2,
                            "family swap",
                        )
                        for channel in (first, second):
                            require(max(channel) - min(channel) > 2, "constant family")
                            require(
                                any(
                                    abs(
                                        channel[(z * side + y) * side + x]
                                        - channel[(y * side + z) * side + x]
                                    )
                                    > 2
                                    for z, y, x in itertools.product(
                                        range(side), repeat=3
                                    )
                                ),
                                "Y/Z transpose",
                            )
                for a, b in itertools.combinations(expected_maps.values(), 2):
                    for region in (
                        slice(0, 32768),
                        slice(32768, 65536),
                        slice(65536, 69632),
                        slice(69632, None),
                    ):
                        require(
                            max(
                                abs(x - y)
                                for x, y in zip(a[region], b[region], strict=True)
                            )
                            > 2,
                            "indistinguishable windows",
                        )
                for batch in (patterns[:2], patterns[2:]):
                    host.sendall(b"B" + struct.pack("<I", len(batch)))
                    for pattern in batch:
                        host.sendall(volume(pattern, 1, 64))
                    require(stream.read(1) == b"Y", "batch reply")
                    for pattern in batch:
                        expected = expected_maps[pattern]
                        actual = stream.read(len(expected))
                        delta = max(
                            abs(a - b) for a, b in zip(actual, expected, strict=True)
                        )
                        require(delta <= 1, (pattern, delta))
            host.shutdown(socket.SHUT_WR)
            require(worker_process.wait(timeout=15) == 0, "stream failed")
        finally:
            if worker_process.poll() is None:
                worker_process.kill()


def check_crossed_layers(worker: Path, *, contact: bool, mirror: bool = False) -> None:
    # Independent analytic ground truth from the historical SDK-082 fixture.
    raw = bytearray()
    for family in (0, 1):
        for plane in range(96):
            z = 95 - plane if mirror else plane
            depth = abs((z - 8 * family + 8) % 16 - 8)
            for y in range(96):
                for x in range(96):
                    lane = abs(((y if family else x) - 2) % 12 - 6)
                    dz = depth
                    if contact and x > 60 and abs(z - 49.5) < 6:
                        dz = math.inf if family else min(abs(z - 48), abs(z - 51))
                    raw.extend(
                        struct.pack("<f", 0.9 * math.exp(-(lane**2) / 8 - dz**2 / 5.12))
                    )
    data = subprocess.run(
        [worker, "ridge", "cpu", "96", "16"],
        input=raw,
        capture_output=True,
        check=True,
        timeout=60,
    ).stdout
    offset = 0
    for family in (0, 1):
        (count,) = struct.unpack_from("<I", data, offset)
        offset += 4
        require(count > 1000, (family, count))
        boundary = set()
        for _ in range(count):
            node = struct.unpack_from("<10f", data, offset)
            offset += 40
            x, _, z = node[:3]
            if mirror:
                z = 95 - z
            require(all(map(math.isfinite, node)), node)
            require(all(15 < p < 80 for p in node[:3]), node)
            if contact:
                require(x <= 60 or abs(z - 49.5) >= 6, node)
                if family == 1 and round(x) >= 60 and abs(z - 56) < 0.2:
                    boundary.add((round(x), round(node[1])))
            require(abs((node[family] - 2) % 12 - 6) < 0.2, node)
            require(abs((z - 8 * family + 8) % 16 - 8) < 0.2, node)
            require(abs(node[4 - family]) > 0.98 and abs(node[8]) > 0.95, node)
        if contact and family == 1:
            require(
                boundary == {(x, y) for x in range(60, 80) for y in range(20, 80, 12)},
                boundary,
            )
    require(offset == len(data), "trailing ridge data")


def exercise(binary: Path, root: Path, provider: Path | None = None) -> None:
    def write(name: str, obj: dict) -> None:
        (root / name).write_text(json.dumps(obj), encoding="utf-8")

    def read(name: str | Path) -> dict:
        return json.loads((root / name).read_text(encoding="utf-8"))

    def run(*args: str | Path, model: str | None = None) -> dict:
        env = {"PATH": "/nonexistent"}
        if model:
            env["SPREZZATURA_NN_CHECKPOINT_SHA256"] = digest(root / model)
            args += ("--device", "cpu", "--checkpoint", model)
            if provider is not None:
                args += ("--provider", provider)
        proc = subprocess.run(
            [binary, *args],
            cwd=root,
            env=env,
            text=True,
            capture_output=True,
            check=False,
            timeout=120,
        )
        if proc.returncode:
            raise RuntimeError(f"{args} failed: {proc.stderr} {proc.stdout}")
        return json.loads(proc.stdout)

    ct = bytes(
        240 if x == 23 and abs(y - 16) <= 4 else 10 + 3 * x + z
        for z in range(32)
        for y in range(32)
        for x in range(32)
    )
    header = (
        b"{'descr': '|u1', 'fortran_order': False, 'shape': (32,32,32), }".ljust(117)
        + b"\n"
    )
    (root / "ct.npy").write_bytes(
        b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + ct
    )
    fibre_checkpoint(root / "qual.pt")
    winding_checkpoint(root / "surface.pt", surface=True)
    worker = provider or binary.with_name("sprezzatura-nn")
    fibre_checkpoint(root / "both.pt", both=True)
    check_stream(worker, root, root / "both.pt")
    check_crossed_layers(worker, contact=False)
    check_crossed_layers(worker, contact=True)
    winding_checkpoint(root / "atlas.pt")
    pitch = [8] * 3
    origin = [0] * 3
    frame = "synthetic/ramp"
    write(
        "fibres.json",
        {
            "schema": "sprezzatura-fibres-v1",
            "ct": "ct.npy",
            "spacing_xyz": pitch,
            "window": 64,
            "border": 16,
            "batch": 1,
            "readers": 1,
            "tracers": 1,
            "precision": "fp32",
            "pair_lags_um": [32],
        },
    )
    run("fibres", "--config", "fibres.json", "--output", "fibres", model="qual.pt")
    fibres = read("fibres/fibres.json")
    (count,) = fibres["pairs"]["counts"]
    pairs = (root / "fibres/pairs.bin").read_bytes()
    require(fibres["status"] == "TRACED" and fibres["worker_exit"] == "clean", fibres)
    require(fibres["checkpoint_sha256"] == digest(root / "qual.pt"), fibres)
    require(fibres["windows"]["predicted"] == 1 and count > 0, fibres)
    require(pairs[:8] == b"SPZPAIR1" and len(pairs) == 8 + count * 32, fibres)
    # The ridge tracer can skip voxels and insert subvoxel bridge points.
    # The pair ends at the first sampled point reaching the requested 3D arc.
    require(fibres["pairs"]["lags_um"] == [32], fibres)
    curves = (root / "fibres/fibres.bin").read_bytes()
    require(curves[:8] == b"SPZFIBR1", fibres)
    offset = 8
    expected_pairs = []
    while offset < len(curves):
        family, size = struct.unpack_from("<BI", curves, offset)
        offset += 5
        require(family in (0, 1) and size >= 2, (family, size))
        points = list(struct.iter_unpack("<3f", curves[offset : offset + 12 * size]))
        require(len(points) == size, size)
        offset += 12 * size
        start, arc = points[0], 0.0
        for a, b in itertools.pairwise(points):
            arc += math.dist(a, b) * pitch[0]  # isotropic synthetic CT
            if arc >= 32:
                expected_pairs.append((start, b, family))
                start, arc = b, 0.0
    require(len(expected_pairs) == count, (expected_pairs, count))
    for row, (a, b, family) in zip(
        struct.iter_unpack("<7fI", pairs[8:]), expected_pairs, strict=True
    ):
        require(
            row[:3] == a
            and row[3:6] == b
            and round(a[0]) == round(b[0]) == 23
            and abs(a[1] - 16) <= 4
            and abs(b[1] - 16) <= 4
            and 0 < row[6] <= 1
            and row[7] == family,
            (row, a, b, family),
        )
    (root / "plan/winding-surface").mkdir(parents=True)
    write(
        "plan/winding-surface/PLAN.json",
        {
            "schema": "winding-surface-scroll-v1",
            "recipe": "atlas-winding-scroll-reduced-v1",
            "ratio": 2,
            "batch": 1,
            "voxel_spacing_um": 8,
            "origin_xyz": origin,
            "frame": frame,
            "windows": [
                {"id": "w0000_0000_0000", "lo_zyx": origin, "shape_zyx": [32] * 3}
            ],
        },
    )
    write(
        "winding.json",
        {
            "schema": "sprezzatura-winding-v1",
            "ct": "ct.npy",
            "readers": 1,
            "writers": 1,
        },
    )
    infer = ("winding", "--config", "winding.json", "--output", "plan")
    try:
        run(*infer, model="atlas.pt")
    except RuntimeError as exc:
        require("expected winding-surface v2 orientation head" in str(exc), exc)
    else:
        raise AssertionError("retired network accepted under a new digest")
    require(
        not (root / "plan/winding-surface/winding_tiles.json").exists(),
        "published retired output",
    )
    winding_checkpoint(root / "ramp.pt", surface=True, ramp=True)
    winding = run(*infer, model="ramp.pt")
    require(winding["status"] == "READY" and winding["windows_inferred"] == 1, winding)
    identity = read("plan/winding-surface/winding_receipt.json")["identity"]
    require(identity["runtime"]["devices"]["cpu"]["engine"] == "native", identity)
    require(identity["checkpoint_sha256"] == digest(root / "ramp.pt"), identity)
    require(
        identity["provider_sha256"]
        == digest(provider or binary.with_name("sprezzatura-nn")),
        identity,
    )
    replay = run(*infer, model="ramp.pt")
    require(replay["windows_kept"] == 1 and replay["windows_inferred"] == 0, replay)
    (root / "v2/winding-surface").mkdir(parents=True)
    write("v2/winding-surface/PLAN.json", read("plan/winding-surface/PLAN.json"))
    surface_args = (*infer[:-1], "v2")
    surface = run(*surface_args, model="surface.pt")
    require(
        surface["status"] == "READY" and surface["sync"]["embedding_channels"] == 0,
        surface,
    )
    (tile,) = read("v2/winding-surface/winding_tiles.json")["tiles"]
    archive = root / "v2/winding-surface" / tile["path"]
    require(digest(archive) == tile["sha256"], tile)
    check_surface(archive)
    reused = run(*surface_args, model="surface.pt")
    require(reused["windows_kept"] == 1 and reused["windows_inferred"] == 0, reused)

    (root / "bad/winding-surface").mkdir(parents=True)
    write("bad/winding-surface/PLAN.json", read("plan/winding-surface/PLAN.json"))
    for fault in (
        "heads.Q.0.weight",
        "heads.Q.3.bias",
        "backbone.blocks.0.attn.qkv.weight",
        "decoder.block_48.skip.weight",
        "shape",
        "extra",
    ):
        model = f"bad-{fault}.pt"
        winding_checkpoint(root / model, surface=True, fault=fault)
        quant = worker.with_name("sprezzatura-nn-quant")
        if quant.exists():
            rejected = subprocess.run(
                [quant, "cpu", "winding", root / model, "32", "bf16"],
                check=False,
                env={"SPREZZATURA_NN_CHECKPOINT_SHA256": digest(root / model)},
                input=b"",
                capture_output=True,
                timeout=30,
            )
            require(
                rejected.returncode and b"model/EMA mismatch" in rejected.stderr,
                rejected.stderr,
            )
        try:
            run(*infer[:-1], "bad", model=model)
        except RuntimeError as exc:
            key = {"shape": "heads.band.bias", "extra": "heads.phi_24.bias"}.get(
                fault, fault
            )
            require(f"winding-surface v2 model/EMA mismatch for {key}" in str(exc), exc)
        else:
            raise AssertionError(f"Damaged v2 EMA accepted: {fault}")
        require(not (root / "bad/winding-surface/winding_tiles.json").exists(), fault)

    write(
        "source.json",
        {
            "schema": "sprezzatura-native-v1",
            "frame": frame,
            "calibration": "synthetic CT ramp",
            "sheet_step": 1,
            "grid": {
                "shape_zyx": [16] * 3,
                "origin_xyz": origin,
                "spacing_xyz": [16] * 3,
            },
            "fibres": {
                "fibre_pairs": "fibres/pairs.bin",
                "origin_um": origin,
                "spacing_um": pitch,
            },
            "winding_manifest": "plan/winding-surface/winding_tiles.json",
            "solver": {"method": "schwarz", "chunk": 32, "spill_rows": True},
        },
    )
    write(
        "volume.json",
        {
            "schema": "sprezzatura-volume-v1",
            "source": "source.json",
            "ct": "ct.npy",
            "ct_grid": {"origin_xyz": origin, "spacing_xyz": pitch},
            "surface": {
                "slab_cells": 4,
                "level": -1.65,
                # Keep sample centres inside the CT for both normal offsets.
                "pitch_um": 9,
                "offsets_um": [-8, 0, 8],
            },
        },
    )
    scroll = ("scroll", "run", "--config", "volume.json", "--output", "out")
    paused = run(*scroll, "--sweeps", "0")
    require(paused == {"status": "PAUSED", "stage": "solve"}, paused)
    volume = run(*scroll)
    solve = read("out/solve/complete/receipt.json")
    require(volume["status"] == "COMPLETE" and volume["global_converged"], volume)
    require(volume["stencil_rows"] == count and solve["spill_rows"], solve)
    require(volume["relative"] <= solve["rtol"] == 1e-8, solve)
    field = field_values(root / "out/solve" / solve["field"], volume["field_sha256"])
    mesh = read("out/products/mesh/receipt.json")["result"]
    require(mesh["faces"] > 0 and mesh["vertices"] > 0, mesh)
    tifxyz = Path("products/render/data/tifxyz")
    product = root / "out" / tifxyz
    verify = run("verify-tifxyz", "--source", product)
    require(
        verify["status"] == "PASS" and verify["physical_review"] == "unassessed", verify
    )
    meta = read(product / "meta.json")
    center = check_render(product, meta)
    require(run(*scroll) == volume, "Reopening changed the volume receipt")

    # Removing only the fibre constraint must change the solution and export.
    source = read("source.json")
    del source["fibres"]
    write("control-source.json", source)
    write("control.json", dict(read("volume.json"), source="control-source.json"))
    control = run("scroll", "run", "--config", "control.json", "--output", "control")
    require(control["global_converged"] and control["stencil_rows"] == 0, control)
    require(control["field_sha256"] != volume["field_sha256"], control)
    control_solve = read("control/solve/complete/receipt.json")
    control_field = field_values(
        root / "control/solve" / control_solve["field"], control["field_sha256"]
    )
    require(field != control_field, "Identical field values with and without fibres")
    control_product = root / "control" / tifxyz
    control_meta = read(control_product / "meta.json")
    require(control_meta["shape_yx"] == meta["shape_yx"], control_meta)
    control_center = check_render(control_product, control_meta)
    # Holes can contain NaNs. Compare only finite, jointly valid samples.
    common = center.keys() & control_center.keys()
    require(bool(common), "No shared valid samples")
    for channel, name in enumerate(("x.tif", "layers/0001.tif")):
        require(
            any(center[i][channel] != control_center[i][channel] for i in common), name
        )
    print(
        json.dumps(
            {
                "qual_pairs": count,
                "pairs_sha256": hashlib.sha256(pairs).hexdigest(),
                "winding_windows": winding["windows_inferred"],
                "surface_v2_sha256": tile["sha256"],
                "mesh": mesh,
                "mesh_sha256": digest(root / "out/products/mesh/data/mesh.obj"),
                "ct_pixels": meta["ct_pixels"],
                "tiff_sha256": {
                    str(path.relative_to(product)): digest(path)
                    for path in sorted(product.rglob("*.tif"))
                },
                # Recipe and receipt hashes include the private workspace path.
                # Replay within each workspace checks the full receipt above.
                "volume": {
                    key: volume[key]
                    for key in (
                        "field_sha256",
                        "global_converged",
                        "physical_review",
                        "relative",
                        "status",
                        "stencil_rows",
                    )
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--provider", type=Path)
    parser.add_argument(
        "--qualify-ridge",
        action="store_true",
        help="Check SDK-082 including all contact transitions",
    )
    options = parser.parse_args()
    if options.qualify_ridge:
        for reflected in (False, True):
            check_crossed_layers(
                options.binary.resolve(strict=True), contact=True, mirror=reflected
            )
        raise SystemExit(0)
    with tempfile.TemporaryDirectory(prefix="native-inference-") as tmp:
        exercise(
            options.binary.resolve(strict=True),
            Path(tmp),
            options.provider.resolve(strict=True) if options.provider else None,
        )
