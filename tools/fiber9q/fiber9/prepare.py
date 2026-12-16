"""Prepare Dataset004 at 9 µm using manual NML geometry and paired CT only.

Source data is subject to https://dl.ash2txt.org/LICENSE.txt. Do not redistribute
the resulting CT, point clouds or annotations without written permission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import tifffile
from scipy.ndimage import affine_transform, gaussian_filter

BASE = "https://dl.ash2txt.org/datasets/fiber-skeletons/Dataset004_sk-fibers-binary-20250728/"
SPLIT = {"s5": "train", "s1a": "validation", "s3": "test"}
SOURCE_UM = 7.91
TARGET_UM = 9.0
STRIDE = TARGET_UM / SOURCE_UM
SIGMA = 0.45  # Low-pass in source voxels before linear interpolation.
MAX_EDGE = 24.0  # Original voxels, before scaling.
MIN_ARC = 24.0  # Output voxels, before endpoint trim.
TRIM = 2.0
STEP = 0.5

# Pinned from the official server, independently of local cache state.
# NML filename, NML SHA256, paired imagesTr SHA256.
SOURCES = """
fibers_s1a_00497z_01497y_03997x_256_v00.nml 76e5bf3927dd9a7e715257a00bf7a64d2d4a226ee834d3afa7666d0cd1d2bca7 0d38453cc37157f46b180e3711172e99f56eb216948eb6755eca0019ad0dbf60
fibers_s1a_00497z_02497y_02997x_256_v01.nml 861e08dc60d3ce3dfb620a47adf9556b7e8d8bef08bc8f3803abbf21d62d38c7 8085ce69eab115bf3ddbb4395412295dcaf1271f4b8f7449e1d284bd77979c25
fibers_s1a_00997z_02497y_02997x_256_v00.nml a807dbd69fcc765afbb3c5c66c492ff87ff85b57bbca5c2d957b453e1e13b46f 689b2c27e6f4b51817633e2f2062c3e4379eb1b6adbad835ee44b00c7e1bf0a7
fibers_s1a_02494z_01494y_03994x_512_v01.nml 08158b12e4e7ea9919b1e45c77bab8d34fe74c92e4a078bbe944736221caabbc 1f5752040c0be008b8d4cc887a35f42d4944275d30e0163615b6403c4b807000
fibers_s1a_08994z_02494y_03494x_512_v01.nml ac3e4ce198dd1190585afc157dccc01e9c41db01d11a1f7ff9df4463e425f99f c63427319d6829fb3d3777fd3acdc0c319d74e36ae4fd5e5fd68b6730256fb55
fibers_s1a_08997z_02997y_02497x_256_v01.nml 6251e7d2e16157267ef4bdde798baccc4fe03db4558721f0733f7342d1770259 15b1307884cbe791a47f35a7ee28d0fc3836fd08122f9dc096196c65e8c33fae
fibers_s1a_09997z_02497y_03497x_256_v00.nml 2e6377c131843281713c7d71dcc0c3f1189a860ecc509d0518013f4c889d1f48 bc665cbaba66b1974b5bbdd2c74e359b045ff9e1190fc865155879bdb56e9d9b
fibers_s1a_10997z_02997y_02997x_256_v00.nml b92708ef15c03546200a7219fb15217b55d5b15ba60c8cbd096157e04dc83750 6165ddf51ac1e47fd7f2a7a6bc0e295be6867554ebb64c7c249513f2b7faf62a
fibers_s3_00994z_00494y_01994x_512_v00.nml 4838da7958801258ed502319566aff3b2656c6efef62615146b55bcbb90c0eec 3a262281a2e58a4acd226100ed8ef20bbd9c353cf5708b2a0d61f8b4099532c7
fibers_s3_00994z_01994y_00494x_512_v00.nml 5db8af31918e9e66b11ca828e3f2f3cd1f7e6e3ef3692fc9a9a3075fe944672d 495aaaf70627068f81ca793acd38c29410e59454d76a4e39e053b3b35453cc6b
fibers_s3_00994z_02494y_01494x_512_v00.nml e7583b73a468f9e9489a3599331a2e68c304a7c6939469408da247ceec62cd84 e51f39c31ffe32e381c9224eea1473b762c1fbf6185637e7195ac8c68b5f16cf
fibers_s3_01994z_01494y_00994x_512_v00.nml 0798695a64c2073b91e83d2dfb794a511345c42dc98c4c234bab7e064f79138f e27accfe95c44aa041297a55cffd7f8184de82f508a4849c07285a56445dd0a1
fibers_s3_01994z_01994y_01494x_512_v00.nml c8aec25d8ba9c0a047fad6cb97e706831c597c18dca5bc61be07ae5506103a58 b08eab55d6983b0e020108de56fad5cae3ada8b0a0b3ac97e09c775c0ae004c9
fibers_s3_02994z_02494y_01994x_512_v00.nml 10894161bb95ac5e195e9b3d6dac1764471630ad8458c58b3ae8f34db126c14d 52c05eed4d70561f1e2a2f7d1968b63842add0d99fcdb32080e98cf6004b1e20
fibers_s3_03494z_01494y_00494x_512_v00.nml 7dd90991f2d9197233299447d05aca1821ffdcd4a024a9f2e0df1c4d3566aaa9 59477016753a7d6c6ad641b86f129cc4ccd6594aaf458796030b9e1019c9330f
fibers_s3_04494z_00994y_01494x_512_v00.nml 57a8bcfaf2670220f6bd8c4f57157c725b759f0c478dbc54d7edcfcef6554dd7 73085e292d3ad7d370c01475eaa74b7090535cc3de28962dde534a22b23bfc31
fibers_s5_03997z_01497y_03997x_256_v00.nml cb3651696fb92fc947da933584320db55a502eead6dbd3a88862412a2344c426 42f1331651b570ab73037da419de0cce3347050db35796c24f31d9da9542ee39
fibers_s5_05497z_01997y_02997x_256_v01.nml affbce7a420684f63926952357faa4540fdb1bf4b2a1bb5dcdeef4e21607e186 f70efb2272b107a141ddc34d0026801120498d197ce94e068ac4da3b8457eef9
fibers_s5_05497z_02497y_02497x_256_v00.nml d66fc2d33c47d282716389634e19aa64e7454a5c6485fa63cf23543b5e787c2f 4b7cbdc7f99360cb74133f58ae6632915a65e2ad2bdebebd55359cd8c6351485
fibers_s5_06494z_01994y_03994x_512_v03.nml 4dd76f7110e6fbea053ef18e7b38b87f16363a67250875666d1a15424c87f7d0 87e4a11b691d6bf482f4f8c1ca417b741ed2f8b1813f561ad86cf259c0f21468
fibers_s5_06994z_00994y_04994x_512_v01.nml daa11116851742bc697adb8f8ff4fc0ba6bcbbad135c3709b91e7d61ca8c7c91 de8b56b7969ab88f6ba214901488a53957ddb9ddd5aa1693b7827ea1fa392a38
fibers_s5_07994z_01994y_05494x_512_v01.nml 13718844c196c496e389a2eaa3a87caaae409b28ddc85c4702bacbeb2cdf02b2 910ef33f4a21dc9d0ab58a5a7aaeaf5f55fe2b6afe26a0ea3e254a1f14d99983
fibers_s5_07997z_02997y_05497x_256_v01.nml 023695765312da7e332d80bd4ee8a6a57fb8a11c3f090784279a4232954a3043 de6644e0f8145cff6ae9122cef644e68f102320379bc23ef856735de67058f88
fibers_s5_08994z_02994y_03994x_512_v00.nml ff89cab79e990a5d91bb5823ed1607e0d6818f4ece0fe16ad3aad4ef2a2e04ed 1b4b46736196b35f541996967268557ea3eccbe6ba21c0a1812092345db1b310
fibers_s5_08997z_02497y_04997x_256_v00.nml 20c21c99a81cae5e2871be5a558fb1b6140020c9e62349723e0f58b86ac624b9 b738435a45b52e51a0e46ffab0a164b64558d9d3d90e6190f4e99fd3365d97e4
fibers_s5_11497z_05497y_03997x_256_v00.nml a43fee7385b6589b8a976da6dfb3a054754864c518bc7953ca7029008542ad91 fadef8712299b747833a4469400afac76e1a6cc8238c8e3f53f8eec26481e30e
fibers_s5_13497z_01497y_02497x_256_v00.nml 7d9e39f22e24fb9e4383250a9979e31c6b49c3475b232c92608fd6c21d3376d2 0f148e48be37d0e2988318f44b7dd3cb99ea4d154007ec7bb9e4a8a9cf7f322c
fibers_s5_14997z_01497y_01497x_256_v02.nml c51faf1c21caa551d5ae1a0234db4706e9037c0190a3b0937dbf64fba9339e06 728f028fa5227b9a4398160c725250793f48033b26cc2b89c67edb1bb4e640c5
fibers_s5_15494z_04494y_02494x_512_v01.nml d84fd73609f0f10052a8a580abc5f185b0af0ae25d7228d64e9a27375ac8508b 2f82f9ec2ac0543b8f72c22e5c00e5f6d22ecebc026095fe1c72c9319b8732ab
fibers_s5_16997z_03497y_03997x_256_v00.nml 6c88f50cbb7b33189bd0e68470986c8f6418fe23c0cf183289820d4379ec2cc1 23611035a83434b34e6d670d50b0cc19b35913d011ae2c3c53b941d16496e769
fibers_s5_16997z_03997y_04497x_256_v00.nml cbc5136340415d733f9744a15d26c4f7ede7d05f0d2824763d3c89cf58158b5a 1047b86ea77f4c345ebc84b4b290bd2c8134a63a40e8894b6a1a06d251feaeaa
""".strip().splitlines()


@dataclass(frozen=True)
class Cube:
    nml: str
    nml_sha256: str
    tiff_sha256: str

    @property
    def scroll(self):
        return self.nml.split("_")[1]

    @property
    def origin(self):
        return np.array([int(s[:-1]) for s in self.nml.split("_")[2:5]])

    @property
    def size(self):
        return int(self.nml.split("_")[5])

    @property
    def id(self):
        z, y, x = self.origin
        return f"{self.scroll.rstrip('a')}_{z:05d}_{y:05d}_{x:05d}_{self.size}"

    @property
    def tiff(self):
        return self.id + "_0000.tif"

    @property
    def side(self):
        # Count centres rather than voxel widths. Never extrapolate the CT.
        return int(np.floor((self.size - 1) / STRIDE)) + 1

    @property
    def offset(self):
        return 0.5 * ((self.size - 1) - STRIDE * (self.side - 1))

    def to_local(self, points):
        return (np.asarray(points) - self.origin - self.offset) / STRIDE


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def atomic(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".", delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, obj):
    with atomic(path) as tmp:
        tmp.write_text(
            json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


def fetch(cache, relative, expected, offline):
    path = cache / relative
    if path.is_file() and sha256(path) == expected:
        return path
    if offline:
        raise ValueError(f"Missing or corrupt cached source: {path}")
    for attempt in range(4):
        try:
            with atomic(path) as tmp:
                with (
                    urllib.request.urlopen(BASE + relative, timeout=120) as r,
                    tmp.open("wb") as f,
                ):
                    for chunk in iter(lambda: r.read(1 << 20), b""):
                        f.write(chunk)
                if sha256(tmp) != expected:
                    raise ValueError(f"Dataset004 digest mismatch: {relative}")
            return path
        except (OSError, HTTPException, ValueError) as exc:
            if attempt == 3:
                raise RuntimeError(f"Unable to verify {BASE + relative}") from exc
            time.sleep(2**attempt)


def resample_ct(raw, cube):
    if raw.dtype != np.uint8 or raw.shape != (cube.size,) * 3:
        raise ValueError(
            f"Expected uint8 ZYX {cube.size}³ CT, got {raw.dtype} {raw.shape}"
        )
    smooth = gaussian_filter(raw, sigma=SIGMA, output=np.float32)
    return affine_transform(
        smooth,
        np.full(3, STRIDE),
        offset=cube.offset,
        order=1,
        prefilter=False,
        output_shape=(cube.side,) * 3,
        output=np.uint8,
    )


def ct_file(cube, tiff, output):
    """Cache successful conversions, verifying bytes before reuse."""
    relative = f"ct/{cube.id}.npy"
    path = output / relative
    sidecar = output / "checks" / (cube.id + ".json")
    recipe = {
        "input": cube.tiff_sha256,
        "sigma": SIGMA,
        "stride": STRIDE,
        "offset": cube.offset,
        "shape": [cube.side] * 3,
        "version": 1,
    }
    if sidecar.is_file() and path.is_file():
        old = json.loads(sidecar.read_text())
        if old.get("recipe") == recipe and sha256(path) == old.get("sha256"):
            return relative, old["sha256"]
    with atomic(path) as tmp, tmp.open("wb") as f:
        np.save(f, resample_ct(tifffile.imread(tiff), cube), allow_pickle=False)
    digest = sha256(path)
    save_json(sidecar, {"sha256": digest, "recipe": recipe})
    return relative, digest


def path_order(adjacency):
    """Accept one open chain only. Never use NML node order as connectivity."""
    ends = [i for i, adj in enumerate(adjacency) if len(adj) == 1]
    if len(ends) != 2 or any(len(adj) not in (1, 2) for adj in adjacency):
        return None
    previous, current = None, ends[0]
    order = []
    while current is not None and len(order) < len(adjacency):
        order.append(current)
        nxt = next((j for j in adjacency[current] if j != previous), None)
        previous, current = current, nxt
    if (
        len(order) != len(adjacency)
        or current is not None
        or len(set(order)) != len(order)
    ):
        return None
    return order


def classify(points):
    """Geometry heuristic, not an annotator claim. Withhold doubtful H/V."""
    _, axes = np.linalg.eigh(np.cov(points.T))
    pca = abs(axes[0, -1])
    delta = np.diff(points, axis=0)
    inclination = np.abs(delta[:, 0]).sum() / np.linalg.norm(delta, axis=1).sum()
    if min(pca, inclination) >= np.cos(np.deg2rad(35)):
        return 1
    if max(pca, inclination) <= np.cos(np.deg2rad(55)):
        return 2
    return 255


def split_runs(points, side):
    inside = ((points >= 0) & (points <= side - 1)).all(axis=1)
    length = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = inside[:-1] & inside[1:] & (length > 0) & (length <= MAX_EDGE / STRIDE)
    return np.split(points, np.flatnonzero(~keep) + 1)


def excluded_points(points, edges, side):
    """Mark rejected geometry only to protect it from negative sampling.

    Edge interpolation here can *only* widen an ignore mask. Include rejected
    edges near boundaries and long edges without asserting their continuity.
    """
    samples = points
    if len(edges):
        src, dst = points[np.asarray(edges).T]
        near = ((np.minimum(src, dst) <= side - 1) & (np.maximum(src, dst) >= 0)).all(1)
        src, dst = src[near], dst[near]
        steps = np.maximum(
            np.ceil(np.linalg.norm(dst - src, axis=1) / STEP).astype(int), 1
        )
        i = np.repeat(np.arange(len(steps)), steps)
        t = (np.arange(len(i)) - np.repeat(steps.cumsum() - steps, steps)) / steps[i]
        samples = np.vstack([points, src[i] + t[:, None] * (dst[i] - src[i])])
    return samples[((samples >= 0) & (samples <= side - 1)).all(axis=1)].astype(
        np.float32
    )


def metadata_flags(tree):
    """Conservative, Dataset004-specific review policy for free text.

    Do not infer the orientation from a note. In this pinned release status
    values flag questions, duplicates or temporary trees. Free-text notes
    other than location markers and the explicit confident redraw require
    review. Keep the affected IDs and keys, not the author's text, in audit.
    """
    flags = set()
    for entry in tree.iter("metadataEntry"):
        key = " ".join(entry.get("key", "").casefold().split())
        value = " ".join(entry.get("stringValue", "").casefold().split())
        if not value:
            continue
        if key in {"note", "kb note"}:
            if re.fullmatch(r"subcube\s*\[\d+,\s*\d+,\s*\d+\]", value):
                continue
            if value == "redid this fiber, pretty confident":
                continue
            flags.add(key)
        elif key in {"status", "obs"} or (key == "characteristic" and "?" in value):
            flags.add(key)
    return sorted(flags)


def annotations(cube, path, *, xml=None, metadata_log=None):
    if xml is None:
        xml = ET.parse(path)
    scale = xml.find("parameters/scale")
    offset = xml.find("parameters/offset")
    if (
        scale is None
        or scale.get("unit") != "micrometer"
        or offset is None
        or any(
            float(scale.get(k)) != SOURCE_UM or float(offset.get(k)) != 0 for k in "zyx"
        )
    ):
        raise ValueError(f"Unexpected WEBKNOSSOS transform: {path}")
    box = xml.find("parameters/userBoundingBox")
    if (
        box is None
        or [int(box.get("topLeft" + k)) for k in "ZYX"] != cube.origin.tolist()
        or any(int(box.get(k)) != cube.size for k in ("depth", "height", "width"))
    ):
        raise ValueError(f"Unexpected WEBKNOSSOS bounding box: {path}")

    pending = {
        g.get("id")
        for group in xml.findall(".//group")
        if group.get("name", "").strip().casefold() == "to approve"
        for g in group.iter("group")
    }
    comments = {c.get("node") for c in xml.findall(".//comment")}
    stats = Counter()
    seen = set()
    points, ids, parents, families, excluded = [], [], [], [], []
    for tree in xml.findall("thing"):
        stats["trees"] += 1
        parent = int(tree.get("id"))
        if not 0 < parent < 2**31 or parent in seen:
            raise ValueError(f"Invalid or repeated tree ID: {parent}")
        seen.add(parent)
        nodes = tree.findall("nodes/node")
        index = {node.get("id"): i for i, node in enumerate(nodes)}
        if not nodes and not tree.findall("edges/edge"):
            # Eleven empty WEBKNOSSOS placeholders occur in the public export.
            stats["empty"] += 1
            continue
        if len(index) != len(nodes):
            raise ValueError(f"Duplicate node in {parent}")
        p = cube.to_local([[float(n.get(k)) for k in "zyx"] for n in nodes])
        if not np.isfinite(p).all():
            raise ValueError(f"Nonfinite node in {parent}")
        edges = [
            (index[e.get("source")], index[e.get("target")])
            for e in tree.findall("edges/edge")
        ]
        stats["nodes"] += len(p)
        adj = [[] for _ in nodes]
        for i, j in edges:
            adj[i].append(j)
            adj[j].append(i)
        order = path_order(adj)
        if tree.get("groupId") in pending:
            reason = "pending"
        elif not comments.isdisjoint(index):
            reason = "comment"
        elif order is None:
            reason = "graph"
        elif flags := metadata_flags(tree):
            reason = "metadata"
            if metadata_log is not None:
                metadata_log.append({"parent": parent, "keys": flags})
        else:
            reason = None
        if reason:
            stats[reason] += 1
            excluded.append(excluded_points(p, edges, cube.side))
            continue

        # Preserve as separate instances even when runs share a parent.
        p = p[order]
        runs = split_runs(p, cube.side)
        if len(runs) > 1:
            cuts = np.cumsum([len(q) for q in runs[:-1]])
            cut_edges = [(i - 1, i) for i in cuts]
            excluded.append(excluded_points(p, cut_edges, cube.side))
            stats["cut_edges"] += len(cut_edges)
        kept = False
        for q in runs:
            arc = np.r_[0.0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]
            if len(q) < 3 or arc[-1] < MIN_ARC:
                stats["short_runs"] += 1
                if len(runs) == 1 or len(q) > 1:
                    excluded.append(
                        excluded_points(
                            q, [(i, i + 1) for i in range(len(q) - 1)], cube.side
                        )
                    )
                continue
            distance = np.arange(TRIM, arc[-1] - TRIM, STEP)
            zyx = np.column_stack([np.interp(distance, arc, values) for values in q.T])
            tag = classify(q)
            kept = True
            stats[{1: "vertical", 2: "horizontal", 255: "ambiguous"}[tag]] += 1
            stats["sampled_um"] += (distance[-1] - distance[0]) * TARGET_UM
            stats["points"] += len(zyx)
            points.append(zyx.astype(np.float32))
            ids.append(np.full(len(zyx), len(points), dtype=np.int32))
            parents.append(np.full(len(zyx), parent, dtype=np.int32))
            families.append(np.full(len(zyx), tag, dtype=np.uint8))
            tails = np.r_[
                np.arange(0, TRIM, STEP),
                np.arange(distance[-1] + STEP, arc[-1], STEP),
                arc[-1],
            ]
            excluded.append(
                np.column_stack([np.interp(tails, arc, v) for v in q.T]).astype(
                    np.float32
                )
            )
        stats["kept_trees"] += int(kept)

    stats["instances"] = len(points)
    if not points:
        return None, stats
    return {
        "points_zyx": np.concatenate(points),
        "instances": np.concatenate(ids),
        "parent": np.concatenate(parents),
        "families": np.concatenate(families),
        "excluded_zyx": np.concatenate(excluded),
    }, stats


def process(cube, cache, output, offline):
    nml = fetch(cache, "nml/" + cube.nml, cube.nml_sha256, offline)
    tif = fetch(cache, "imagesTr/" + cube.tiff, cube.tiff_sha256, offline)
    xml = ET.parse(nml)
    experiment = xml.find("parameters/experiment").get("name")
    metadata_log = []
    arrays, stats = annotations(cube, nml, xml=xml, metadata_log=metadata_log)
    del xml
    record = {
        "id": cube.id,
        "scroll": cube.scroll,
        "split": SPLIT[cube.scroll],
        "voxel_size_um": TARGET_UM,
        "shape": [cube.side] * 3,
        "source": {
            "dataset": "Dataset004_sk-fibers-binary-20250728",
            "nml": BASE + "nml/" + cube.nml,
            "nml_sha256": cube.nml_sha256,
            "ct": BASE + "imagesTr/" + cube.tiff,
            "ct_sha256": cube.tiff_sha256,
            "voxel_size_um": SOURCE_UM,
            "shape": [cube.size] * 3,
            "origin_zyx": cube.origin.tolist(),
            "experiment": experiment,
            "output_zero_in_source_zyx": (cube.origin + cube.offset).tolist(),
            "source_step_per_output_voxel": STRIDE,
        },
        "counts": dict(stats),
        "excluded_metadata": metadata_log,
    }
    if arrays is None:
        record["excluded"] = "no_eligible_runs"
        return record
    record["ct"], record["ct_sha256"] = ct_file(cube, tif, output)
    record["annotations"] = f"annotations/{cube.id}.npz"
    path = output / record["annotations"]
    with atomic(path) as temp, temp.open("wb") as f:
        np.savez(f, **arrays)
    record["annotations_sha256"] = sha256(path)
    return record


def build(cache, output, offline=False, jobs=2, only=None):
    cubes = [Cube(*line.split()) for line in SOURCES]
    if only:
        unknown = set(only) - {c.id for c in cubes}
        if unknown:
            raise ValueError(f"Not in Dataset004: {sorted(unknown)}")
        cubes = [c for c in cubes if c.id in only]
    if jobs < 1:
        raise ValueError("jobs must be positive")
    # Prevent a smaller run or split change from silently replacing a full manifest.
    manifest = output / "manifest.json"
    audit_path = output / "audit.json"
    if audit_path.exists():
        prev = json.loads(audit_path.read_text())
        if [(r["id"], r["split"]) for r in prev["cubes"]] != [
            (c.id, SPLIT[c.scroll]) for c in cubes
        ]:
            raise FileExistsError(
                "Different selection or split. Use a new output directory."
            )
    elif manifest.exists():
        raise FileExistsError("Unrecognized output. Use a new output directory.")

    def process_one(c):
        return process(c, cache, output, offline)

    rows = []
    totals = Counter()
    with ThreadPoolExecutor(jobs) as pool:
        for row in pool.map(process_one, cubes):
            print(f"{row['id']}  {row['counts']['instances']} runs", flush=True)
            rows.append(row)
            totals.update(row["counts"])
    usable = [r for r in rows if "excluded" not in r]
    audit = {
        "cubes": rows,
        "totals": dict(totals),
        "recipe": {
            "pitch_um": TARGET_UM,
            "prefilter_sigma_vox": SIGMA,
            "interpolation": "linear",
            "max_source_edge": MAX_EDGE,
            "min_target_arclength": MIN_ARC,
            "trim_target_voxels": TRIM,
            "step_target_voxels": STEP,
            "families": "1=V 2=H 255=unknown from geometry only; centres are human-derived",
            "excluded_zyx": "Negative exclusion only. Discarded, cut or trimmed geometry.",
            "metadata_policy": (
                "Dataset004 v2: exclude nonempty Status and Obs, Characteristic with ?, "
                "and Note/KB Note other than subcube indices and the confident redraw."
            ),
            "source_url": BASE,
            "license": "https://dl.ash2txt.org/LICENSE.txt",
        },
    }
    save_json(audit_path, audit)
    if not usable:
        raise ValueError("No eligible human traces. Review audit.json.")
    save_json(manifest, usable)
    return usable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--cache",
        required=True,
        type=Path,
        help="Read or populate nml/ and imagesTr/ under this directory.",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Never fetch missing or corrupt sources."
    )
    parser.add_argument(
        "--jobs", type=int, default=2, help="Concurrent cubes. Allow ~1.5 GiB per job."
    )
    parser.add_argument(
        "--only",
        nargs="+",
        help="Subset of IDs for tests, e.g. s5_05497_02497_02497_256",
    )
    args = parser.parse_args()
    rows = build(**vars(args))
    print(f"{len(rows)} usable cubes. See {args.output / 'audit.json'}")


if __name__ == "__main__":
    main()
