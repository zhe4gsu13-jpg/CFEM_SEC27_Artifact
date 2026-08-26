#!/usr/bin/env python3
"""Authenticated exact reference runtime for CFEM rational-count releases.

Security properties:
* Ed25519 is checked over the exact release bytes before parsing, and the same verified in-memory buffer is the parser input.
* Every binary64 coordinate is converted to its exact rational value.
* Mesh validation, point location, barycentric evaluation, normalization, and
  the privacy-cone audit use integer/Fraction arithmetic.
* Categorical sampling uses ``secrets.randbelow`` on an exact common
  denominator; no floating-point CDF is involved.

This module intentionally imports neither the optimizer nor the semantic
verifier. It is a deployable reference implementation for schema
``cfem-release-v3``.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import secrets
import zipfile
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

SCHEMA_VERSION = "cfem-release-v3"
RUNTIME_VERSION = "3.2.0"
POLICY_VERSION = "cfem-runtime-policy-v2"
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
MAX_NPY_ELEMENTS = 8_500_000
MAX_VERTICES = 4_096
MAX_TRIANGLES = 2_048
MAX_OUTPUTS = 4_096
MAX_COUNT_ENTRIES = 8_500_000
MAX_STRING_CHARS = 512
MAX_COORDINATE_ABS = 1.0e12
MAX_QUERY_FRACTION_BITS = 1_200

REQUIRED_FIELDS = {
    "schema_version",
    "representation",
    "benchmark",
    "method",
    "metric_p",
    "epsilon_numerator",
    "epsilon_denominator",
    "vertices",
    "triangles",
    "boundary_loop",
    "probability_counts",
    "probability_denominator",
    "output_ids",
    "output_coords",
    "column_to_sampler",
    "coordinate_semantics",
    "locator_semantics",
    "sampler_semantics",
    "source_sha256",
    "release_margin",
    "exporter_version",
}


class ReleaseError(RuntimeError):
    pass


def _inspect_npy_header(raw: bytes, name: str) -> tuple[tuple[int, ...], np.dtype]:
    """Read only an NPY header and enforce allocation/resource limits."""
    try:
        stream = io.BytesIO(raw)
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version in ((2, 0), (3, 0)):
            shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ReleaseError(f"unsupported NPY version in {name}")
    except ReleaseError:
        raise
    except Exception as exc:
        raise ReleaseError(f"invalid NPY header in {name}: {exc}") from exc
    dtype = np.dtype(dtype)
    if dtype.hasobject:
        raise ReleaseError(f"object arrays are forbidden in {name}")
    elements = math.prod(shape) if shape else 1
    if elements < 0 or elements > MAX_NPY_ELEMENTS:
        raise ReleaseError(f"array element policy exceeded in {name}")
    if dtype.itemsize < 0 or elements * dtype.itemsize > MAX_UNCOMPRESSED_BYTES:
        raise ReleaseError(f"array byte policy exceeded in {name}")
    return tuple(map(int, shape)), dtype


def _validate_npz_container(payload: bytes) -> None:
    """Validate the signed ZIP container before NumPy interprets any arrays."""
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise ReleaseError("signed release exceeds the archive-size policy")
    try:
        with zipfile.ZipFile(io.BytesIO(payload), mode="r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise ReleaseError("signed release contains duplicate archive members")
            expected = {f"{field}.npy" for field in REQUIRED_FIELDS}
            if set(names) != expected:
                missing = sorted(expected - set(names))
                unknown = sorted(set(names) - expected)
                raise ReleaseError(f"release archive member mismatch: missing={missing}, unknown={unknown}")
            total = 0
            for info in infos:
                name = info.filename
                if info.is_dir() or "/" in name or "\\" in name or name.startswith("."):
                    raise ReleaseError("release archive member has an unsafe name")
                if info.flag_bits & 0x1:
                    raise ReleaseError("encrypted archive members are unsupported")
                if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise ReleaseError("unsupported archive compression")
                if info.file_size < 0 or info.compress_size < 0:
                    raise ReleaseError("invalid archive member size")
                total += int(info.file_size)
                if total > MAX_UNCOMPRESSED_BYTES:
                    raise ReleaseError("signed release exceeds the uncompressed-size policy")
                # Reading verifies each member's CRC before NumPy sees it;
                # the header check bounds allocations before np.load is called.
                raw = archive.read(info)
                _inspect_npy_header(raw, name)
    except ReleaseError:
        raise
    except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
        raise ReleaseError(f"cannot validate signed release container: {exc}") from exc


def _fraction_float(x: float) -> Fraction:
    value = float(x)
    if not math.isfinite(value):
        raise ReleaseError("non-finite binary64 coordinate")
    if abs(value) > MAX_COORDINATE_ABS:
        raise ReleaseError("query-coordinate magnitude policy exceeded")
    fraction = Fraction.from_float(value)
    if max(abs(fraction.numerator).bit_length(), fraction.denominator.bit_length()) > MAX_QUERY_FRACTION_BITS:
        raise ReleaseError("query rational bit-length policy exceeded")
    return fraction


def _ustr(data: np.lib.npyio.NpzFile, key: str) -> str:
    a = np.asarray(data[key])
    if a.ndim != 0 or a.dtype.kind != "U":
        raise ReleaseError(f"{key} must be a Unicode scalar")
    v = str(a.item())
    if not v:
        raise ReleaseError(f"{key} must be nonempty")
    if len(v) > MAX_STRING_CHARS:
        raise ReleaseError(f"{key} exceeds the string-length policy")
    return v


def _int_scalar(data: np.lib.npyio.NpzFile, key: str) -> int:
    a = np.asarray(data[key])
    if a.ndim != 0 or a.dtype not in (np.dtype("int64"), np.dtype("int32")):
        raise ReleaseError(f"{key} must be an integer scalar")
    return int(a.item())


def _float_scalar(data: np.lib.npyio.NpzFile, key: str) -> float:
    a = np.asarray(data[key])
    if a.ndim != 0 or a.dtype != np.dtype("float64"):
        raise ReleaseError(f"{key} must be a float64 scalar")
    v = float(a.item())
    if not math.isfinite(v):
        raise ReleaseError(f"{key} must be finite")
    return v


def _cross(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> Fraction:
    return a[0] * b[1] - a[1] * b[0]


def _sub(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return a[0] - b[0], a[1] - b[1]


def _orient(a, b, c) -> Fraction:
    return _cross(_sub(b, a), _sub(c, a))


def _on_segment(a, b, p) -> bool:
    if _orient(a, b, p) != 0:
        return False
    return (
        min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
    )


def _proper_intersection(a, b, c, d) -> bool:
    """True only for an intersection not explained by a shared endpoint."""
    shared = {a, b}.intersection({c, d})
    o1, o2, o3, o4 = _orient(a, b, c), _orient(a, b, d), _orient(c, d, a), _orient(c, d, b)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    candidates = []
    if o1 == 0 and _on_segment(a, b, c):
        candidates.append(c)
    if o2 == 0 and _on_segment(a, b, d):
        candidates.append(d)
    if o3 == 0 and _on_segment(c, d, a):
        candidates.append(a)
    if o4 == 0 and _on_segment(c, d, b):
        candidates.append(b)
    return any(x not in shared for x in candidates)


def _polygon_twice_area(vertices, loop: Sequence[int]) -> Fraction:
    s = Fraction(0)
    for i, j in zip(loop, loop[1:] + loop[:1]):
        s += _cross(vertices[i], vertices[j])
    return s


def _mesh_edges(triangles: np.ndarray):
    directed = []
    undirected = Counter()
    for tri in triangles:
        a, b, c = map(int, tri)
        for i, j in ((a, b), (b, c), (c, a)):
            directed.append((i, j))
            undirected[tuple(sorted((i, j)))] += 1
    return directed, undirected


def validate_mesh_exact(vertices, triangles: np.ndarray, boundary_loop: np.ndarray) -> dict[str, int | str]:
    n = len(vertices)
    if n < 3:
        raise ReleaseError("mesh must contain at least three vertices")
    if len(set(vertices)) != n:
        raise ReleaseError("mesh contains duplicate exact vertex coordinates")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype not in (np.int64, np.int32):
        raise ReleaseError("triangles must be an integer T x 3 array")
    if boundary_loop.ndim != 1 or boundary_loop.dtype not in (np.int64, np.int32):
        raise ReleaseError("boundary_loop must be an integer vector")
    if len(boundary_loop) < 3 or len(set(map(int, boundary_loop))) != len(boundary_loop):
        raise ReleaseError("boundary_loop must be a simple cycle of distinct vertices")
    if np.any(triangles < 0) or np.any(triangles >= n) or np.any(boundary_loop < 0) or np.any(boundary_loop >= n):
        raise ReleaseError("mesh index out of range")
    used = set(map(int, triangles.ravel()))
    if used != set(range(n)):
        missing = sorted(set(range(n)) - used)
        raise ReleaseError(f"mesh contains unused vertices: {missing[:8]}")

    twice_area = Fraction(0)
    for ti, tri in enumerate(triangles):
        a, b, c = [vertices[int(i)] for i in tri]
        area = _orient(a, b, c)
        if area <= 0:
            raise ReleaseError(f"triangle {ti} is degenerate or not counter-clockwise")
        twice_area += area

    directed, counts = _mesh_edges(triangles)
    if any(v not in (1, 2) for v in counts.values()):
        raise ReleaseError("an edge has invalid incidence")
    boundary = {e for e, count in counts.items() if count == 1}
    declared = {
        tuple(sorted((int(i), int(j))))
        for i, j in zip(boundary_loop.tolist(), np.roll(boundary_loop, -1).tolist())
    }
    if boundary != declared:
        raise ReleaseError("declared boundary loop does not equal mesh boundary")
    if _polygon_twice_area(vertices, list(map(int, boundary_loop))) <= 0:
        raise ReleaseError("boundary loop must be counter-clockwise")
    if twice_area != _polygon_twice_area(vertices, list(map(int, boundary_loop))):
        raise ReleaseError("triangle area does not exactly equal boundary area")

    # Adjacent triangle orientations must cancel on each interior edge.
    directed_counts = Counter(directed)
    for i, j in (e for e, count in counts.items() if count == 2):
        if directed_counts[(i, j)] != 1 or directed_counts[(j, i)] != 1:
            raise ReleaseError("interior edge orientation is inconsistent")

    # No nonincident mesh edges may cross or overlap.
    unique_edges = sorted(counts)
    for idx, (i, j) in enumerate(unique_edges):
        a, b = vertices[i], vertices[j]
        for k, l in unique_edges[idx + 1 :]:
            if len({i, j, k, l}) < 4:
                continue
            if _proper_intersection(a, b, vertices[k], vertices[l]):
                raise ReleaseError("nonincident mesh edges intersect")

    # Triangle adjacency must be connected.
    edge_to_triangles: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ti, tri in enumerate(triangles):
        for i, j in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge_to_triangles[tuple(sorted((int(i), int(j))))].append(ti)
    adj = [[] for _ in range(len(triangles))]
    for owners in edge_to_triangles.values():
        if len(owners) == 2:
            a, b = owners
            adj[a].append(b)
            adj[b].append(a)
    seen = {0}
    q = deque([0])
    while q:
        t = q.popleft()
        for u in adj[t]:
            if u not in seen:
                seen.add(u)
                q.append(u)
    if len(seen) != len(triangles):
        raise ReleaseError("triangle complex is disconnected")
    return {"vertices": n, "triangles": len(triangles), "boundary_edges": len(boundary), "status": "exact mesh valid"}


def triangle_gradients_exact(vertices, tri: Sequence[int]):
    v0, v1, v2 = [vertices[int(i)] for i in tri]
    dx1, dy1 = _sub(v1, v0)
    dx2, dy2 = _sub(v2, v0)
    det = dx1 * dy2 - dy1 * dx2
    if det <= 0:
        raise ReleaseError("triangle orientation invalid")
    g1 = (dy2 / det, -dx2 / det)
    g2 = (-dy1 / det, dx1 / det)
    g0 = (-g1[0] - g2[0], -g1[1] - g2[1])
    return (g0, g1, g2)


def audit_cones_exact(vertices, triangles, counts: np.ndarray, denominator: int,
                      epsilon: Fraction, metric_p: int) -> dict[str, object]:
    if denominator <= 0:
        raise ReleaseError("probability denominator must be positive")
    if counts.ndim != 2 or counts.dtype not in (np.int64, np.int32):
        raise ReleaseError("probability_counts must be an integer matrix")
    if np.any(counts < 0):
        raise ReleaseError("negative probability count")
    if not np.all(np.sum(counts, axis=1, dtype=object) == denominator):
        raise ReleaseError("probability rows do not sum exactly to the denominator")
    active = np.any(counts > 0, axis=0)
    for k in range(counts.shape[1]):
        if active[k] and np.any(counts[:, k] == 0):
            raise ReleaseError(f"active output {k} has a zero count")
    worst_ratio = 0.0
    witness = None
    for ti, tri in enumerate(triangles):
        grads = triangle_gradients_exact(vertices, tri)
        for k in range(counts.shape[1]):
            local = [int(counts[int(i), k]) for i in tri]
            if max(local) == 0:
                continue
            m = min(local)
            gx_num = sum(grads[r][0] * local[r] for r in range(3))
            gy_num = sum(grads[r][1] * local[r] for r in range(3))
            # denominator cancels from both gradient and minimum probability.
            rhs = epsilon * m
            if metric_p == 1:  # q = infinity
                lhs = max(abs(gx_num), abs(gy_num))
                valid = lhs <= rhs
                ratio = float(lhs / m) if m else math.inf
            elif metric_p == 2:
                lhs2 = gx_num * gx_num + gy_num * gy_num
                valid = lhs2 <= rhs * rhs
                ratio = math.sqrt(float(lhs2)) / m if m else math.inf
            elif metric_p == 0:  # p = infinity, hence q = 1
                lhs = abs(gx_num) + abs(gy_num)
                valid = lhs <= rhs
                ratio = float(lhs / m) if m else math.inf
            else:
                raise ReleaseError("metric_p must be 0 (infinity), 1, or 2")
            if ratio > worst_ratio:
                worst_ratio = ratio
                witness = (ti, k)
            if not valid:
                raise ReleaseError(f"exact privacy cone violated at triangle={ti}, output={k}")
    return {
        "epsilon_exact": f"{epsilon.numerator}/{epsilon.denominator}",
        "epsilon_float": float(epsilon),
        "epsilon_audit_float": worst_ratio,
        "audit_ratio_float": worst_ratio / float(epsilon) if epsilon else 0.0,
        "active_outputs": int(np.sum(active)),
        "witness": witness,
        "status": "all cones valid in exact rational arithmetic",
    }


@dataclass
class ExactRelease:
    path: Path
    sha256: str
    benchmark: str
    method: str
    metric_p: int
    epsilon: Fraction
    vertices_float: np.ndarray
    vertices: tuple[tuple[Fraction, Fraction], ...]
    triangles: np.ndarray
    boundary_loop: np.ndarray
    counts: np.ndarray
    denominator: int
    output_ids: tuple[str, ...]
    output_coords: np.ndarray
    column_to_sampler: np.ndarray
    mesh_report: dict[str, object]
    privacy_report: dict[str, object]

    def _barycentric(self, point: tuple[Fraction, Fraction], tri: Sequence[int]):
        v0, v1, v2 = [self.vertices[int(i)] for i in tri]
        det = _orient(v0, v1, v2)
        l1 = _cross(_sub(point, v0), _sub(v2, v0)) / det
        l2 = _cross(_sub(v1, v0), _sub(point, v0)) / det
        l0 = 1 - l1 - l2
        return (l0, l1, l2)

    def locate(self, x: float, y: float) -> tuple[int, tuple[Fraction, Fraction, Fraction]]:
        point = (_fraction_float(x), _fraction_float(y))
        for ti, tri in enumerate(self.triangles):
            w = self._barycentric(point, tri)
            if all(v >= 0 for v in w):
                return ti, w
        raise ReleaseError("query is outside the signed triangulated domain")

    def probabilities(self, x: float, y: float) -> tuple[Fraction, ...]:
        ti, w = self.locate(x, y)
        tri = self.triangles[ti]
        probs = []
        for k in range(self.counts.shape[1]):
            numerator = sum(w[r] * int(self.counts[int(tri[r]), k]) for r in range(3))
            probs.append(numerator / self.denominator)
        if any(p < 0 for p in probs) or sum(probs, Fraction(0)) != 1:
            raise ReleaseError("exact probability evaluation failed normalization")
        return tuple(probs)

    def probabilities_float(self, x: float, y: float) -> np.ndarray:
        ti, w = self.locate(x, y)  # exact triangle/tie decision
        wf = np.asarray([float(v) for v in w], dtype=float)
        tri = self.triangles[ti]
        return wf @ (self.counts[tri].astype(float) / float(self.denominator))

    def exact_sampling_counts(self, x: float, y: float) -> tuple[list[int], int]:
        """Return exact integer intervals without an output-wise denominator LCM.

        All interpolated probabilities share the barycentric denominator times
        the signed release denominator.  Constructing that denominator directly
        is O(K) and avoids adversarial LCM growth across individually reduced
        Fractions while preserving exactly the same categorical distribution.
        """
        ti, w = self.locate(x, y)
        bary_den = reduce(math.lcm, (v.denominator for v in w), 1)
        bary_num = [int(v * bary_den) for v in w]
        if sum(bary_num) != bary_den or any(v < 0 for v in bary_num):
            raise ReleaseError("invalid exact barycentric sampling weights")
        tri = self.triangles[ti]
        nums = [
            sum(bary_num[r] * int(self.counts[int(tri[r]), k]) for r in range(3))
            for k in range(self.counts.shape[1])
        ]
        total = bary_den * self.denominator
        if sum(nums) != total or any(v < 0 for v in nums):
            raise ReleaseError("sampler count conversion lost normalization")
        return nums, total

    def arithmetic_profile(self, x: float, y: float) -> dict[str, int]:
        ti, w = self.locate(x, y)
        probs = self.probabilities(x, y)
        bary_den = reduce(math.lcm, (v.denominator for v in w), 1)
        return {
            "triangle": int(ti),
            "barycentric_common_denominator_bits": int(bary_den.bit_length()),
            "sampler_denominator_bits": int((bary_den * self.denominator).bit_length()),
            "max_probability_numerator_bits": max((abs(p.numerator).bit_length() for p in probs), default=0),
            "max_probability_denominator_bits": max((p.denominator.bit_length() for p in probs), default=0),
            "nonzero_outputs": sum(p > 0 for p in probs),
        }

    def sample(self, x: float, y: float, randbelow: Callable[[int], int] = secrets.randbelow) -> str:
        nums, total = self.exact_sampling_counts(x, y)
        r = int(randbelow(total))
        if not 0 <= r < total:
            raise ReleaseError("randbelow callback returned an invalid value")
        c = 0
        column = -1
        for k, n in enumerate(nums):
            c += n
            if r < c:
                column = k
                break
        if column < 0:
            raise ReleaseError("categorical sampler failed")
        sampler_index = int(self.column_to_sampler[column])
        return self.output_ids[sampler_index]


def load_release(path: Path, signature_path: Path, trusted_public_key_path: Path,
                 expected_key_fingerprint: str | None = None) -> ExactRelease:
    path = Path(path)
    try:
        archive_size = path.stat().st_size
    except OSError as exc:
        raise ReleaseError(f"cannot stat signed release: {exc}") from exc
    if archive_size > MAX_ARCHIVE_BYTES:
        raise ReleaseError("signed release exceeds the archive-size policy")
    payload = path.read_bytes()
    signature = Path(signature_path).read_bytes()
    public_bytes = Path(trusted_public_key_path).read_bytes()
    if len(signature) != 64 or len(public_bytes) != 32:
        raise ReleaseError("Ed25519 signature/public key has invalid length")
    fingerprint = hashlib.sha256(public_bytes).hexdigest()
    if expected_key_fingerprint is not None and fingerprint != expected_key_fingerprint.lower():
        raise ReleaseError("trusted public-key fingerprint mismatch")
    try:
        Ed25519PublicKey.from_public_bytes(public_bytes).verify(signature, payload)
    except InvalidSignature as exc:
        raise ReleaseError("release signature is invalid") from exc

    _validate_npz_container(payload)
    verified_buffer = io.BytesIO(payload)
    try:
        data = np.load(verified_buffer, allow_pickle=False)
    except Exception as exc:
        raise ReleaseError(f"cannot parse signed release: {exc}") from exc
    with data:
        if set(data.files) != REQUIRED_FIELDS:
            raise ReleaseError(f"release field mismatch: missing={sorted(REQUIRED_FIELDS-set(data.files))}, unknown={sorted(set(data.files)-REQUIRED_FIELDS)}")
        if _ustr(data, "schema_version") != SCHEMA_VERSION:
            raise ReleaseError("unsupported release schema")
        if _ustr(data, "representation") != "p1-rational-counts-v1":
            raise ReleaseError("unsupported representation")
        if _ustr(data, "coordinate_semantics") != "binary64-as-exact-rational-v1":
            raise ReleaseError("unsupported coordinate semantics")
        if _ustr(data, "locator_semantics") != "exact-barycentric-lowest-simplex-v1":
            raise ReleaseError("unsupported locator semantics")
        if _ustr(data, "sampler_semantics") != "exact-common-denominator-randbelow-v1":
            raise ReleaseError("unsupported sampler semantics")
        benchmark = _ustr(data, "benchmark")
        method = _ustr(data, "method")
        metric_p = _int_scalar(data, "metric_p")
        eps_num = int(_ustr(data, "epsilon_numerator"))
        eps_den = int(_ustr(data, "epsilon_denominator"))
        if eps_den <= 0 or eps_num < 0:
            raise ReleaseError("invalid exact epsilon")
        epsilon = Fraction(eps_num, eps_den)
        vertices_float = np.asarray(data["vertices"])
        if vertices_float.ndim != 2 or vertices_float.shape[1] != 2 or vertices_float.dtype != np.float64 or not np.all(np.isfinite(vertices_float)):
            raise ReleaseError("vertices must be a finite float64 V x 2 array")
        vertices = tuple((_fraction_float(x), _fraction_float(y)) for x, y in vertices_float)
        triangles = np.asarray(data["triangles"])
        boundary_loop = np.asarray(data["boundary_loop"])
        counts = np.asarray(data["probability_counts"])
        denominator = _int_scalar(data, "probability_denominator")
        output_ids_a = np.asarray(data["output_ids"])
        if output_ids_a.ndim != 1 or output_ids_a.dtype.kind != "U" or len(set(map(str, output_ids_a))) != len(output_ids_a):
            raise ReleaseError("output_ids must be a unique Unicode vector")
        output_coords = np.asarray(data["output_coords"])
        if output_coords.shape != (len(output_ids_a), 2) or output_coords.dtype != np.float64 or not np.all(np.isfinite(output_coords)):
            raise ReleaseError("output_coords has invalid shape or dtype")
        mapping = np.asarray(data["column_to_sampler"])
        if mapping.shape != (counts.shape[1],) or mapping.dtype not in (np.int64, np.int32):
            raise ReleaseError("column_to_sampler has invalid shape or dtype")
        if sorted(map(int, mapping)) != list(range(len(output_ids_a))):
            raise ReleaseError("column_to_sampler must be a permutation")
        if counts.shape != (len(vertices), len(output_ids_a)):
            raise ReleaseError("probability_counts shape mismatch")
        if len(vertices) > MAX_VERTICES:
            raise ReleaseError("vertex-count policy exceeded")
        if len(triangles) > MAX_TRIANGLES:
            raise ReleaseError("triangle-count policy exceeded")
        if len(output_ids_a) > MAX_OUTPUTS:
            raise ReleaseError("output-count policy exceeded")
        if counts.size > MAX_COUNT_ENTRIES:
            raise ReleaseError("probability-table policy exceeded")
        if np.any(np.abs(vertices_float) > MAX_COORDINATE_ABS) or np.any(np.abs(output_coords) > MAX_COORDINATE_ABS):
            raise ReleaseError("coordinate-magnitude policy exceeded")
        if any(len(str(v)) > MAX_STRING_CHARS for v in output_ids_a):
            raise ReleaseError("output identifier exceeds the string-length policy")
        source_sha = _ustr(data, "source_sha256")
        if len(source_sha) != 64 or any(c not in "0123456789abcdef" for c in source_sha.lower()):
            raise ReleaseError("invalid source_sha256")
        _float_scalar(data, "release_margin")
        _ustr(data, "exporter_version")

    mesh_report = validate_mesh_exact(vertices, triangles, boundary_loop)
    privacy_report = audit_cones_exact(vertices, triangles, counts, denominator, epsilon, metric_p)
    return ExactRelease(
        path=path,
        sha256=hashlib.sha256(payload).hexdigest(),
        benchmark=benchmark,
        method=method,
        metric_p=metric_p,
        epsilon=epsilon,
        vertices_float=vertices_float,
        vertices=vertices,
        triangles=triangles.astype(np.int64, copy=False),
        boundary_loop=boundary_loop.astype(np.int64, copy=False),
        counts=counts.astype(np.int64, copy=False),
        denominator=denominator,
        output_ids=tuple(map(str, output_ids_a)),
        output_coords=output_coords,
        column_to_sampler=mapping.astype(np.int64, copy=False),
        mesh_report=mesh_report,
        privacy_report=privacy_report,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("release", type=Path)
    ap.add_argument("signature", type=Path)
    ap.add_argument("public_key", type=Path)
    ap.add_argument("--fingerprint")
    ap.add_argument("--point", nargs=2, type=float, metavar=("X", "Y"))
    args = ap.parse_args()
    release = load_release(args.release, args.signature, args.public_key, args.fingerprint)
    report = {
        "runtime_version": RUNTIME_VERSION,
        "policy_version": POLICY_VERSION,
        "resource_policy": {
            "max_archive_bytes": MAX_ARCHIVE_BYTES,
            "max_uncompressed_bytes": MAX_UNCOMPRESSED_BYTES,
            "max_vertices": MAX_VERTICES,
            "max_triangles": MAX_TRIANGLES,
            "max_outputs": MAX_OUTPUTS,
            "max_count_entries": MAX_COUNT_ENTRIES,
            "max_coordinate_abs": MAX_COORDINATE_ABS,
            "max_query_fraction_bits": MAX_QUERY_FRACTION_BITS,
        },
        "release_sha256": release.sha256,
        "benchmark": release.benchmark,
        "method": release.method,
        "metric_p": release.metric_p,
        "mesh": release.mesh_report,
        "privacy": release.privacy_report,
    }
    if args.point:
        probs = release.probabilities(*args.point)
        report["query"] = {
            "point": args.point,
            "probabilities": [f"{p.numerator}/{p.denominator}" for p in probs],
            "sum": str(sum(probs, Fraction(0))),
            "sample": release.sample(*args.point),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
