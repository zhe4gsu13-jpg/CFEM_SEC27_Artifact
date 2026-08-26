#!/usr/bin/env python3
"""Threshold-authorized, rollback-resistant control plane for CFEM releases.

The exact release remains the signed ``cfem-release-v3`` payload consumed by
``exact_release_runtime``.  This module adds a small canonical JSON envelope
whose payload hash is authorized by a key quorum and chained to the previously
accepted envelope.  State is advanced atomically only after the exact runtime
has verified and parsed the authorized bytes.

This is reference policy code.  It protects against one signing-key compromise,
rollback, and forked update sequences under the assumptions stated in the
paper; it is not a side-channel-hardened HSM implementation.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

import exact_release_runtime as exact

ENVELOPE_SCHEMA = "cfem-quorum-envelope-v1"
POLICY_SCHEMA = "cfem-quorum-policy-v1"
STATE_SCHEMA = "cfem-quorum-state-v1"
ZERO_HASH = "0" * 64
MAX_ENVELOPE_BYTES = 64 * 1024
MAX_POLICY_BYTES = 64 * 1024
MAX_SIGNATURES = 32


class PolicyError(RuntimeError):
    pass


def _reject_duplicate_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise PolicyError(f"duplicate JSON member: {key}")
        out[key] = value
    return out


def _load_json_bytes(raw: bytes, *, limit: int, label: str) -> dict[str, Any]:
    if len(raw) > limit:
        raise PolicyError(f"{label} exceeds size policy")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_pairs)
    except PolicyError:
        raise
    except Exception as exc:
        raise PolicyError(f"invalid {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise PolicyError(f"{label} must be a JSON object")
    return value


def canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _hex64(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise PolicyError(f"{name} must be a 64-character lowercase hex string")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise PolicyError(f"{name} is not hexadecimal") from exc
    if value.lower() != value:
        raise PolicyError(f"{name} must use lowercase hex")
    return value


def unsigned_body(envelope: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "schema_version", "sequence", "previous_envelope_sha256", "payload_sha256",
        "payload_size", "key_epoch", "threshold", "signatures",
    }
    if set(envelope) != required:
        raise PolicyError(f"envelope fields mismatch: missing={sorted(required-set(envelope))}, unknown={sorted(set(envelope)-required)}")
    return {k: envelope[k] for k in sorted(required - {"signatures"})}


def envelope_hash(envelope: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(envelope)).hexdigest()


def make_body(payload: bytes, *, sequence: int, previous_envelope_sha256: str,
              key_epoch: int, threshold: int) -> dict[str, Any]:
    if not isinstance(sequence, int) or sequence < 0:
        raise PolicyError("sequence must be a nonnegative integer")
    if not isinstance(key_epoch, int) or key_epoch < 0:
        raise PolicyError("key_epoch must be a nonnegative integer")
    if not isinstance(threshold, int) or threshold < 1:
        raise PolicyError("threshold must be positive")
    return {
        "key_epoch": key_epoch,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "payload_size": len(payload),
        "previous_envelope_sha256": _hex64(previous_envelope_sha256, "previous_envelope_sha256"),
        "schema_version": ENVELOPE_SCHEMA,
        "sequence": sequence,
        "threshold": threshold,
    }


def sign_body(body: Mapping[str, Any], signers: Mapping[str, Ed25519PrivateKey]) -> dict[str, Any]:
    message = canonical_json(body)
    signatures = []
    for key_id in sorted(signers):
        if not key_id or len(key_id) > 128:
            raise PolicyError("invalid key id")
        signatures.append({"key_id": key_id, "signature": signers[key_id].sign(message).hex()})
    envelope = dict(body)
    envelope["signatures"] = signatures
    # Parse our own canonical representation through the strict validator.
    _validate_envelope_shape(envelope)
    return envelope


def _validate_envelope_shape(envelope: Mapping[str, Any]) -> dict[str, Any]:
    body = unsigned_body(envelope)
    if body.get("schema_version") != ENVELOPE_SCHEMA:
        raise PolicyError("unsupported envelope schema")
    for name in ("sequence", "payload_size", "key_epoch", "threshold"):
        if not isinstance(body.get(name), int) or isinstance(body.get(name), bool) or body[name] < 0:
            raise PolicyError(f"{name} must be a nonnegative integer")
    if body["threshold"] < 1:
        raise PolicyError("threshold must be positive")
    _hex64(body.get("payload_sha256"), "payload_sha256")
    _hex64(body.get("previous_envelope_sha256"), "previous_envelope_sha256")
    signatures = envelope.get("signatures")
    if not isinstance(signatures, list) or len(signatures) > MAX_SIGNATURES:
        raise PolicyError("signatures must be a bounded list")
    seen = set()
    key_ids: list[str] = []
    for item in signatures:
        if not isinstance(item, dict) or set(item) != {"key_id", "signature"}:
            raise PolicyError("invalid signature record")
        key_id = item["key_id"]
        sighex = item["signature"]
        if not isinstance(key_id, str) or not key_id or len(key_id) > 128:
            raise PolicyError("invalid signature key id")
        if key_id in seen:
            raise PolicyError("duplicate signature key id")
        seen.add(key_id)
        key_ids.append(key_id)
        if not isinstance(sighex, str) or len(sighex) != 128:
            raise PolicyError("Ed25519 signature must be 64-byte hex")
        try:
            bytes.fromhex(sighex)
        except ValueError as exc:
            raise PolicyError("signature is not hexadecimal") from exc
    if key_ids != sorted(key_ids):
        raise PolicyError("signature records are not in canonical key-id order")
    return body


@dataclass(frozen=True)
class QuorumPolicy:
    key_epoch: int
    threshold: int
    keys: dict[str, bytes]


def load_policy(path: Path) -> QuorumPolicy:
    value = _load_json_bytes(Path(path).read_bytes(), limit=MAX_POLICY_BYTES, label="quorum policy")
    if set(value) != {"schema_version", "key_epoch", "threshold", "keys"} or value.get("schema_version") != POLICY_SCHEMA:
        raise PolicyError("invalid quorum policy schema or fields")
    epoch, threshold, keys = value["key_epoch"], value["threshold"], value["keys"]
    if not isinstance(epoch, int) or epoch < 0 or not isinstance(threshold, int) or threshold < 1:
        raise PolicyError("invalid policy epoch/threshold")
    if not isinstance(keys, dict) or not keys or threshold > len(keys):
        raise PolicyError("policy threshold exceeds trusted key count")
    parsed: dict[str, bytes] = {}
    for key_id, pubhex in keys.items():
        if not isinstance(key_id, str) or not key_id or len(key_id) > 128 or not isinstance(pubhex, str):
            raise PolicyError("invalid policy key record")
        try:
            raw = bytes.fromhex(pubhex)
        except ValueError as exc:
            raise PolicyError("policy public key is not hexadecimal") from exc
        if len(raw) != 32:
            raise PolicyError("policy Ed25519 public key must be 32 bytes")
        parsed[key_id] = raw
    return QuorumPolicy(epoch, threshold, parsed)


def verify_envelope(envelope_path: Path, payload: bytes, policy: QuorumPolicy) -> tuple[dict[str, Any], str]:
    envelope = _load_json_bytes(Path(envelope_path).read_bytes(), limit=MAX_ENVELOPE_BYTES, label="release envelope")
    body = _validate_envelope_shape(envelope)
    if body["key_epoch"] != policy.key_epoch or body["threshold"] != policy.threshold:
        raise PolicyError("envelope key epoch/threshold does not match pinned policy")
    if body["payload_size"] != len(payload) or body["payload_sha256"] != hashlib.sha256(payload).hexdigest():
        raise PolicyError("authorized payload hash/size mismatch")
    message = canonical_json(body)
    valid = 0
    for item in envelope["signatures"]:
        raw = policy.keys.get(item["key_id"])
        if raw is None:
            raise PolicyError(f"unknown signature key id: {item['key_id']}")
        try:
            Ed25519PublicKey.from_public_bytes(raw).verify(bytes.fromhex(item["signature"]), message)
        except InvalidSignature as exc:
            raise PolicyError(f"invalid signature for key id: {item['key_id']}") from exc
        valid += 1
    if valid < policy.threshold:
        raise PolicyError(f"signature quorum not met: valid={valid}, required={policy.threshold}")
    return body, envelope_hash(envelope)


def _load_state(path: Path) -> tuple[int, str, int]:
    if not Path(path).exists():
        return -1, ZERO_HASH, -1
    value = _load_json_bytes(Path(path).read_bytes(), limit=MAX_POLICY_BYTES, label="rollback state")
    if set(value) != {"schema_version", "sequence", "envelope_sha256", "key_epoch"} or value.get("schema_version") != STATE_SCHEMA:
        raise PolicyError("invalid rollback-state schema or fields")
    seq, epoch = value["sequence"], value["key_epoch"]
    if not isinstance(seq, int) or seq < 0 or not isinstance(epoch, int) or epoch < 0:
        raise PolicyError("invalid rollback-state sequence/epoch")
    return seq, _hex64(value["envelope_sha256"], "state envelope_sha256"), epoch


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical_json(value) + b"\n"
    fd, tmpname = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmpname, path)
        try:
            dfd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except (AttributeError, OSError):
            pass
    finally:
        try:
            os.unlink(tmpname)
        except FileNotFoundError:
            pass


def accept_release(*, release_path: Path, release_signature_path: Path,
                   exact_public_key_path: Path, exact_public_key_fingerprint: str,
                   envelope_path: Path, policy_path: Path, state_path: Path):
    """Verify quorum, sequence/hash chain, and exact release before state commit."""
    payload = Path(release_path).read_bytes()
    policy = load_policy(policy_path)
    body, env_hash = verify_envelope(envelope_path, payload, policy)
    prior_seq, prior_hash, prior_epoch = _load_state(state_path)
    if body["sequence"] != prior_seq + 1:
        raise PolicyError(f"rollback/gap rejected: expected sequence {prior_seq + 1}, got {body['sequence']}")
    if body["previous_envelope_sha256"] != prior_hash:
        raise PolicyError("fork rejected: previous-envelope hash does not match accepted chain")
    if prior_epoch > body["key_epoch"]:
        raise PolicyError("key-epoch rollback rejected")

    # Bind exact parsing to the already hashed bytes, not to a path that could
    # be swapped after quorum verification.
    with tempfile.TemporaryDirectory(prefix="cfem-authorized-") as td:
        verified_path = Path(td) / "authorized-release.npz"
        verified_path.write_bytes(payload)
        release = exact.load_release(
            verified_path, release_signature_path, exact_public_key_path,
            exact_public_key_fingerprint,
        )
    _atomic_write_json(state_path, {
        "schema_version": STATE_SCHEMA,
        "sequence": body["sequence"],
        "envelope_sha256": env_hash,
        "key_epoch": body["key_epoch"],
    })
    return release
