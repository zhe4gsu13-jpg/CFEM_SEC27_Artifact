#!/usr/bin/env python3
"""Dual-quorum rotation, signed checkpoints, and recovery snapshots for CFEM.

Every signer authenticates canonical JSON of an exact unsigned body.  The
body's schema_version is the object-type domain separator.  Signature lists are
strictly ordered by key id; unknown, duplicate, reordered, or invalid attached
signatures fail closed.  Hash links cover the complete signed object.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from hardened_release_policy import canonical_json, PolicyError, ZERO_HASH

ROTATION_SCHEMA = "cfem-policy-rotation-v1"
CHECKPOINT_SCHEMA = "cfem-transparency-checkpoint-v1"
RECOVERY_SCHEMA = "cfem-recovery-snapshot-v1"
POLICY_SCHEMA = "cfem-quorum-policy-v2"
MAX_SIGNATURES = 32


def h(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _hex64(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or value.lower() != value:
        raise PolicyError(f"{name} must be lowercase 64-character hex")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise PolicyError(f"{name} is not hexadecimal") from exc
    return value


def _exact_fields(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise PolicyError(f"{label} fields")


def policy_document(epoch: int, threshold: int, keys: Mapping[str, bytes]) -> dict[str, Any]:
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise PolicyError("invalid policy epoch")
    if not isinstance(threshold, int) or isinstance(threshold, bool) or threshold < 1 or threshold > len(keys):
        raise PolicyError("invalid policy threshold")
    if not keys:
        raise PolicyError("empty policy")
    encoded: dict[str, str] = {}
    for key_id, raw in sorted(keys.items()):
        if not isinstance(key_id, str) or not key_id or len(key_id) > 128 or len(raw) != 32:
            raise PolicyError("invalid policy key")
        encoded[key_id] = raw.hex()
    return {
        "schema_version": POLICY_SCHEMA,
        "key_epoch": epoch,
        "threshold": threshold,
        "keys": encoded,
    }


def _validate_policy(policy: Mapping[str, Any]) -> None:
    _exact_fields(policy, {"schema_version", "key_epoch", "threshold", "keys"}, "policy")
    if policy["schema_version"] != POLICY_SCHEMA:
        raise PolicyError("policy schema")
    if not isinstance(policy["key_epoch"], int) or isinstance(policy["key_epoch"], bool) or policy["key_epoch"] < 0:
        raise PolicyError("policy epoch")
    if not isinstance(policy["threshold"], int) or isinstance(policy["threshold"], bool) or policy["threshold"] < 1:
        raise PolicyError("policy threshold")
    keys = policy["keys"]
    if not isinstance(keys, dict) or policy["threshold"] > len(keys):
        raise PolicyError("policy keys")
    for key_id, pubhex in keys.items():
        if not isinstance(key_id, str) or not key_id or len(key_id) > 128 or not isinstance(pubhex, str):
            raise PolicyError("policy key record")
        try:
            raw = bytes.fromhex(pubhex)
        except ValueError as exc:
            raise PolicyError("policy public key hex") from exc
        if len(raw) != 32:
            raise PolicyError("policy public key length")


def _body_sign(body: Mapping[str, Any], signers: Mapping[str, Ed25519PrivateKey]) -> list[dict[str, str]]:
    message = canonical_json(body)
    return [
        {"key_id": key_id, "signature": signers[key_id].sign(message).hex()}
        for key_id in sorted(signers)
    ]


def _verify(body: Mapping[str, Any], signatures: Any, policy: Mapping[str, Any]) -> int:
    _validate_policy(policy)
    if not isinstance(signatures, list) or len(signatures) > MAX_SIGNATURES:
        raise PolicyError("signature list")
    key_ids: list[str] = []
    for item in signatures:
        _exact_fields(item, {"key_id", "signature"}, "signature")
        key_id = item["key_id"]
        sighex = item["signature"]
        if not isinstance(key_id, str) or not key_id or len(key_id) > 128:
            raise PolicyError("signature key id")
        if not isinstance(sighex, str) or len(sighex) != 128:
            raise PolicyError("signature encoding")
        key_ids.append(key_id)
    if len(set(key_ids)) != len(key_ids):
        raise PolicyError("duplicate signature key id")
    if key_ids != sorted(key_ids):
        raise PolicyError("signature records are not in canonical key-id order")

    message = canonical_json(body)
    valid = 0
    for item in signatures:
        key_id = item["key_id"]
        pubhex = policy["keys"].get(key_id)
        if pubhex is None:
            raise PolicyError(f"unknown signature key id: {key_id}")
        try:
            sig = bytes.fromhex(item["signature"])
            Ed25519PublicKey.from_public_bytes(bytes.fromhex(pubhex)).verify(sig, message)
        except (InvalidSignature, ValueError) as exc:
            raise PolicyError(f"invalid signature for key id: {key_id}") from exc
        valid += 1
    if valid < policy["threshold"]:
        raise PolicyError(f"quorum not met: {valid}/{policy['threshold']}")
    return valid


def make_rotation(old_policy, new_policy, state_sequence: int, state_envelope_sha256: str,
                  old_signers, new_signers):
    _validate_policy(old_policy)
    _validate_policy(new_policy)
    if new_policy["key_epoch"] != old_policy["key_epoch"] + 1:
        raise PolicyError("epoch must increase by one")
    body = {
        "schema_version": ROTATION_SCHEMA,
        "old_epoch": old_policy["key_epoch"],
        "new_epoch": new_policy["key_epoch"],
        "old_policy_sha256": h(old_policy),
        "new_policy_sha256": h(new_policy),
        "state_sequence": state_sequence,
        "state_envelope_sha256": _hex64(state_envelope_sha256, "state_envelope_sha256"),
    }
    return {
        "body": body,
        "old_signatures": _body_sign(body, old_signers),
        "new_signatures": _body_sign(body, new_signers),
    }


def verify_rotation(rotation, old_policy, new_policy, local_sequence: int, local_envelope_sha256: str):
    _exact_fields(rotation, {"body", "old_signatures", "new_signatures"}, "rotation")
    _validate_policy(old_policy)
    _validate_policy(new_policy)
    body = rotation["body"]
    _exact_fields(body, {
        "schema_version", "old_epoch", "new_epoch", "old_policy_sha256",
        "new_policy_sha256", "state_sequence", "state_envelope_sha256",
    }, "rotation body")
    if body["schema_version"] != ROTATION_SCHEMA:
        raise PolicyError("rotation schema")
    if body["old_policy_sha256"] != h(old_policy) or body["new_policy_sha256"] != h(new_policy):
        raise PolicyError("rotation policy binding")
    if body["old_epoch"] != old_policy["key_epoch"] or body["new_epoch"] != new_policy["key_epoch"]:
        raise PolicyError("rotation epoch")
    if new_policy["key_epoch"] != old_policy["key_epoch"] + 1:
        raise PolicyError("rotation epoch")
    if body["state_sequence"] != local_sequence or body["state_envelope_sha256"] != local_envelope_sha256:
        raise PolicyError("rotation state binding")
    _verify(body, rotation["old_signatures"], old_policy)
    _verify(body, rotation["new_signatures"], new_policy)
    return h(rotation)


def make_checkpoint(*, mechanism_id: str, sequence: int, envelope_sha256: str, policy,
                    previous_checkpoint_sha256: str, signers):
    _validate_policy(policy)
    if not isinstance(mechanism_id, str) or not mechanism_id:
        raise PolicyError("mechanism id")
    if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 0:
        raise PolicyError("checkpoint sequence")
    body = {
        "schema_version": CHECKPOINT_SCHEMA,
        "mechanism_id": mechanism_id,
        "sequence": sequence,
        "envelope_sha256": _hex64(envelope_sha256, "envelope_sha256"),
        "key_epoch": policy["key_epoch"],
        "policy_sha256": h(policy),
        "previous_checkpoint_sha256": _hex64(previous_checkpoint_sha256, "previous_checkpoint_sha256"),
    }
    return {"body": body, "signatures": _body_sign(body, signers)}


def verify_checkpoint(checkpoint, policy, previous=None):
    _exact_fields(checkpoint, {"body", "signatures"}, "checkpoint")
    _validate_policy(policy)
    body = checkpoint["body"]
    _exact_fields(body, {
        "schema_version", "mechanism_id", "sequence", "envelope_sha256",
        "key_epoch", "policy_sha256", "previous_checkpoint_sha256",
    }, "checkpoint body")
    if body["schema_version"] != CHECKPOINT_SCHEMA or body["policy_sha256"] != h(policy):
        raise PolicyError("checkpoint policy binding")
    if body["key_epoch"] != policy["key_epoch"]:
        raise PolicyError("checkpoint epoch")
    _hex64(body["envelope_sha256"], "envelope_sha256")
    _hex64(body["previous_checkpoint_sha256"], "previous_checkpoint_sha256")
    if previous is None:
        if body["previous_checkpoint_sha256"] != ZERO_HASH or body["sequence"] != 0:
            raise PolicyError("genesis checkpoint predecessor/sequence")
    else:
        previous_body = previous["body"]
        if (
            body["previous_checkpoint_sha256"] != h(previous)
            or body["sequence"] != previous_body.get("sequence") + 1
            or body["mechanism_id"] != previous_body.get("mechanism_id")
        ):
            raise PolicyError("checkpoint chain")
    _verify(body, checkpoint["signatures"], policy)
    return h(checkpoint)


def fork_evidence(a, b):
    body_a, body_b = a["body"], b["body"]
    if (
        body_a.get("mechanism_id") == body_b.get("mechanism_id")
        and body_a.get("sequence") == body_b.get("sequence")
        and h(a) != h(b)
    ):
        return {
            "mechanism_id": body_a["mechanism_id"],
            "sequence": body_a["sequence"],
            "checkpoint_a": h(a),
            "checkpoint_b": h(b),
        }
    return None


def make_recovery_snapshot(state: Mapping[str, Any], checkpoint, policy, signers):
    _validate_policy(policy)
    _exact_fields(state, {"sequence", "envelope_sha256", "key_epoch"}, "recovery state")
    body = {
        "schema_version": RECOVERY_SCHEMA,
        "state": dict(state),
        "checkpoint_sha256": h(checkpoint),
        "policy_sha256": h(policy),
    }
    return {"body": body, "signatures": _body_sign(body, signers)}


def verify_recovery(snapshot, checkpoint, policy, minimum_sequence: int):
    _exact_fields(snapshot, {"body", "signatures"}, "recovery")
    _validate_policy(policy)
    body = snapshot["body"]
    _exact_fields(body, {"schema_version", "state", "checkpoint_sha256", "policy_sha256"}, "recovery body")
    state = body["state"]
    _exact_fields(state, {"sequence", "envelope_sha256", "key_epoch"}, "recovery state")
    if body["schema_version"] != RECOVERY_SCHEMA:
        raise PolicyError("recovery schema")
    if body["checkpoint_sha256"] != h(checkpoint) or body["policy_sha256"] != h(policy):
        raise PolicyError("recovery binding")
    if state["sequence"] != checkpoint["body"].get("sequence") or state["envelope_sha256"] != checkpoint["body"].get("envelope_sha256"):
        raise PolicyError("recovery state mismatch")
    if state["key_epoch"] != policy["key_epoch"]:
        raise PolicyError("recovery epoch mismatch")
    if state["sequence"] < minimum_sequence:
        raise PolicyError("recovery rollback")
    _verify(body, snapshot["signatures"], policy)
    return dict(state)
