#!/usr/bin/env python3
from __future__ import annotations

import unittest

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from hardened_release_policy import PolicyError, ZERO_HASH
from r11_transparency_policy import (
    CHECKPOINT_SCHEMA,
    fork_evidence,
    h,
    make_checkpoint,
    make_recovery_snapshot,
    make_rotation,
    policy_document,
    verify_checkpoint,
    verify_recovery,
    verify_rotation,
)


def keys(prefix: str):
    private = {
        f"{prefix}{i}": Ed25519PrivateKey.from_private_bytes(
            bytes([10 + i + (20 if prefix == "n" else 0)]) * 32
        )
        for i in range(3)
    }
    public = {
        key_id: key.public_key().public_bytes(
            serialization.Encoding.Raw,
            serialization.PublicFormat.Raw,
        )
        for key_id, key in private.items()
    }
    return private, public


class TransparencyPolicyTests(unittest.TestCase):
    def setUp(self):
        self.old_keys, old_public = keys("o")
        self.new_keys, new_public = keys("n")
        self.old_policy = policy_document(0, 2, old_public)
        self.new_policy = policy_document(1, 2, new_public)
        self.envelope_hash = "1" * 64

    def old_quorum(self, count: int = 2):
        return dict(list(self.old_keys.items())[:count])

    def new_quorum(self, count: int = 2):
        return dict(list(self.new_keys.items())[:count])

    def test_rotation_dual_quorum(self):
        rotation = make_rotation(
            self.old_policy, self.new_policy, 7, self.envelope_hash,
            self.old_quorum(), self.new_quorum(),
        )
        self.assertTrue(verify_rotation(rotation, self.old_policy, self.new_policy, 7, self.envelope_hash))

    def test_rotation_one_side_rejected(self):
        rotation = make_rotation(
            self.old_policy, self.new_policy, 7, self.envelope_hash,
            self.old_quorum(1), self.new_quorum(),
        )
        with self.assertRaises(PolicyError):
            verify_rotation(rotation, self.old_policy, self.new_policy, 7, self.envelope_hash)

    def test_rotation_state_rejected(self):
        rotation = make_rotation(
            self.old_policy, self.new_policy, 7, self.envelope_hash,
            self.old_quorum(), self.new_quorum(),
        )
        with self.assertRaises(PolicyError):
            verify_rotation(rotation, self.old_policy, self.new_policy, 6, self.envelope_hash)

    def test_checkpoints_and_fork_evidence(self):
        signers = self.old_quorum()
        first = make_checkpoint(
            mechanism_id="m", sequence=0, envelope_sha256="2" * 64,
            policy=self.old_policy, previous_checkpoint_sha256=ZERO_HASH,
            signers=signers,
        )
        verify_checkpoint(first, self.old_policy)
        second = make_checkpoint(
            mechanism_id="m", sequence=1, envelope_sha256="3" * 64,
            policy=self.old_policy, previous_checkpoint_sha256=h(first),
            signers=signers,
        )
        verify_checkpoint(second, self.old_policy, first)
        fork = make_checkpoint(
            mechanism_id="m", sequence=1, envelope_sha256="4" * 64,
            policy=self.old_policy, previous_checkpoint_sha256=h(first),
            signers=signers,
        )
        verify_checkpoint(fork, self.old_policy, first)
        self.assertIsNotNone(fork_evidence(second, fork))

    def test_stale_checkpoint_rejected(self):
        checkpoint = make_checkpoint(
            mechanism_id="m", sequence=1, envelope_sha256="2" * 64,
            policy=self.old_policy, previous_checkpoint_sha256=ZERO_HASH,
            signers=self.old_quorum(),
        )
        with self.assertRaises(PolicyError):
            verify_checkpoint(checkpoint, self.old_policy)

    def test_recovery(self):
        checkpoint = make_checkpoint(
            mechanism_id="m", sequence=5, envelope_sha256="2" * 64,
            policy=self.old_policy, previous_checkpoint_sha256=ZERO_HASH,
            signers=self.old_quorum(),
        )
        state = {"sequence": 5, "envelope_sha256": "2" * 64, "key_epoch": 0}
        snapshot = make_recovery_snapshot(state, checkpoint, self.old_policy, self.old_quorum())
        self.assertEqual(verify_recovery(snapshot, checkpoint, self.old_policy, 5), state)
        with self.assertRaises(PolicyError):
            verify_recovery(snapshot, checkpoint, self.old_policy, 6)

    def test_reordered_signatures_rejected(self):
        checkpoint = make_checkpoint(
            mechanism_id="m", sequence=0, envelope_sha256="2" * 64,
            policy=self.old_policy, previous_checkpoint_sha256=ZERO_HASH,
            signers=self.old_quorum(),
        )
        checkpoint["signatures"] = list(reversed(checkpoint["signatures"]))
        with self.assertRaisesRegex(PolicyError, "canonical key-id order"):
            verify_checkpoint(checkpoint, self.old_policy)

    def test_unknown_signer_rejected(self):
        checkpoint = make_checkpoint(
            mechanism_id="m", sequence=0, envelope_sha256="2" * 64,
            policy=self.old_policy, previous_checkpoint_sha256=ZERO_HASH,
            signers=self.old_quorum(),
        )
        checkpoint["signatures"].append({"key_id": "zz", "signature": "00" * 64})
        with self.assertRaisesRegex(PolicyError, "unknown signature key id"):
            verify_checkpoint(checkpoint, self.old_policy)

    def test_signed_body_mutation_rejected(self):
        checkpoint = make_checkpoint(
            mechanism_id="m", sequence=0, envelope_sha256="2" * 64,
            policy=self.old_policy, previous_checkpoint_sha256=ZERO_HASH,
            signers=self.old_quorum(),
        )
        checkpoint["body"]["mechanism_id"] = "changed"
        with self.assertRaisesRegex(PolicyError, "invalid signature"):
            verify_checkpoint(checkpoint, self.old_policy)

    def test_cross_object_signature_replay_rejected(self):
        checkpoint = make_checkpoint(
            mechanism_id="m", sequence=0, envelope_sha256="2" * 64,
            policy=self.old_policy, previous_checkpoint_sha256=ZERO_HASH,
            signers=self.old_quorum(),
        )
        state = {"sequence": 0, "envelope_sha256": "2" * 64, "key_epoch": 0}
        snapshot = make_recovery_snapshot(state, checkpoint, self.old_policy, self.old_quorum())
        snapshot["signatures"] = checkpoint["signatures"]
        with self.assertRaisesRegex(PolicyError, "invalid signature"):
            verify_recovery(snapshot, checkpoint, self.old_policy, 0)

    def test_extra_valid_pinned_signature_allowed(self):
        checkpoint = make_checkpoint(
            mechanism_id="m", sequence=0, envelope_sha256="2" * 64,
            policy=self.old_policy, previous_checkpoint_sha256=ZERO_HASH,
            signers=self.old_keys,
        )
        self.assertTrue(verify_checkpoint(checkpoint, self.old_policy))

    def test_cross_schema_body_rejected(self):
        checkpoint = make_checkpoint(
            mechanism_id="m", sequence=0, envelope_sha256="2" * 64,
            policy=self.old_policy, previous_checkpoint_sha256=ZERO_HASH,
            signers=self.old_quorum(),
        )
        checkpoint["body"]["schema_version"] = CHECKPOINT_SCHEMA + "-other"
        with self.assertRaises(PolicyError):
            verify_checkpoint(checkpoint, self.old_policy)


if __name__ == "__main__":
    unittest.main(verbosity=2)
