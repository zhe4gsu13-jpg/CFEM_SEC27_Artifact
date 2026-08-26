#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import hardened_release_policy as hp

ROOT = Path(__file__).resolve().parent
REL = ROOT / "signed_releases" / "grid_p1_eps0.8_CFEM-ExactRelease_n6_m8.npz"
SIG = REL.with_suffix(REL.suffix + ".sig")
PUB = ROOT / "signed_releases" / "trusted_test_public_key.raw"
FP = (ROOT / "signed_releases" / "trusted_test_public_key.sha256").read_text().strip()


def key(label: str) -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(hashlib.sha256(("CFEM R10 TEST ONLY " + label).encode()).digest())


class HardenedPolicyTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.keys = {f"reviewer-{i}": key(str(i)) for i in range(3)}
        policy = {
            "schema_version": hp.POLICY_SCHEMA,
            "key_epoch": 7,
            "threshold": 2,
            "keys": {
                name: private.public_key().public_bytes(
                    serialization.Encoding.Raw, serialization.PublicFormat.Raw
                ).hex()
                for name, private in self.keys.items()
            },
        }
        self.policy = self.root / "policy.json"
        self.policy.write_bytes(hp.canonical_json(policy) + b"\n")
        self.state = self.root / "state.json"
        self.payload = REL.read_bytes()

    def tearDown(self):
        self.td.cleanup()

    def envelope(self, sequence: int, previous: str, signer_names=("reviewer-0", "reviewer-1"), name="env.json"):
        body = hp.make_body(
            self.payload, sequence=sequence, previous_envelope_sha256=previous,
            key_epoch=7, threshold=2,
        )
        env = hp.sign_body(body, {n: self.keys[n] for n in signer_names})
        path = self.root / name
        path.write_bytes(hp.canonical_json(env) + b"\n")
        return path, env

    def accept(self, env):
        return hp.accept_release(
            release_path=REL, release_signature_path=SIG,
            exact_public_key_path=PUB, exact_public_key_fingerprint=FP,
            envelope_path=env, policy_path=self.policy, state_path=self.state,
        )

    def test_valid_two_of_three_chain_and_exact_load(self):
        e0, env0 = self.envelope(0, hp.ZERO_HASH, name="e0.json")
        r0 = self.accept(e0)
        self.assertEqual(r0.privacy_report["status"], "all cones valid in exact rational arithmetic")
        e1, _ = self.envelope(1, hp.envelope_hash(env0), ("reviewer-1", "reviewer-2"), "e1.json")
        r1 = self.accept(e1)
        self.assertEqual(r1.epsilon.numerator, 4)
        state = json.loads(self.state.read_text())
        self.assertEqual(state["sequence"], 1)

    def test_one_compromised_key_cannot_authorize(self):
        e0, _ = self.envelope(0, hp.ZERO_HASH, ("reviewer-0",), "one.json")
        with self.assertRaisesRegex(hp.PolicyError, "quorum"):
            self.accept(e0)
        self.assertFalse(self.state.exists())

    def test_rollback_rejected(self):
        e0, _ = self.envelope(0, hp.ZERO_HASH)
        self.accept(e0)
        with self.assertRaisesRegex(hp.PolicyError, "rollback/gap"):
            self.accept(e0)

    def test_fork_rejected(self):
        e0, _ = self.envelope(0, hp.ZERO_HASH)
        self.accept(e0)
        e1, _ = self.envelope(1, "1" * 64, name="fork.json")
        with self.assertRaisesRegex(hp.PolicyError, "fork"):
            self.accept(e1)

    def test_sequence_gap_rejected(self):
        e2, _ = self.envelope(2, hp.ZERO_HASH, name="gap.json")
        with self.assertRaisesRegex(hp.PolicyError, "rollback/gap"):
            self.accept(e2)

    def test_duplicate_signer_rejected(self):
        e0, env = self.envelope(0, hp.ZERO_HASH)
        env["signatures"].append(dict(env["signatures"][0]))
        e0.write_bytes(hp.canonical_json(env))
        with self.assertRaisesRegex(hp.PolicyError, "duplicate signature"):
            self.accept(e0)

    def test_corrupt_state_fails_closed(self):
        self.state.write_text('{"schema_version":"bad"}')
        e0, _ = self.envelope(0, hp.ZERO_HASH)
        with self.assertRaisesRegex(hp.PolicyError, "rollback-state"):
            self.accept(e0)

    def test_authorized_payload_hash_mismatch_rejected(self):
        e0, _ = self.envelope(0, hp.ZERO_HASH)
        altered = self.root / "altered.npz"
        data = bytearray(self.payload); data[len(data)//2] ^= 1; altered.write_bytes(data)
        with self.assertRaisesRegex(hp.PolicyError, "payload hash"):
            hp.accept_release(
                release_path=altered, release_signature_path=SIG,
                exact_public_key_path=PUB, exact_public_key_fingerprint=FP,
                envelope_path=e0, policy_path=self.policy, state_path=self.state,
            )

    def test_bad_exact_signature_does_not_advance_state(self):
        e0, _ = self.envelope(0, hp.ZERO_HASH)
        badsig = self.root / "bad.sig"; badsig.write_bytes(b"0" * 64)
        with self.assertRaisesRegex(Exception, "signature"):
            hp.accept_release(
                release_path=REL, release_signature_path=badsig,
                exact_public_key_path=PUB, exact_public_key_fingerprint=FP,
                envelope_path=e0, policy_path=self.policy, state_path=self.state,
            )
        self.assertFalse(self.state.exists())

    def test_noncanonical_signer_order_rejected(self):
        e0, env = self.envelope(0, hp.ZERO_HASH)
        env["signatures"] = list(reversed(env["signatures"]))
        e0.write_bytes(hp.canonical_json(env))
        with self.assertRaisesRegex(hp.PolicyError, "canonical key-id order"):
            self.accept(e0)

    def test_unknown_signer_rejected(self):
        e0, env = self.envelope(0, hp.ZERO_HASH)
        env["signatures"].append({"key_id": "zz-unknown", "signature": "00" * 64})
        e0.write_bytes(hp.canonical_json(env))
        with self.assertRaisesRegex(hp.PolicyError, "unknown signature key id"):
            self.accept(e0)

    def test_invalid_attached_signature_rejected(self):
        e0, env = self.envelope(0, hp.ZERO_HASH)
        env["signatures"].append({"key_id": "reviewer-2", "signature": "00" * 64})
        e0.write_bytes(hp.canonical_json(env))
        with self.assertRaisesRegex(hp.PolicyError, "invalid signature"):
            self.accept(e0)

    def test_signed_body_mutation_rejected(self):
        e0, env = self.envelope(0, hp.ZERO_HASH)
        env["payload_size"] += 1
        e0.write_bytes(hp.canonical_json(env))
        with self.assertRaisesRegex(hp.PolicyError, "payload hash/size|invalid signature"):
            self.accept(e0)

    def test_extra_valid_pinned_signature_allowed(self):
        e0, _ = self.envelope(0, hp.ZERO_HASH, tuple(self.keys), "all.json")
        result = self.accept(e0)
        self.assertEqual(result.privacy_report["status"], "all cones valid in exact rational arithmetic")


if __name__ == "__main__":
    unittest.main(verbosity=2)
