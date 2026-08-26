# Test-only signing material

The archived release signatures are generated from a deterministic test seed embedded in `export_signed_release.py` solely so reviewers can reproduce the bytes. This seed is public and must never be used in production. A deployment supplies an external 32-byte Ed25519 private key, keeps it outside the artifact, and provisions the corresponding public-key fingerprint as its trust anchor.
