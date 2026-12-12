# CFEM

**Quantitative Finite-Element Certificates for Metric Differential Privacy on Intrinsic Domains**

Research artifact for USENIX Security 2027, paper 3085. The project contact is **Zaobo He, Jinan University**.

CFEM represents a randomized mechanism as a continuous piecewise-linear probability field. The artifact lets you check privacy over the mesh, compare expected losses, and inspect upper and lower certificates for the best attainable loss.

## Run the checks

Use a clean checkout, Python 3.13 and GNU Make. The commands below use a POSIX shell. Keep the virtual environment and any output logs outside the repository because the checks cover the entire file list.

```sh
git clone https://github.com/zhe4gsu13-jpg/CFEM_SEC27_Artifact.git
cd CFEM_SEC27_Artifact
python3.13 -m venv ../cfem-venv
. ../cfem-venv/bin/activate
python -m pip install -r artifact/requirements.txt
make -C artifact verify
make -C artifact verify-controls
```

The first check verifies both SHA-256 manifests, runs 25 components in a temporary copy and checks the original files again. Look for `"overall_status": "PASS"`. This includes byte-for-byte regeneration of 58 selected TeX and PNG assets. For a shorter run, `make -C artifact verify-quick` skips three slow components.

The second check tests all nine refined CFEM fields and 15 minimum-change repairs using rational arithmetic. It reports the stored row-sum errors and checks every P1 cone before and after exact row normalization. It leaves the original fields intact. The 20-by-20 city fields use integer counts and are checked separately in the first command.

Both checks use the archived evidence. They do not rerun the optimization studies. PyTorch is only needed for optional candidate solvers. Run generation scripts in a separate copy. If verification fails, check for local edits or extra files before regenerating any checksums.

## Find the evidence

| Resource | Contents |
| --- | --- |
| [Verification guide](artifact/README.md) | Environment, Docker, optional city geometry check and evidence by study |
| [Results](artifact/RESULTS_SUMMARY.md) | Matched comparisons, bounds and limits of the evidence |
| [Generation commands](artifact/ARTIFACT_COMMANDS.md) | Dependencies, cached results and fresh solves |
| [Provenance](artifact/PROVENANCE.md) | Data sources and baseline implementations |
| [Certificates](artifact/certificates/), [mechanisms](artifact/mechanisms/) and [results](artifact/results/) | Stored inputs and outputs for replay |
| [Reference manuscript](source/README.md) | Integrated R28 LaTeX source with the public repository link and updated verification notes |

To build the reference PDF, run `make -C source submission` with TeX Live installed. It writes the PDF to `../cfem-paper-build/` outside the checkout. The bundled source retains the original review byline and is a reference for these experiments. It does not identify the final proceedings version.

## License and test fixtures

See the [BSD 3-Clause license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). The [deterministic signing keys](artifact/test_keys/README.md) are public test fixtures. Never use them for deployment.
