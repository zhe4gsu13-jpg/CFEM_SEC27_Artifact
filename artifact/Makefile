PYTHON ?= python

.PHONY: verify verify-quick verify-retained verify-controls verify-source-geometry manifests r21-assets r17-assets r16-assets r15-assets r14-assets r11-assets r10-assets r9-assets paper clean-pyc

verify:
	$(PYTHON) verify_submission.py

verify-quick:
	$(PYTHON) verify_submission.py --quick

# Compatibility alias for the authoritative comprehensive gate.
verify-retained: verify

verify-controls:
	$(PYTHON) verify_control_p1.py

verify-source-geometry:
	$(PYTHON) verify_city_boundary_source.py

manifests:
	$(PYTHON) generate_manifests.py

r9-assets:
	$(PYTHON) generate_r9_assets.py

r10-assets:
	$(PYTHON) generate_r10_assets.py
	$(PYTHON) generate_r10_evidence_figure.py

r21-assets:
	$(PYTHON) generate_r21_external_assets.py

r17-assets:
	$(PYTHON) generate_r17_assets.py

r16-assets:
	$(PYTHON) generate_r16_assets.py

r15-assets:
	$(PYTHON) generate_r15_assets.py

r14-assets:
	$(PYTHON) generate_r14_assets.py

r11-assets:
	$(PYTHON) generate_r11_assets.py

paper: r9-assets r10-assets r11-assets r14-assets r15-assets r16-assets r17-assets r21-assets
	$(MAKE) -C ../source

clean-pyc:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
