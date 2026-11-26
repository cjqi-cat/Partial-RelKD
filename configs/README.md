# Public configuration entry points

- `stage1/geometry_quality.json`: Stage 1, Change-Sensitive Partial Adaptation.
- `stage2/partial_relkd.json`: Stage 2, Relation-Preserving Knowledge
  Distillation.
- `stage2/partial_relkd_mask_free.json`: independently retrained mask-free
  lineage.
- `protocols/lofo_families.json`: canonical family membership and reporting
  rules.

The JSON files are path-tokenized public copies of the validated experiment
configurations. Use `tools/materialize_workspace.py` before execution.

The paper notation $\mathcal L_{\rm det}$ corresponds to the historical
configuration key `lambda_patch_cls`; the key is retained for compatibility
with the validated experiment drivers.
