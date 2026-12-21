# Parity Reporting Template

Use this structure when reporting parity runs:

1. Dataset:
recording URI, signal keys, cell index, timebin count, split index.
2. TensorFlow:
status, train error, test correlation, fit seconds.
3. PyTorch:
status, train error, test correlation, fit seconds.
4. Gate result:
overall status, correlation delta, gate reasons.
5. Action:
pass, blocked (skipped), or fail with next debugging step.

Key fields are emitted by `scripts/validation/backend_validation.py` as JSON:
`overall_status`, `results`, `correlation_delta`, `gate_reasons`.
