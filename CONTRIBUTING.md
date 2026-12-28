# Contributing to Ghidra LLM Enhancer

Thanks for helping improve this project.

1. Open a focused issue or pull request describing the problem and expected result.
2. Work on a separate branch; keep functional and documentation changes easy to review.
3. Run the documented checks before opening the PR.

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests/smoke/test_cli.py::test_cli_help
```

This is a documentation-oriented smoke check of the command-line entry point without external services, binaries, training or GPU workloads. See the [project specification](SPEC.md) for the full research scope. Keep examples synthetic and do not expand the scope of this repository to unauthorized targets.

Use a small synthetic or public, redistributable example in reports. Do not commit credentials, private source documents, local configuration, generated model weights, or unrelated artifacts. For a proposed new dependency or resource, explain its purpose and license.

Describe the check you ran, include its output or a reproducible command, and disclose untested paths. Tests should not require live credentials or expensive model training in routine CI. Update documentation when a user-facing behavior changes.
