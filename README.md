# Ghidra LLM Enhancer (decomp-clarifier)

A local research prototype for studying binary-grounded decompiler clarification on synthetic software. The Python package and command-line tool are named `decomp-clarifier`; this repository contains experiment code, evaluation artifacts and documented platform boundaries.

## Status

The repository includes the cross-platform research scaffold and Windows CUDA training entry points. The original evaluation is documented in the [research reference](docs/reference.md#main-results), including the 105-sample validation comparison and limitations. Those results are not evidence of correctness on arbitrary software.

Use only software you are authorized to inspect and synthetic or redistributable examples. Do not share private binaries, decompiler exports, provider credentials or restricted source.

## Getting started

Requires Python 3.13+ for the core package. For a local documentation and command-line smoke check:

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests/smoke/test_cli.py::test_cli_help
```

The [project specification](SPEC.md) explains scope, architecture and validation. The [detailed reference](docs/reference.md) retains platform-specific setup, experimental procedures and model comparison artifacts. Routine CI is limited to the packaged CLI's help entry point, without external services, Ghidra runs or model training.

## Documentation

- [Specification](SPEC.md)
- [Detailed research reference](docs/reference.md)
- [Published evaluation artifacts](artifacts/reports/)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

The package metadata declares MIT. See [LICENSE](LICENSE) for the original software terms; third-party tools, model weights and external artifacts retain their own terms.
