# Publishing Cogniform

Cogniform uses PyPI Trusted Publishing. No API token is stored in the repository.

## 0.2.0 process

1. Confirm `pyproject.toml` and `cogniform.__version__` both say `0.2.0`.
2. Run the full test suite on a clean checkout.
3. Build distributions and run `twine check --strict`.
4. Push the reviewed commit containing `.github/publish/0.2.0.request` to `main`.
5. The release workflow retests Python 3.10–3.14, builds once, validates both artifacts, and publishes from the protected `pypi` environment using OIDC.
6. Verify the GitHub conclusion and public PyPI project/version pages.

PyPI versions are immutable. If 0.2.0 already exists or an upload is partial, fix the issue and publish a new version rather than replacing artifacts.
