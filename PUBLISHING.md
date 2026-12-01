# Publishing Cogniform 0.1.0

This release candidate has not been uploaded to PyPI. Publishing requires control of an authorized PyPI account. Never share API tokens in chat or commit them to Git.

## GitHub Trusted Publishing

1. Verify name availability and suitability on PyPI.
2. Visit https://pypi.org/manage/account/publishing/ and configure a pending publisher with project name cogniform, owner AMallur, repository name Cogniform, workflow release.yml and environment pypi.
3. Configure the pypi environment in GitHub repository settings, restricting deployments to main and adding review protection where supported.
4. Confirm CI passes. Open https://github.com/AMallur/Cogniform/actions/workflows/release.yml and manually run **Release to PyPI** on main. Approve the environment if required.
5. Verify the uploaded package with python -m pip install cogniform==0.1.0 in a clean environment.

## Direct upload alternative

Create an authorized PyPI API token at https://pypi.org/manage/account/token/ (account-wide for the initial publication; project-scoped thereafter). From the repository directory:

```sh
python -m pip install --upgrade build twine
python -m build
python -m twine check --strict dist/*
python -m twine upload --username __token__ dist/*
```

Enter the token only at the local password prompt. Uploading makes the version public and reserves it; review all files before publishing. For subsequent releases update both pyproject.toml and __version__, rerun tests, build, and publish a new version.
