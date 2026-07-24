# Releasing sinaplot

The repository contains a GitHub Actions workflow that builds the distributions
and publishes them to PyPI with OpenID Connect. No long-lived PyPI API token is
needed.

## One-time setup

1. Create an empty **public** repository at
   <https://github.com/new> with these values:

   - Owner: `okumuralab`
   - Repository name: `sinaplot`
   - Description: `SinaPlot for pandas and Matplotlib, with sample-size-scaled violins`
   - Do not initialize it with a README, `.gitignore`, or license; those files
     are already present locally.

2. Initialize and push this directory from a regular terminal:

   ```console
   cd /Volumes/sandisk/local/GitHub/sinaplot
   git init -b main
   git add .
   git commit -m "Prepare sinaplot 0.1.0 for release"
   git remote add origin git@github.com:okumuralab/sinaplot.git
   git push -u origin main
   ```

3. On PyPI, open <https://pypi.org/manage/account/publishing/> and add a
   pending GitHub publisher with exactly these values:

   - PyPI project name: `sinaplot`
   - Owner: `okumuralab`
   - Repository name: `sinaplot`
   - Workflow name: `publish.yml`
   - Environment name: `pypi`

4. In the GitHub repository, open **Settings → Environments**, create an
   environment named `pypi`, and optionally add a required reviewer. The
   workflow and PyPI publisher must use the same environment name.

## Publish version 0.1.0

Run CI on `main` first. When it is green, create a GitHub release:

1. Open <https://github.com/okumuralab/sinaplot/releases/new>.
2. Create the new tag `v0.1.0` from `main`.
3. Set the release title to `sinaplot 0.1.0`.
4. Add release notes such as `Initial release.`
5. Publish the release.

Publishing the GitHub release triggers `.github/workflows/publish.yml`. Its
`build` job creates and checks both the wheel and source distribution. Its
`publish` job then uses the PyPI trusted publisher to upload them.

Verify the release at:

- <https://github.com/okumuralab/sinaplot/releases/tag/v0.1.0>
- <https://pypi.org/project/sinaplot/0.1.0/>

Finally, test installation in a fresh virtual environment:

```console
python -m venv /tmp/sinaplot-install-test
/tmp/sinaplot-install-test/bin/python -m pip install sinaplot
/tmp/sinaplot-install-test/bin/python -c \
  "from sinaplot import __version__, sinaplot; print(__version__)"
```

## Later releases

1. Update `__version__` in `sinaplot.py` and `version` in `pyproject.toml`.
2. Update tests and documentation as needed.
3. Run:

   ```console
   ruff check .
   ruff format --check .
   python -m pytest
   python -m build
   python -m twine check --strict dist/*
   ```

4. Commit and push the changes.
5. Publish a GitHub release whose tag matches the new version.

PyPI files and version numbers are immutable. Never reuse a version after a
release has been uploaded.
