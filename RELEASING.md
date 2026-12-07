# Releasing IKPy

The CI publishes a version when its tag is pushed, in this order:

1. the tests run (`test` and `test-jax` jobs);
2. the package is uploaded to PyPI (`publish` job, through PyPI's trusted publishing);
3. the GitHub release is published (`github-release` job), which makes Zenodo archive the version and mint its DOI.

Zenodo only sees versions that are already on PyPI: if the upload fails, nothing is archived, and the tag can be fixed and pushed again.

## Steps

1. Bump `__version__` in `src/ikpy/_version.py`, merge to `master`.
2. Write the release notes in a **draft** release. A draft does not trigger Zenodo:

   ```bash
   gh release create vX.Y.Z --draft --title "IKPy vX.Y.Z" --notes-file notes.md
   ```

3. Tag `master` and push the tag:

   ```bash
   git tag vX.Y.Z && git push origin vX.Y.Z
   ```

The CI then publishes the draft once the package is on PyPI. Without a draft, it creates the release with GitHub's generated notes.
