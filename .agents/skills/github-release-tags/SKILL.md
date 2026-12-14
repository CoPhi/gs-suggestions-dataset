---
name: github-release-tags
description: >-
  Creates, validates, and (upon explicit user confirmation) pushes SemVer annotated Git
  release tags (v<X.Y.Z>) to GitHub (origin) aligned with pyproject.toml,
  frontend/package.json, CHANGELOG.md, and Docker Hub images for gs-suggestions-dataset.
  Use this skill whenever releasing a new version, bumping project versions, running
  make publish/release, or aligning release tags with GitHub.
---

# GitHub Release Tagging Workflow

Follow this runbook whenever releasing a new version `<X.Y.Z>` of `gs-suggestions-dataset` so Git/GitHub tags stay strictly aligned with release commits, [`CHANGELOG.md`](../../../CHANGELOG.md), and Docker Hub images.

Scope: manage **Git tags only** (`v<X.Y.Z>`); do **not** create GitHub Releases (e.g. `gh release create`) unless explicitly requested.

## 1. Verify Release Readiness

1. Confirm the version `<X.Y.Z>` is aligned across:
   - [`pyproject.toml`](../../../pyproject.toml) (`[project].version`)
   - [`frontend/package.json`](../../../frontend/package.json) (`version`, plus lockfiles when updated via `make set-version VERSION=<X.Y.Z>`)
   - [`CHANGELOG.md`](../../../CHANGELOG.md) (`## [<X.Y.Z>] - YYYY-MM-DD` promoted from `## [Unreleased]`)
2. Confirm all release changes (including `chore(release): bump version to <X.Y.Z>`) are committed and the working tree has no unincluded release edits.
3. Verify the tag does not already exist locally or on GitHub (`origin`):
   ```bash
   git rev-parse -q --verify "refs/tags/v<X.Y.Z>" || true
   git ls-remote --tags origin "refs/tags/v<X.Y.Z>"
   ```
   Never overwrite or force-push an existing release tag unless explicitly instructed by the user.

## 2. Create the Annotated Git Tag Locally

- **Convention**: Always use the `v` prefix (`v<X.Y.Z>`) on Git/GitHub (matching `v0.1.0`..`v0.12.0`), while Docker Hub tags omit the `v` prefix (`<X.Y.Z>`).
- **Target commit**: Tag the exact release commit from which Docker Hub images (`gabrielegiannessi/gs-api:<X.Y.Z>` and `gabrielegiannessi/gs-frontend:<X.Y.Z>`) are built.

For a standard release on `HEAD` (or `<release_sha>`):
```bash
RELEASE_DATE="$(git show -s --format=%cs <release_sha>)"
git tag -a "v<X.Y.Z>" <release_sha> -m "Release v<X.Y.Z> (${RELEASE_DATE})"
```

For a retroactive tag on a historical commit, preserve the original commit timestamp:
```bash
COMMIT_TS="$(git show -s --format=%ci <release_sha>)"
RELEASE_DATE="$(git show -s --format=%cs <release_sha>)"
GIT_COMMITTER_DATE="${COMMIT_TS}" git tag -a "v<X.Y.Z>" <release_sha> -m "Release v<X.Y.Z> (${RELEASE_DATE})"
```

Verify locally right away:
```bash
git show --no-patch "v<X.Y.Z>"
```

## 3. Push to GitHub (`origin`) — Explicit Confirmation Required

- **Always ask the user for explicit confirmation** before pushing any tag to GitHub (`origin`), unless the user already explicitly asked to push the tag in the current request.
- Once confirmed:
  1. Ensure the tagged commit is pushed to the remote branch (`git push origin main`).
  2. Push only the specific release tag to GitHub (never `--force` on published tags):
     ```bash
     git push origin "v<X.Y.Z>"
     ```

## 4. Validate Alignment

After pushing to GitHub (`origin`), confirm local and remote integrity:
```bash
git ls-remote --tags origin "refs/tags/v<X.Y.Z>*"
```
Confirm:
- `v<X.Y.Z>` is an annotated tag pointing to `<release_sha>`.
- Both `refs/tags/v<X.Y.Z>` and `refs/tags/v<X.Y.Z>^{}` appear on `origin` matching `<release_sha>`.
- If `make publish` / `make release` was run, the Docker Hub manifest (`make verify-release VERSION=<X.Y.Z>`) corresponds to the same `<X.Y.Z>` version.
