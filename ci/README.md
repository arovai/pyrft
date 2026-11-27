# Enable GitHub Actions

The workflow is provided as a template because the GitHub OAuth credential used
for the initial push cannot create workflow files. To enable it, copy
`ci/github-actions.yml` to `.github/workflows/checks.yml` and commit using a
credential with workflow permission. Local checks are documented in the main README.
