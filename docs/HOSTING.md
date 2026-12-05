# Hosting, GitHub Marketplace & Sponsors Guide

## 1. Enable GitHub Sponsors (`.github/FUNDING.yml`)

`.github/FUNDING.yml` is already configured with `github: [Chh731]`. To activate the **Sponsor** button on `Chh731/Neural_proj`:

1. Visit <https://github.com/sponsors/accounts> while signed in as `@Chh731`.
2. Complete your profile, payout bank account, and tax form.
3. Once approved, GitHub automatically displays the **Sponsor** button on the repository.

---

## 2. Deploy the Hosted API (`pynml-server`)

Every push to `master` that touches `Dockerfile`, `src/`, or `pixi.toml` builds and pushes a container image to GitHub Container Registry via `.github/workflows/docker-publish.yml`:

```text
ghcr.io/chh731/neural_proj:latest
```

Run the container on any cloud host (Cloud Run, Fly.io, Railway, Render, or a VPS) with:

```bash
docker run -d -p 8080:8080 \
  -e PYNML_ROOT=/app \
  -e PYNML_API_TOKEN="<your-api-token>" \
  -e GITHUB_MARKETPLACE_WEBHOOK_SECRET="<your-webhook-secret>" \
  ghcr.io/chh731/neural_proj:latest
```

Verify the deployment:

```bash
curl https://<your-domain>/health
```

---

## 3. Connect a GitHub Marketplace App

1. Go to **GitHub Settings → Developer settings → GitHub Apps → New GitHub App**.
2. Set the **Webhook URL** to `https://<your-domain>/api/github/marketplace` and enter the same secret you set in `GITHUB_MARKETPLACE_WEBHOOK_SECRET`.
3. Under **Permissions & events**, subscribe to **Marketplace purchase** events.
4. Submit the listing to **GitHub Marketplace** and configure your free/paid plans.
