# Deploying the V21 site for course review

The source and static build are complete. The remaining step is the Sites
publication action, which requires the Sites native tools and the owner’s
credentials. This OpenCode/CLI environment can build and package the site but
cannot call `save_site_version` / `deploy_site_version`.

## Current identity

```json
{
  "project_id": "appgprj_6ade3605157081918471d310889ec3b2",
  "static": {"directory": "dist"}
}
```

The existing deployment is **owner-private**:
`https://solar-battery-research-samir.starrymacaw7.chatgpt.site`.

## Build the deployable folder

From the repository root:

```bash
PYTHONPATH=src:scripts python scripts/build_presentation.py
```

This writes the complete static site to `website/dist/`, including:

- `index.html`
- `reserve_selector.html`
- `dynamics.html`
- `theory.html`
- `dynamics.js`
- `dynamics_data.json`
- `reserve_data.json`
- `assets/v21_dynamics/` figures
- `assets/v25_chronological/` V25 dual and chronological figures
- `assets/v25_3/` V25.3 DC-PCIS and severe-validation figures
- `style.css`, `app.js`
- `data/` replay JSON files
- `downloads/` CSVs, poster and audit JSON

## Package it

Use the Sites helper from the installed Sites plugin:

```bash
node <plugin-root>/scripts/package-site.mjs \
  "$PWD/website" \
  "$PWD/output/website/solar-storage-site.tar.gz"
```

The helper expects a checkout containing `.openai/hosting.json` and `dist/`.
The archive is written outside the Site checkout and is ignored by Git.

## Publish

In a Codex Sites session with the owner’s credentials:

1. Open the existing project ID above.
2. Pass the generated archive to the Sites publication tool.
3. Use `save_site_version` followed by `deploy_site_version` with the
   **public** audience.
4. Poll `get_deployment_status` until it is terminal.
5. Verify the returned URL and the reserve-selector page.

Do not commit the source credential or the archive. The site remains
owner-private until the audience is explicitly changed.

## What is already verified locally

- `scripts/verify_presentation.py` passes.
- The reserve selector loads 5 levels × 2,016 October intervals.
- Reserve buttons, table switching, hover readout and mobile horizontal
  scrolling work in Chromium.
- The page has no console errors.
