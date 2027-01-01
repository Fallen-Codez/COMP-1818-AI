# Crop Cluster Explorer

An interactive, gamified explorer for the project's Sentinel-2 crop-management
zones. Adjust NDVI and NDMI values and get predictions from the trained
K-means models for either study field.

## Run the web app

From the repository root:

```bash
python -m pip install -r ndvi_mz_mn3392g/requirements.txt
python ndvi_mz_mn3392g/web_app/server.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The web app uses the
included model and feature artifacts; it does not rerun the analysis pipeline.
See [`ndvi_mz_mn3392g/README.md`](ndvi_mz_mn3392g/README.md) for project and
web-app details.

## Host on GitHub Pages

The `Deploy Crop Cluster Explorer` workflow exports the trained models and
actual cluster assignments, then builds a static site. In the repository's
**Settings → Pages**, select **GitHub Actions** as the deployment source. The
Pages environment must allow the branch being deployed; to publish the draft
`web-app` branch, add it to the `github-pages` environment's allowed branches.
Otherwise, merge the changes to the default branch. Once deployed, the site URL is
https://fallen-codez.github.io/COMP-1818-AI/.
