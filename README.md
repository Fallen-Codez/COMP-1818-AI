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

The `Deploy Crop Cluster Explorer` workflow exports the trained K-means
artifacts as static model data and publishes the app to GitHub Pages when
`main` or `web-app` is updated. In the repository's **Settings → Pages**,
select **GitHub Actions** as the build and deployment source for the first
deployment. The workflow run summary provides the Pages URL.
