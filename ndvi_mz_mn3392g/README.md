# NDVI–NDMI management zones - mn3392g

## Run

```bash
python -m pip install -r requirements.txt
python main.py
```

The included source files support an offline run. `main.py` refreshes the same data preparation and analysis; `eda/01_ndvi_ndmi_clustering.ipynb` reads the prepared gold features and runs the **clustering component** through the same `run_analysis()` function. All plots are saved directly with Matplotlib. Re-running the notebook regenerates the analysis outputs.

## Web app

The Crop Cluster Explorer provides a small interactive playground for the
trained K-means models and the two study fields. It serves the bundled models
and gold-feature CSVs directly; it does not download data or rerun clustering
when launched.

```bash
python -m pip install -r requirements.txt
python web_app/server.py
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). Choose a field and
baseline or tuned model, explore the NDVI/NDMI scatter plot, click a sample or
adjust the sliders, and discover each cluster to earn points. Use
`python web_app/server.py --host 0.0.0.0 --port 8000` to choose a host and port.

The [GitHub Pages workflow](../.github/workflows/pages.yml) exports the
included trained models as static prediction data for hosted deployments.
