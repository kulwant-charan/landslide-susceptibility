# Deploying the live dashboard

The full dashboard runs on **Streamlit Community Cloud** for free: about 2 cores,
2.7 GB RAM and 50 GB of disk per app. GitHub holds the code; a public Hugging Face
dataset holds the 1.35 GB of generated artefacts, which the app downloads on its
first run. Local runs are untouched and never download anything.

## What is already in place

| Piece | Location |
|---|---|
| Source and docs | <https://github.com/kulwant-charan/landslide-susceptibility> |
| Generated artefacts (layers, models, results) | <https://huggingface.co/datasets/Kulwant-singh/landslide-susceptibility-data> |
| Client bootstrap | `src/runtime_data.py` |
| File manifest | `runtime_manifest.json` (37 files, 1.35 GB) |

Docker/Gradio Spaces on Hugging Face now need a PRO subscription, which is why the
app is hosted on Streamlit Cloud instead. `deploy_hf.py` is kept for a Space on a
paid plan.

## One-time deploy (about five minutes plus build time)

1. Open <https://share.streamlit.io> and sign in with GitHub.
2. **Create app** → *Yup, I have an app*.
3. Repository: `kulwant-charan/landslide-susceptibility`, branch `main`,
   main file: `app/dashboard.py`.
4. **Advanced settings** → Python version **3.11**. Add this secret:

   ```toml
   data_repo = "Kulwant-singh/landslide-susceptibility-data"
   ```

5. **Deploy**.

The first build installs `requirements.txt` (a few minutes). The first visit then
downloads the artefacts (one to two minutes, shown as a spinner); later visits reuse
the files. Apps sleep after 12 hours without traffic — open the link once before the
viva so it is warm.

## Updating the deployed data

After retraining or regenerating the layers:

```powershell
.venv\Scripts\python.exe upload_data_hf.py
```

Then choose **Manage app → Reboot** on Streamlit Cloud. The dataset paths mirror the
repository, so a reboot re-downloads only what is missing.

The manifest is generated from the uploader's file list. If you add a new artefact
that the dashboard reads, add its pattern to `ALLOW` in `upload_data_hf.py` and
regenerate:

```powershell
.venv\Scripts\python.exe -c "import json, upload_data_hf as u; open('runtime_manifest.json','w',encoding='utf-8',newline='\n').write(json.dumps([r for _, r in u.selected_files()], indent=2) + '\n')"
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Could not download the model artefacts` | Secret missing or misspelt, or the dataset was made private. It must be `data_repo = "Kulwant-singh/landslide-susceptibility-data"`. |
| App loads but a tab shows `FileNotFoundError` | A file was added to the app but not to the dataset. Re-run the uploader, regenerate the manifest, reboot. |
| Changes to GitHub do not appear | Streamlit Cloud redeploys on push; use **Manage app → Reboot** if it does not. |
| Memory warning | The layers are memory-mapped, so the app peaks well below the 2.7 GB limit. A warning usually means another app on the same account is busy. |
| Slow first load | Expected: 1.35 GB download per fresh container. Warm the link before a demo. |

## Why not Vercel

Vercel functions are stateless, short-lived and capped at 250 MB, while this app is a
stateful Streamlit server with 1.35 GB of raster data and on-demand SHAP. A Vercel
version would be a different product: a static map with precomputed assessments.
Streamlit Cloud runs the existing app unchanged.
