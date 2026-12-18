# Sharing the portal on Streamlit Community Cloud

`streamlit_app/app.py` is a one-page version of the portal that fits a free
Streamlit Community Cloud app. It uses the same detectors as the web app and
the REST API, which are unchanged.

## Run it locally

```bash
pip install -e ".[dev]"
streamlit run streamlit_app/app.py
```

## Deploy it

1. Push the repository to GitHub, including
   `src/mediaforensics/weights/clip-commfor-video-v1/` (44 MB).
2. Sign in at <https://share.streamlit.io> with GitHub and choose **Create app**.
3. Pick the repository and branch, with `streamlit_app/app.py` as the main file.
4. Open **Advanced settings** and choose **Python 3.11**. Other versions fail:
   the PyTorch link in `streamlit_app/requirements.txt` is for 3.11.
5. Deploy. If the repository is private, the app is private too until you set
   **Settings > Sharing** to public.

The first start downloads about 3 GB of model weights from Hugging Face, so it
takes several minutes. No secrets are needed.

## Two pages: simple and full

- **Simple** (on Streamlit Community Cloud): the file, a plain result such as "Likely made by
  AI", the chance of AI as a percentage, and two plain sentences on why. No detectors,
  evidence, charts, heatmaps or downloads.
- **Full** (everywhere else, such as your own computer): the technical page with detectors,
  timeline, evidence, limitations, heatmaps and the PDF and JSON downloads.

The page picks itself: the app checks whether it runs from Streamlit Cloud's checkout folder
(`/mount/src/`). Set `MF_PORTAL_VIEW=simple` or `MF_PORTAL_VIEW=full` to choose by hand, for
example to preview the simple page locally.

After a push, reboot the app (Manage app → ⋮ → Reboot app): file watching is off, so the
running app keeps the old code until it restarts.

## What is different from the web app

| | Streamlit page | Web app |
|---|---|---|
| Image | 20 MB, 50 megapixels | 25 MB |
| Video | 50 MB, 60 s, up to 24 timeline frames | 200 MB |
| Audio | 25 MB, 3 min | 50 MB, 10 min |
| Files at once | one, others wait | several |
| Face-swap detector | never included (FaceForensics++ terms) | if you have the weights |

The limits are in `PortalLimits` (`src/mediaforensics/portal/pool.py`).

## Memory

Community Cloud allows about 2.7 GB. `ModelPool` stays under that by sharing
one CLIP model between the image and video detectors, loading the speech model
only while it is needed, and using two threads and small batches. Smaller
batches do not change the scores.

Do not raise these without testing again: run the page in a container limited
to 2.7 GB (`docker run --memory 2700m --memory-swap 2700m --cpus 2`) with a
60 s 1080p video and a 50-megapixel photo.

## Good to know

* Apps sleep after 12 hours without visitors; the next visitor wakes them.
* Uploads are analysed in memory on Streamlit's servers and are not saved by
  this app. The page says so.
* Some training data allows only non-commercial use, so the page must stay a
  research demo.
