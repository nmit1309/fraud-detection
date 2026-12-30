# Publishing the HuggingFace artifacts

The cards are in `huggingface/`. The data and weights are built locally into `release/build/` (not committed); this needs the raw data and `checkpoints/`.

```powershell
$env:PYTHONIOENCODING = "utf-8"
python scripts/build_hf_release.py
```

The script scores every model again and stops if an AUPRC differs from `results/`. Then create two repositories and upload (replace `USER`; the first command asks for your access token):

```powershell
pip install huggingface_hub
hf auth login
hf upload USER/federated-fraud-partitions release/build/dataset . --repo-type dataset --private
hf upload USER/federated-fraud-models release/build/models . --private
```

Remove `--private`, or change the visibility on the website, when the material may become public. During double-blind review a public repository under your own name can reveal the authors.

Fill in the TODO lines of both cards first (paper link, authors, licence of the weights), then run the build script again so that the cards are copied.

Website: `website/` is a static page. A HuggingFace Space of type *Static*, Netlify Drop or GitHub Pages can serve it as it is.
