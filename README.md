![ESRGAN Upscaling · PyTorch · OpenCV · Streamlit](docs/assets/readme/hero.svg)

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp; · &nbsp;
  <a href="#check-the-result"><strong>Output</strong></a> &nbsp; · &nbsp;
  <a href="app.py"><strong>Source</strong></a>
</p>

# Image upscaling with ESRGAN

Compare an uploaded photo with a fourfold enlargement, then download the result as a PNG. The app loads an RRDB network and uses CUDA when available, with CPU fallback.

## Check the scale factor

The loader builds a network with 23 residual-in-residual dense blocks. Two successive 2× upsampling steps increase the width and height by a factor of four. These are expected dimensions for two example inputs.

| Input | Saved PNG | Output pixels |
| --- | --- | ---: |
| 128 × 128 | 512 × 512 | 262,144 |
| 320 × 180 | 1280 × 720 | 921,600 |

Start small. Memory use also includes the intermediate feature maps. Check a straight edge and an area of fine texture at native resolution before drawing conclusions from the preview.

## Quickstart

Run these commands from the repository root on macOS or Linux. In PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`.

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Start the app

```bash
python -m streamlit run app.py
```

Choose a small RGB PNG, JPG or JPEG. Start with a low-resolution image containing both straight edges and fine texture. Compare the original and enlarged versions at the same display scale.

- [RRDBNet_arch.py](RRDBNet_arch.py) defines the network. The loader in [app.py](app.py) expects `RRDB_ESRGAN_x4.pth` in the working directory.
- Compare the red and blue channels in the preview and download. The display and file paths use different OpenCV color conversions. Use a trusted checkpoint.
- The download step writes `upscaled_image.png` locally. Use a writable directory and save a copy before the next run.

## Check the result

![RGB image → 4× upscaling → PNG output](docs/assets/readme/workflow.svg)

A 4× increase on each axis yields 16 times as many pixels. Inspect the downloaded dimensions and look for halos around high-contrast edges. Generated detail can look plausible even when the original did not resolve it.

Created by [Tanuj Jain](https://github.com/TANUJ0751).
