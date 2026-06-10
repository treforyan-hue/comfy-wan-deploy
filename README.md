# comfy-wan-deploy

One-command **ComfyUI + WanVideo** setup for cloud GPU pods (Vast.ai, RunPod, …).

Clones ComfyUI, installs a curated custom-node bundle, downloads the WanVideo model
set from public Hugging Face mirrors, and starts ComfyUI on port `18188`. No
credentials required — everything is pulled from public sources.

## Usage

```bash
bash <(curl -s https://raw.githubusercontent.com/treforyan-hue/comfy-wan-deploy/main/install.sh)
```

Runs out of the box on the `vastai/comfy` image, or bootstraps a venv on a bare CUDA host.

## What it installs

- **ComfyUI** (latest)
- **Custom nodes** — WanVideo wrapper, VideoHelperSuite, KJNodes, WanAnimate preprocess
  (ViTPose / YOLO detection), and common helper packs
- **Models** — WanVideo 2.2 Animate 14B (fp8), VAE, UMT5-XXL text encoder, CLIP vision,
  detection models, LoRAs, ControlNet

## Notes

- A small `.onnx` extension fix is applied so ComfyUI's detection loader can see the
  ONNX models (ComfyUI excludes `.onnx` from model-folder extensions by default).
- The workflow JSON is not bundled — queue your own via the ComfyUI UI or API.
