#!/bin/bash
# ============================================================
#  ComfyUI + WanVideo — one-command deploy for cloud GPU pods
#  Works on any vastai/comfy pod (or a bare CUDA host).
#
#  Usage:
#    bash <(curl -s https://raw.githubusercontent.com/OWNER/REPO/main/install.sh)
# ============================================================
set -eo pipefail

COMFY_DIR="/workspace/ComfyUI"
MODELS="$COMFY_DIR/models"
HF="https://huggingface.co"
NODES_URL="https://huggingface.co/fwwrsd/comfy-wan-nodes/resolve/main/custom_nodes.zip"

log()  { echo -e "\033[1;32m[SETUP]\033[0m $*"; }
warn() { echo -e "\033[1;33m[WARN]\033[0m $*"; }
err()  { echo -e "\033[1;31m[ERROR]\033[0m $*"; }

log "======================================"
log " ComfyUI setup starting..."
log "======================================"

mkdir -p /workspace

# ── pip / venv detection (vastai/comfy image, else bare host) ──
if [ -f /venv/main/bin/pip ]; then
    PIP=/venv/main/bin/pip
    PYTHON=/venv/main/bin/python
    log "  Mode: vastai/comfy image (venv found)"
else
    log "  Mode: bare host — installing from scratch"
    apt-get update -qq && apt-get install -y -q python3-pip python3-venv git wget unzip ffmpeg libgl1 libglib2.0-0 2>/dev/null | tail -2
    pip3 install -q virtualenv 2>/dev/null || true
    python3 -m virtualenv /venv/main 2>/dev/null || python3 -m venv /venv/main
    PIP=/venv/main/bin/pip
    PYTHON=/venv/main/bin/python
    $PIP install -q --upgrade pip
fi

if ! command -v aria2c &>/dev/null; then
    apt-get install -y -qq aria2 >/dev/null 2>&1 || true
fi

# ── 1. ComfyUI ──
log "[1/6] Checking ComfyUI..."
if [ ! -d "$COMFY_DIR" ]; then
    log "  Cloning ComfyUI..."
    git clone --depth=1 https://github.com/comfyanonymous/ComfyUI "$COMFY_DIR"
    $PIP install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -2 || true
    $PIP install -q -r "$COMFY_DIR/requirements.txt" 2>&1 | tail -2 || true
    log "  ComfyUI installed"
else
    log "  ComfyUI found"
fi

# ── download helper (plain wget, stable) ──
fast_dl() {
    local url="$1" dest="$2"
    [ -L "$dest" ] && [ ! -e "$dest" ] && rm -f "$dest"
    wget -q --show-progress -O "$dest" "$url" || { rm -f "$dest"; return 1; }
    [ -s "$dest" ] || { rm -f "$dest"; return 1; }
    return 0
}

# ── 2. custom nodes (public bundle on Hugging Face, no auth) ──
log "[2/6] Downloading custom nodes..."
ZIP="/workspace/custom_nodes.zip"
if [ ! -f "$ZIP" ] || [ "$(stat -c%s "$ZIP" 2>/dev/null || echo 0)" -lt 1000000 ]; then
    fast_dl "$NODES_URL" "$ZIP" || { err "custom nodes download failed"; exit 1; }
fi
log "  custom_nodes.zip ready"

# ── 3. install nodes ──
log "[3/6] Installing custom nodes..."
mkdir -p "$COMFY_DIR/custom_nodes" /tmp/nodes_extract
unzip -o "$ZIP" "custom_nodes/*" -d /tmp/nodes_extract/ 2>&1 | tail -2
if [ -d "/tmp/nodes_extract/custom_nodes" ]; then
    for d in /tmp/nodes_extract/custom_nodes/*/; do
        name=$(basename "$d")
        [ "$name" = "__pycache__" ] && continue
        [ "$name" = "ComfyUI-Manager" ] && continue
        [ "$name" = "comfyui-teskors-utils-main" ] && continue
        cp -r "$d" "$COMFY_DIR/custom_nodes/"
    done
fi
rm -rf /tmp/nodes_extract

# GetNode/SetNode compatibility shim (removed in cg-use-everywhere v7+) — embedded inline
mkdir -p "$COMFY_DIR/custom_nodes/compat_nodes"
cat > "$COMFY_DIR/custom_nodes/compat_nodes/__init__.py" << 'PYEOF'
"""Compatibility shim: GetNode / SetNode from cg-use-everywhere (old API)."""
import torch


class AnyType(str):
    def __ne__(self, __value: object) -> bool:
        return False


ANY = AnyType("*")


class SetNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {key: (ANY, {}) for key in [
                "IMAGE", "MASK", "INT", "FLOAT", "STRING",
                "CLIP", "CLIP_VISION", "MODEL", "CONDITIONING",
                "LATENT", "VAE", "AUDIO", "WANVAE", "WANVIDEOMODEL",
            ]},
        }

    RETURN_TYPES = (ANY,)
    RETURN_NAMES = ("*",)
    OUTPUT_NODE = True
    FUNCTION = "execute"
    CATEGORY = "everywhere"

    def execute(self, **kwargs):
        for v in kwargs.values():
            if v is not None:
                return (v,)
        return (None,)


class GetNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "optional": {}}

    RETURN_TYPES = (ANY,)
    RETURN_NAMES = ("*",)
    FUNCTION = "execute"
    CATEGORY = "everywhere"

    def execute(self, **kwargs):
        for v in kwargs.values():
            if v is not None:
                return (v,)
        return (None,)


NODE_CLASS_MAPPINGS = {"SetNode": SetNode, "GetNode": GetNode}
NODE_DISPLAY_NAME_MAPPINGS = {"SetNode": "Set", "GetNode": "Get"}
PYEOF

# .onnx extension fix: ComfyUI excludes .onnx from model-folder extensions AND caches
# get_filename_list, so the detection node can't see yolov10m.onnx / vitpose_*_model.onnx
# (only the .bin lists) -> "Required input is missing: image" at queue time. Register .onnx
# in folder_paths.py (runs before any scan, so the cache is correct from the first call) +
# a belt node that also busts the detection cache.
FP="$COMFY_DIR/folder_paths.py"
if [ -f "$FP" ] && ! grep -q 'add(".onnx")' "$FP"; then
    printf '\nsupported_pt_extensions.add(".onnx")\n' >> "$FP"
fi
mkdir -p "$COMFY_DIR/custom_nodes/aaa_onnx_detection_fix"
cat > "$COMFY_DIR/custom_nodes/aaa_onnx_detection_fix/__init__.py" << 'PYEOF'
import folder_paths
folder_paths.supported_pt_extensions.add(".onnx")
try:
    pe = folder_paths.folder_names_and_paths.get("detection")
    if pe:
        pe[1].add(".onnx")
    folder_paths.filename_list_cache.pop("detection", None)
except Exception:
    pass
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
PYEOF
log "  Nodes installed"

# ── 4. pip dependencies ──
log "[4/6] Installing pip dependencies..."
$PIP install -q ultralytics webcolors boto3 opencv-python-headless \
    PyWavelets librosa piexif numba simpleeval imageio-ffmpeg \
    rotary-embedding-torch qwen-vl-utils 2>&1 | tail -3 || true
find "$COMFY_DIR/custom_nodes" -maxdepth 2 -name requirements.txt -print0 | xargs -0 -n1 -P 8 $PIP install -q -r 2>/dev/null || true
log "  Dependencies installed"

# ── 5. models (public Hugging Face, no auth) ──
log "[5/6] Downloading models..."
mkdir -p $MODELS/{diffusion_models,vae,text_encoders,clip_vision,loras,detection,sam2,vae_approx,clip,controlnet}

dl() {
    local url="$1" dest="$2"
    local name=$(basename "$dest")
    if [ -f "$dest" ] && [ -s "$dest" ]; then
        log "  SKIP: $name"
        return 0
    fi
    log "  Downloading: $name"
    if fast_dl "$url" "$dest"; then
        log "  OK: $name ($(( $(stat -c%s "$dest" 2>/dev/null || echo 0) / 1024 / 1024 ))MB)"
    else
        err "FAIL: $name"
    fi
}

# Wan 2.2 Animate 14B fp8 (~17GB)
dl "$HF/Kijai/WanVideo_comfy_fp8_scaled/resolve/main/Wan22Animate/Wan2_2-Animate-14B_fp8_scaled_e4m3fn_KJ_v2.safetensors" \
   "$MODELS/diffusion_models/WanModel.safetensors"
# VAE
dl "$HF/Kijai/WanVideo_comfy/resolve/main/Wan2_1_VAE_bf16.safetensors" \
   "$MODELS/vae/vae.safetensors"
# Text Encoder UMT5-XXL fp8
dl "$HF/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
   "$MODELS/text_encoders/text_enc.safetensors"
ln -sf "$MODELS/text_encoders/text_enc.safetensors" "$MODELS/clip/text_enc.safetensors" 2>/dev/null || true
# CLIP Vision
dl "$HF/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision/clip_vision_h.safetensors" \
   "$MODELS/clip_vision/klip_vision.safetensors"
# VitPose ONNX
dl "$HF/Kijai/vitpose_comfy/resolve/main/onnx/vitpose_h_wholebody_model.onnx" \
   "$MODELS/detection/vitpose_h_wholebody_model.onnx"
dl "$HF/Kijai/vitpose_comfy/resolve/main/onnx/vitpose_h_wholebody_data.bin" \
   "$MODELS/detection/vitpose_h_wholebody_data.bin"
# YOLOv10m
dl "$HF/onnx-community/yolov10m/resolve/main/onnx/model.onnx" \
   "$MODELS/detection/yolov10m.onnx"
# LoRA: light
dl "$HF/wangkanai/wan21-lightx2v-i2v-14b-480p/resolve/main/loras/wan/wan21-lightx2v-i2v-14b-480p-cfg-step-distill-rank256-bf16.safetensors" \
   "$MODELS/loras/light.safetensors"
# LoRA: WanPusa
dl "$HF/Kijai/WanVideo_comfy/resolve/main/Pusa/Wan21_PusaV1_LoRA_14B_rank512_bf16.safetensors" \
   "$MODELS/loras/WanPusa.safetensors"
# LoRA: WanFun
dl "$HF/rahul7star/wan2.2Lora/resolve/main/Wan2.2-Fun-A14B-InP-low-noise-HPS2.1.safetensors" \
   "$MODELS/loras/WanFun.reworked.safetensors"
# LoRA: wan i2v lightx2v
dl "$HF/f5aiteam/Wan/resolve/f0800d3b9c36764514ede2bedacb5f30072c1d38/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors" \
   "$MODELS/loras/wan.reworked.safetensors"
# VAE approx
dl "$HF/Kijai/WanVideo_comfy/resolve/main/taew2_1.safetensors" \
   "$MODELS/vae_approx/taew2_1.safetensors"
# ControlNet Uni3C
dl "$HF/Kijai/WanVideo_comfy/resolve/main/Wan21_Uni3C_controlnet_fp16.safetensors" \
   "$MODELS/controlnet/Wan21_Uni3C_controlnet_fp16.safetensors"

log "  Models downloaded"

# ── 6. start ComfyUI ──
log "[6/6] Starting ComfyUI..."
COMFY_PORT=18188
pkill -f "python.*main.py" 2>/dev/null || true
sleep 1
nohup $PYTHON "$COMFY_DIR/main.py" --listen 0.0.0.0 --port $COMFY_PORT > /workspace/comfyui.log 2>&1 &
sleep 5
log "  ComfyUI started on port $COMFY_PORT"

if [ -f /etc/portal.yaml ]; then
    cat > /etc/portal.yaml << YAML
applications:
  Instance Portal:
    hostname: localhost
    external_port: 1111
    internal_port: 11111
    open_path: /
    name: Instance Portal
  ComfyUI:
    hostname: localhost
    external_port: ${COMFY_PORT}
    internal_port: ${COMFY_PORT}
    open_path: /
    name: ComfyUI
YAML
    timeout 5 supervisorctl restart instance_portal 2>/dev/null || true
fi

log ""
log "======================================"
log " Setup complete — ComfyUI on port $COMFY_PORT"
log "======================================"
NODES=$(ls "$COMFY_DIR/custom_nodes/" 2>/dev/null | grep -v "^__" | wc -l)
log " Nodes: $NODES"
for d in diffusion_models vae text_encoders clip_vision loras detection; do
    count=$(ls "$MODELS/$d/" 2>/dev/null | grep -v '^put_' | wc -l)
    [ "$count" -gt 0 ] && log "   $d: $count files"
done
