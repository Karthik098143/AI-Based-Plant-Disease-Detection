"""Download pretrained PlantVillage & Banana ONNX models into ml/model/."""

import argparse
import os
import sys
import requests

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import Config  # noqa: E402


MODEL_ARTIFACTS = [
    {
        "name": "MobileNetV2 PlantVillage (ONNX, 9.2 MB)",
        "url": "https://huggingface.co/onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX/resolve/main/onnx/model.onnx",
        "dest": Config.ONNX_MODEL_PATH,
        "optional": False,
    },
    {
        "name": "MobileNetV2 Config JSON",
        "url": "https://huggingface.co/onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX/resolve/main/config.json",
        "dest": Config.ONNX_CONFIG_PATH,
        "optional": False,
    },
    {
        "name": "CropGuard ResNet50 PlantVillage (INT8 ONNX, 23.8 MB)",
        "url": "https://huggingface.co/AbhiCommits/cropguard-models/resolve/main/cropguard.static-int8.onnx",
        "dest": Config.CROPGUARD_ONNX_PATH,
        "optional": False,
    },
    {
        "name": "CropGuard Class Labels JSON",
        "url": "https://huggingface.co/AbhiCommits/cropguard-models/resolve/main/classes.json",
        "dest": Config.CROPGUARD_CLASSES_PATH,
        "optional": False,
    },
    {
        "name": "Banana Disease Classifier (ONNX, 344 MB)",
        "url": "https://huggingface.co/zunobotics/banana_disease_classifier/resolve/main/model.onnx",
        "dest": Config.BANANA_ONNX_PATH,
        "optional": True,
    },
    {
        "name": "Banana Class Labels JSON",
        "url": "https://huggingface.co/zunobotics/banana_disease_classifier/resolve/main/class_labels.json",
        "dest": Config.BANANA_CLASSES_PATH,
        "optional": True,
    },
    {
        "name": "DINOv2-Small PlantVillage (INT8 ONNX, 23.1 MB)",
        "url": "https://huggingface.co/rodynaemad/plant-disease-dinov2-small/resolve/main/onnx/model_with_features_quantized.onnx",
        "dest": Config.DINOV2_ONNX_PATH,
        "optional": False,
    },
    {
        "name": "DINOv2 PlantVillage Config JSON",
        "url": "https://huggingface.co/rodynaemad/plant-disease-dinov2-small/resolve/main/config.json",
        "dest": Config.DINOV2_CONFIG_PATH,
        "optional": False,
    },
    {
        "name": "PlantNet MobileNetV4 PlantCLEF2024 Species (ONNX, 49.9 MB)",
        "url": "https://huggingface.co/PlantNet/mobilenetv4-conv-s-plantclef2024/resolve/main/onnx/model.onnx",
        "dest": Config.PLANTNET_ONNX_PATH,
        "optional": False,
    },
    {
        "name": "PlantNet 7806-Species Labels JSON",
        "url": "https://huggingface.co/PlantNet/mobilenetv4-conv-s-plantclef2024/resolve/main/labels.json",
        "dest": Config.PLANTNET_LABELS_PATH,
        "optional": False,
    },
    {
        "name": "PlantDoctor SegFormer-B4 117-Class Disease (INT8 ONNX, 68.7 MB)",
        "url": "https://huggingface.co/aungthuhein-dev/plantdoctor-segformer-b4/resolve/main/onnx/model_int8.onnx",
        "dest": Config.SEGFORMER_ONNX_PATH,
        "optional": False,
    },
    {
        "name": "PlantDoctor SegFormer Labels JSON",
        "url": "https://huggingface.co/aungthuhein-dev/plantdoctor-segformer-b4/resolve/main/onnx/labels.json",
        "dest": Config.SEGFORMER_LABELS_PATH,
        "optional": False,
    },
    {
        "name": "Google SigLIP Base Vision Encoder (INT8 ONNX, 94 MB)",
        "url": "https://huggingface.co/Xenova/siglip-base-patch16-224/resolve/main/onnx/vision_model_int8.onnx",
        "dest": Config.SIGLIP_VISION_ONNX_PATH,
        "optional": False,
    },
]


def download_file(url: str, dest: str) -> None:
    """Stream-download a remote artifact cleanly to disk."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pretrained ONNX models for AgroVision AI")
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Skip optional 344 MB Banana specialist model and download only core PlantVillage ONNX models",
    )
    args = parser.parse_args()

    for item in MODEL_ARTIFACTS:
        if args.core_only and item["optional"]:
            continue
        dest = item["dest"]
        if os.path.isfile(dest) and os.path.getsize(dest) > 0:
            print(f"[SKIP] Already present: {item['name']} ({os.path.basename(dest)})")
            continue
        print(f"[DOWN] Downloading {item['name']} ...")
        download_file(item["url"], dest)
        size_mb = os.path.getsize(dest) / (1024 * 1024)
        print(f"[OK]   Saved {os.path.basename(dest)} ({size_mb:.2f} MB)")

    print("\n[DONE] ONNX model setup complete. Run `python app.py` to start AgroVision AI.")


if __name__ == "__main__":
    main()
