"""
Generate a 100% self-contained Kaggle training notebook:
`cv_final/CV_final_yolo_micro_qat_kaggle.ipynb`

It embeds `model_yolo_micro.py`, `esp32_simulator.py`, and a Kaggle-native
training cell that auto-discovers `/kaggle/input/*/manifest.json` (created by
`prepare_ov7670_kaggle_bundle.py`) and outputs `det_model_int8.tflite`,
`det_model.cc`, `det_model.h`, and `eval_report.json` to `/kaggle/working/artifacts/`.
"""
import json
import re
from pathlib import Path

REPO_DIR = Path(r"D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline")
SCRIPTS_DIR = REPO_DIR / "cv_final" / "scripts"
OUT_NB = REPO_DIR / "cv_final" / "CV_final_yolo_micro_qat_kaggle.ipynb"


def to_lines(src: str):
    return [ln + "\n" for ln in src.splitlines()]


def main():
    model_src = (SCRIPTS_DIR / "model_yolo_micro.py").read_text(encoding="utf-8")
    sim_src = (SCRIPTS_DIR / "esp32_simulator.py").read_text(encoding="utf-8")
    train_src = (SCRIPTS_DIR / "train_yolo_micro.py").read_text(encoding="utf-8")

    # Adapt train_src paths & build_datasets() for Kaggle /kaggle/input/*/manifest.json
    train_kaggle = train_src
    train_kaggle = re.sub(
        r'REPO_DIR = Path\(.*?\)\nBTC_ROOT = .*?\nBTC_DATA = .*?\nBTC_SPLITS = .*?\nTTA_LBL_DIR = .*?\nEXT_DIR = .*?\nOV_BTC_DIR = .*?\nART_DIR = .*?\n',
        (
            'WORK_DIR = Path("/kaggle/working")\n'
            'ART_DIR = WORK_DIR / "artifacts"\n'
            'KAGGLE_DATA_DIR = next(Path("/kaggle/input").rglob("manifest.json")).parent\n'
        ),
        train_kaggle,
        flags=re.DOTALL,
    )

    kaggle_build_ds = '''def build_datasets():
    manifest = json.loads((KAGGLE_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    train_samples = []
    btc_tr, tta_tr, ext_tr, btc_va, ext_va = [], [], [], [], []

    for item in manifest["train"]:
        fname = item["file"]
        stem = Path(fname).stem
        ip = KAGGLE_DATA_DIR / "images" / "train" / fname
        lp = KAGGLE_DATA_DIR / "labels" / "train" / f"{stem}.txt"
        grp = item["group"]
        is_tta = (grp == "btc_tta")
        is_ext = (grp in ("ext", "ov_btc", "ov7670_real", "ov7670_comp"))
        sample = (ip, lp, is_tta, float(item["weight"]), is_ext)
        rep = int(item.get("repeat", 1))
        train_samples.extend([sample] * rep)
        if grp == "btc":
            btc_tr.append(sample)
        elif grp == "btc_tta":
            tta_tr.append(sample)
        elif grp == "ext":
            ext_tr.append(sample)

    for item in manifest["val"]:
        fname = item["file"]
        stem = Path(fname).stem
        ip = KAGGLE_DATA_DIR / "images" / "val" / fname
        lp = KAGGLE_DATA_DIR / "labels" / "val" / f"{stem}.txt"
        grp = item["group"]
        is_ext = (grp != "btc_val")
        sample = (ip, lp, False, float(item["weight"]), is_ext)
        if grp == "btc_val":
            btc_va.append(sample)
        else:
            ext_va.append(sample)

    print(
        f"Kaggle Dataset -> Total train_samples: {len(train_samples)} "
        f"(unique train={len(manifest['train'])}) | Val_BTC: {len(btc_va)}, Val_EXT+Real: {len(ext_va)}",
        flush=True,
    )
    return train_samples, btc_tr, tta_tr, ext_tr, btc_va, ext_va
'''

    train_kaggle = re.sub(
        r'def build_datasets\(\):.*?return train_samples, btc_tr, tta_tr, ext_tr, btc_va, ext_va\n',
        kaggle_build_ds,
        train_kaggle,
        flags=re.DOTALL,
    )

    # Disable local assets/camera_*.jpg rendering if assets folder doesn't exist on Kaggle
    train_kaggle = train_kaggle.replace(
        'for p in sorted((REPO_DIR / "assets").glob("camera_*.jpg")):',
        'assets_dir = WORK_DIR / "assets"\n    for p in (sorted(assets_dir.glob("camera_*.jpg")) if assets_dir.exists() else []):',
    )
    # Also ensure main() doesn't crash if eval_report writes to ART_DIR
    train_kaggle = train_kaggle.replace(
        'from train_yolo_micro import',
        'from train_yolo_micro_kaggle import',
    )

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": to_lines(
                "# Edge AI Challenge 2026 — Kaggle Full Training (`YOLOMicroESP32` + QAT INT8)\n\n"
                "Notebook **self-contained** để train lại từ đầu trên **Kaggle GPU (T4 / P100)** với toàn bộ dữ liệu `320x240` chuẩn OV7670 (`kaggle_cv_dataset.zip`):\n"
                "- **BTC train (`4,800`) + BTC TTA (`4,000`) + External (`227`) + OV7670 BTC Noisy (`229`) + 76 ảnh OV7670 tự chụp + 152 ảnh cắt ghép `cup` & `toy_car` (`320x240`)**.\n"
                "- Xuất trực tiếp `det_model_int8.tflite`, `det_model.cc`, `det_model.h`, và `eval_report.json` vào `/kaggle/working/artifacts/`."
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                "import sys, json\n"
                "from pathlib import Path\n"
                "import torch, tensorflow as tf\n\n"
                "WORK_SCRIPTS = Path('/kaggle/working/scripts')\n"
                "WORK_SCRIPTS.mkdir(parents=True, exist_ok=True)\n"
                "if str(WORK_SCRIPTS) not in sys.path:\n"
                "    sys.path.insert(0, str(WORK_SCRIPTS))\n\n"
                "manifest_p = next(Path('/kaggle/input').rglob('manifest.json'))\n"
                "summary = json.loads((manifest_p.parent / 'summary.json').read_text(encoding='utf-8'))\n"
                "print(f'PyTorch: {torch.__version__} (CUDA: {torch.cuda.is_available()}) | TF: {tf.__version__}')\n"
                "print('Dataset path:', manifest_p.parent)\n"
                "print('Dataset summary:', json.dumps(summary, indent=2))"
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines("%%writefile /kaggle/working/scripts/model_yolo_micro.py\n" + model_src),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines("%%writefile /kaggle/working/scripts/esp32_simulator.py\n" + sim_src),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines("%%writefile /kaggle/working/scripts/train_yolo_micro_kaggle.py\n" + train_kaggle),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                "import train_yolo_micro_kaggle as tym\n\n"
                "RUN_TRAINING = True  # Bam Run All tren Kaggle se tu dong train Stage 1 (30 ep) + Stage 2 QAT (12 ep) + Export INT8\n"
                "if RUN_TRAINING:\n"
                "    tym.main()"
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                "from pathlib import Path\n"
                "import json\n"
                "from model_yolo_micro import export_to_c_arrays\n\n"
                "art = Path('/kaggle/working/artifacts')\n"
                "tflite_bytes = (art / 'det_model_int8.tflite').read_bytes()\n"
                "export_to_c_arrays(tflite_bytes, art / 'firmware_models', name='det_model')\n"
                "report = json.loads((art / 'eval_report.json').read_text(encoding='utf-8'))\n"
                "print('Recommended CONF_THRESH:', report['recommended_conf_thresh'])\n"
                "print('Files ready to download:', [p.name for p in sorted(art.rglob('*')) if p.is_file()])"
            ),
        },
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Generated Kaggle notebook: {OUT_NB} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
