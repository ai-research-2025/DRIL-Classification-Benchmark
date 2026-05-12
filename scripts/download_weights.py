#!/usr/bin/env python3
"""
download_weights.py
-------------------
Downloads RETFound fine-tuned checkpoints and the foundation model from
the shared Google Drive folder.

Usage:
    # Download everything needed for the Gradio demo (recommended)
    python scripts/download_weights.py --mode demo --output_dir ./checkpoints

    # Download a specific strategy's checkpoints
    python scripts/download_weights.py --mode conservative --output_dir ./checkpoints
    python scripts/download_weights.py --mode moderate     --output_dir ./checkpoints
    python scripts/download_weights.py --mode baseline     --output_dir ./checkpoints

    # Download the entire Drive folder at once
    python scripts/download_weights.py --mode folder --output_dir ./checkpoints

Requirements:
    pip install gdown

Drive folder: https://drive.google.com/drive/folders/1MaenUEydngBCDaa-WqbwX8cGv5EzpYR_
"""

import argparse
import os
import subprocess
import sys


DRIVE_FOLDER_ID = "1MaenUEydngBCDaa-WqbwX8cGv5EzpYR_"

# ---------------------------------------------------------------------------
# Foundation model
# ---------------------------------------------------------------------------
FOUNDATION_MODEL = {
    "RETFound_oct.pth": "1v2v5XGMr7ipCyESE1jnASzLdANJDSLXv",
}

# ---------------------------------------------------------------------------
# Per-fold fine-tuned checkpoints
# These are averaged (ensembled) at inference time for best performance.
# ---------------------------------------------------------------------------
CHECKPOINT_FILES = {
    # Baseline (head-only, CV fold checkpoints)
    "retfound_v2_cv_fold1_best.pth": "1qUnrX9LJ6DF2ysG67rjiQzo4XtzJc5WW",
    "retfound_v2_cv_fold2_best.pth": "1oEvZA2oQSXaxMbi7_-fnF5w9BDI7l_lZ",
    "retfound_v2_cv_fold3_best.pth": "18w5XtZKA2HmSn0TqtDMa3yLC_rKYtHnb",
    "retfound_v2_cv_fold4_best.pth": "1Jnoj-W6oQqp2l7GIYuqQ5e_WZRsII4Da",
    "retfound_v2_cv_fold5_best.pth": "1d9stMnIjfcJoqeraFHFKKj8XquTV28KV",
    # Conservative fine-tuning (top-4 blocks unfrozen)
    "retfound_v2_conservative_fold1.pth": "110xefhcDD01YMGFcZ-6Hcv3zLm731vgu",
    "retfound_v2_conservative_fold2.pth": "1gEzlq-LF7R7pNnd1Ud5sePtnRx0XI-mt",
    "retfound_v2_conservative_fold3.pth": "1TRR0DuDHj99_qGC8KSbt50KLselMv1ti",
    "retfound_v2_conservative_fold4.pth": "1huVy9EpLqa88MU3O5kfYrDLwGnm4TWOH",
    "retfound_v2_conservative_fold5.pth": "1U0MwwuOji3P8psTjzwkNQqL81bXtm50d",
    # Moderate fine-tuning (top-8 blocks unfrozen)
    "retfound_v2_moderate_fold1.pth": "1y-xO33wRQAlgNrioYoSfOx019bNv30y-",
    "retfound_v2_moderate_fold2.pth": "1r6f-EmdZnRgdGm4W9RaAO_dSRoqQkj_0",
    "retfound_v2_moderate_fold3.pth": "1Mak5FuHl2jAZMS2NglR7T0gl09r0bXdR",
    "retfound_v2_moderate_fold4.pth": "1qFE1CB3x96U1PakP0OAzKTUBUKfrqiZO",
    "retfound_v2_moderate_fold5.pth": "1afUmpapz1dryl43rqVCE5QSEBLbaDGaw",
}

# Strategy groupings for selective download
STRATEGY_GROUPS = {
    "baseline":     [k for k in CHECKPOINT_FILES if "cv_fold" in k],
    "conservative": [k for k in CHECKPOINT_FILES if "conservative" in k],
    "moderate":     [k for k in CHECKPOINT_FILES if "moderate" in k],
    # "demo" = foundation model + best-performing strategy (conservative)
    "demo":         [k for k in CHECKPOINT_FILES if "conservative" in k],
}


def check_gdown():
    try:
        import gdown  # noqa: F401
    except ImportError:
        print("gdown is not installed. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown"])


def _download_file(gdown, file_id: str, out_path: str, filename: str):
    """Download a single file, skipping if already present."""
    if os.path.exists(out_path):
        print(f"  Already exists: {filename}")
        return
    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"  Downloading {filename} ...")
    gdown.download(url, out_path, quiet=False)


def download_folder(output_dir: str):
    """Download the entire shared Drive folder using gdown."""
    import gdown
    os.makedirs(output_dir, exist_ok=True)
    url = f"https://drive.google.com/drive/folders/{DRIVE_FOLDER_ID}"
    print(f"Downloading from: {url}")
    print(f"Output directory: {output_dir}")
    gdown.download_folder(url=url, output=output_dir, quiet=False, use_cookies=False)
    print(f"\nDownload complete. Checkpoints saved to: {output_dir}")


def download_by_strategy(output_dir: str, strategy: str):
    """
    Download checkpoints for a specific strategy group.
    Also always downloads the foundation model (RETFound_oct.pth).
    """
    import gdown
    os.makedirs(output_dir, exist_ok=True)

    # Always grab the foundation model first
    for fname, fid in FOUNDATION_MODEL.items():
        _download_file(gdown, fid, os.path.join(output_dir, fname), fname)

    files_to_download = STRATEGY_GROUPS.get(strategy, [])
    if not files_to_download:
        print(f"Unknown strategy '{strategy}'. Choose from: {list(STRATEGY_GROUPS.keys())}")
        return

    print(f"\nDownloading {strategy} checkpoints ({len(files_to_download)} files)...")
    for filename in files_to_download:
        file_id = CHECKPOINT_FILES[filename]
        _download_file(gdown, file_id, os.path.join(output_dir, filename), filename)

    print(f"\nDone. Files saved to: {output_dir}")


def download_individual(output_dir: str):
    """Download all checkpoint files individually by their Drive file IDs."""
    import gdown
    os.makedirs(output_dir, exist_ok=True)
    # Foundation model
    for fname, fid in FOUNDATION_MODEL.items():
        _download_file(gdown, fid, os.path.join(output_dir, fname), fname)
    # All fine-tuned checkpoints
    for filename, file_id in CHECKPOINT_FILES.items():
        _download_file(gdown, file_id, os.path.join(output_dir, filename), filename)


def main():
    parser = argparse.ArgumentParser(
        description="Download RETFound DRIL model checkpoints from Google Drive"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./checkpoints",
        help="Directory to save downloaded checkpoints (default: ./checkpoints)",
    )
    parser.add_argument(
        "--mode",
        choices=["folder", "individual", "demo", "conservative", "moderate", "baseline"],
        default="demo",
        help=(
            "Download mode:\n"
            "  demo         - Foundation model + conservative fold checkpoints (for Gradio app)\n"
            "  conservative - Foundation model + 5 conservative fold checkpoints\n"
            "  moderate     - Foundation model + 5 moderate fold checkpoints\n"
            "  baseline     - Foundation model + 5 baseline CV fold checkpoints\n"
            "  individual   - All checkpoints (foundation + all 15 fold files)\n"
            "  folder       - Entire Drive folder via gdown (includes results/logs)\n"
            "(default: demo)"
        ),
    )
    args = parser.parse_args()

    check_gdown()

    if args.mode == "folder":
        download_folder(args.output_dir)
    elif args.mode == "individual":
        download_individual(args.output_dir)
    else:
        # demo, conservative, moderate, baseline all use the strategy-based downloader
        download_by_strategy(args.output_dir, args.mode)


if __name__ == "__main__":
    main()
