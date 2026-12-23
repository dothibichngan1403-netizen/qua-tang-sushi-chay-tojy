import importlib
import json
import subprocess
import sys
from pathlib import Path


def ensure_package(import_name, pip_name):
    try:
        return importlib.import_module(import_name)
    except ImportError:
        print(f"[PIP] Installing {pip_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
        return importlib.import_module(import_name)


PIL = ensure_package("PIL", "pillow")
cv2 = ensure_package("cv2", "opencv-python-headless")
np = ensure_package("numpy", "numpy")

from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
IMG_DIR = BASE_DIR / "assets" / "images"
RAW_DIR = BASE_DIR / "_work" / "raw_images"
REPORT_PATH = BASE_DIR / "_work" / "enhance_report.json"

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def enhance_single_image(src_path: Path, dst_path: Path) -> dict:
    # Read via Pillow to stay 100% safe on Unicode Windows paths
    with Image.open(src_path) as raw_im:
        im = ImageOps.exif_transpose(raw_im).convert("RGB")

    orig_w, orig_h = im.size
    upscaled = False

    # Upscale 2x with Lanczos when width < 1000px
    if orig_w < 1000:
        im = im.resize((orig_w * 2, orig_h * 2), Image.Resampling.LANCZOS)
        upscaled = True

    arr_rgb = np.array(im, dtype=np.uint8)
    bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)

    # Gentle edge-preserving smoothing after 2x upscale to minimize jaggies
    if upscaled:
        bgr = cv2.bilateralFilter(bgr, d=5, sigmaColor=22, sigmaSpace=22)

    # Light grain denoising
    bgr = cv2.fastNlMeansDenoisingColored(
        bgr,
        None,
        h=3,
        hColor=3,
        templateWindowSize=7,
        searchWindowSize=21,
    )

    # Gentle local contrast enhancement (CLAHE on LAB L-channel, blended 65/35)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_chan)
    l_blend = cv2.addWeighted(l_clahe, 0.65, l_chan, 0.35, 0)
    lab_merged = cv2.merge((l_blend, a_chan, b_chan))
    bgr = cv2.cvtColor(lab_merged, cv2.COLOR_LAB2BGR)

    # Subtle natural saturation boost (+6%)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.06, 0, 255)
    bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Moderate Unsharp Mask
    blur = cv2.GaussianBlur(bgr, (0, 0), sigmaX=1.2)
    bgr = cv2.addWeighted(bgr, 1.38, blur, -0.38, 0)

    out_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out_im = Image.fromarray(out_rgb, mode="RGB")

    # Always save optimized JPEG via Pillow (Unicode-safe)
    out_im.save(
        dst_path,
        format="JPEG",
        quality=90,
        optimize=True,
        progressive=True,
    )

    final_w, final_h = out_im.size
    return {
        "filename": dst_path.name,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "final_w": final_w,
        "final_h": final_h,
        "upscaled": upscaled,
        "is_low_res_orig": orig_w < 1280,
        "size_kb": round(dst_path.stat().st_size / 1024, 1),
    }


def main():
    if not IMG_DIR.exists():
        print(f"[ERROR] Image directory not found: {IMG_DIR}")
        sys.exit(1)

    target_files = sorted(
        p for p in IMG_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if not target_files:
        print(f"[WARN] No images found in {IMG_DIR}")
        return

    report = []
    for img_path in target_files:
        raw_candidate = RAW_DIR / img_path.name
        src_path = raw_candidate if raw_candidate.exists() else img_path
        dst_path = IMG_DIR / f"{img_path.stem}.jpg"
        print(f"[ENHANCE] {img_path.name} (source: {'raw' if raw_candidate.exists() else 'assets'})...")
        info = enhance_single_image(src_path, dst_path)
        if img_path != dst_path and img_path.exists():
            img_path.unlink()
        report.append(info)
        print(
            f"   -> {info['orig_w']}x{info['orig_h']} => {info['final_w']}x{info['final_h']} "
            f"| upscaled={info['upscaled']} | low_res_frame={info['is_low_res_orig']} | {info['size_kb']} KB"
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Enhanced {len(report)} images. Report saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
