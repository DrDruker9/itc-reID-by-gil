"""
Download VeRi-776 from Kaggle using kagglehub and prepare list files for CLIP-SENet.

Usage:
    python scripts/download_veri_kaggle.py
    python scripts/download_veri_kaggle.py --output data/veri776

Requires: pip install kagglehub
Kaggle account and API credentials may be required (see kagglehub docs).
"""

import argparse
import re
from pathlib import Path


def download_kaggle_veri() -> Path:
    """Download VeRi dataset from Kaggle. Returns path to downloaded files."""
    try:
        import kagglehub
    except ImportError:
        raise ImportError("Install kagglehub: pip install kagglehub")
    path = kagglehub.dataset_download("abhyudaya12/veri-vehicle-re-identification-dataset")
    return Path(path)


def find_images(root: Path) -> list[Path]:
    """Recursively find image files under root."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts]


def veri_id_from_filename(name: str) -> int | None:
    """Extract vehicle ID from VeRi-style filename, e.g. 0001_c002_000030.jpg -> 1."""
    match = re.match(r"^(\d+)_c\d+_\d+", name, re.IGNORECASE)
    return int(match.group(1)) if match else None


def build_lists_from_folders(root: Path) -> bool:
    """
    If root contains train/ and test/ (or similar) with images, build train_list.txt in root.
    VeRi naming: 0001_c001_0001.jpg -> vehicle_id 1. Returns True if lists were written.
    """
    train_dir = root / "train"
    test_dir = root / "test"
    for d in (root / "Train"), (root / "Training"), (root / "train_images"):
        if d.exists():
            train_dir = d
            break
    for d in (root / "Test"), (root / "Testing"), (root / "test_images"):
        if d.exists():
            test_dir = d
            break
    if not train_dir.exists():
        return False
    train_images = find_images(train_dir)
    test_images = find_images(test_dir) if test_dir.exists() else []
    train_pairs: list[tuple[str, int]] = []
    test_pairs: list[tuple[str, int]] = []
    for p in train_images:
        vid = veri_id_from_filename(p.name)
        if vid is not None:
            rel = p.relative_to(root)
            train_pairs.append((str(rel).replace("\\", "/"), vid))
    for p in test_images:
        vid = veri_id_from_filename(p.name)
        if vid is not None:
            rel = p.relative_to(root)
            test_pairs.append((str(rel).replace("\\", "/"), vid))
    if not train_pairs:
        return False
    with open(root / "train_list.txt", "w") as f:
        for rel, id_ in sorted(train_pairs, key=lambda x: (x[1], x[0])):
            f.write(f"{rel} {id_}\n")
    if test_pairs:
        with open(root / "gallery_list.txt", "w") as f:
            for rel, id_ in sorted(test_pairs, key=lambda x: (x[1], x[0])):
                f.write(f"{rel} {id_}\n")
        with open(root / "query_list.txt", "w") as f:
            seen_id = set()
            for rel, id_ in sorted(test_pairs, key=lambda x: (x[1], x[0])):
                if id_ not in seen_id:
                    seen_id.add(id_)
                    f.write(f"{rel} {id_}\n")
    return True


def build_lists_from_name_txt(root: Path) -> bool:
    """
    If root has name_train.txt / name_test.txt (lines: image_path id), copy to train_list.txt.
    Returns True if lists were written.
    """
    name_train = root / "name_train.txt"
    name_test = root / "name_test.txt"
    if not name_train.exists():
        for n in ("train_list.txt", "train.txt", "train_names.txt"):
            if (root / n).exists():
                name_train = root / n
                break
    if not name_train.exists():
        return False
    with open(name_train) as fr:
        lines = [l.strip() for l in fr if l.strip()]
    with open(root / "train_list.txt", "w") as fw:
        for line in lines:
            parts = line.split()
            if len(parts) >= 2:
                fw.write(f"{parts[0]} {int(parts[1])}\n")
    if name_test.exists():
        with open(name_test) as fr:
            lines = [l.strip() for l in fr if l.strip()]
        with open(root / "gallery_list.txt", "w") as fw:
            for line in lines:
                parts = line.split()
                if len(parts) >= 2:
                    fw.write(f"{parts[0]} {int(parts[1])}\n")
        with open(root / "query_list.txt", "w") as fw:
            seen = set()
            for line in lines:
                parts = line.split()
                if len(parts) >= 2:
                    id_ = int(parts[1])
                    if id_ not in seen:
                        seen.add(id_)
                        fw.write(f"{parts[0]} {id_}\n")
    return True


def main():
    parser = argparse.ArgumentParser(description="Download VeRi from Kaggle and prepare list files")
    parser.add_argument(
        "--output",
        type=str,
        default="data/veri776",
        help="Output directory (default: data/veri776). List files will be written here; images may stay in Kaggle cache.",
    )
    parser.add_argument("--link", action="store_true", help="Symlink Kaggle train/test into --output so one root holds both images and list files")
    args = parser.parse_args()
    out_root = Path(args.output)
    print("Downloading VeRi from Kaggle (abhyudaya12/veri-vehicle-re-identification-dataset)...")
    kaggle_path = download_kaggle_veri()
    print("Path to dataset files:", kaggle_path)
    for f in sorted(kaggle_path.iterdir())[:25]:
        print("  ", f.name)
    # If a single subfolder (e.g. 'VeRi'), descend into it
    children = [d for d in kaggle_path.iterdir() if d.is_dir()]
    if len(children) == 1:
        kaggle_path = children[0]
        print("Descending into:", kaggle_path)
        for f in sorted(kaggle_path.iterdir())[:25]:
            print("  ", f.name)
    root_to_use: Path = kaggle_path
    if args.link:
        out_root.mkdir(parents=True, exist_ok=True)
        for name in ("train", "test", "Train", "Test", "train_images", "test_images"):
            src = kaggle_path / name
            dst = out_root / name
            if src.exists() and not dst.exists():
                try:
                    dst.symlink_to(src.absolute())
                    print("Symlinked", name, "->", src)
                except OSError:
                    pass
        if (out_root / "train").exists() or (out_root / "Train").exists():
            root_to_use = out_root
    if build_lists_from_name_txt(root_to_use):
        print("Built list files from name_train.txt / name_test.txt in", root_to_use)
    elif build_lists_from_folders(root_to_use):
        print("Built list files from train/test folders in", root_to_use)
    else:
        print("Could not auto-build train_list.txt. Inspect the dataset and create manually:")
        print("  train_list.txt: one line per image, 'path id' (path relative to data root)")
        print("  query_list.txt, gallery_list.txt: same format for evaluation")
    print("Done. Set config data.root to:", root_to_use.absolute())


if __name__ == "__main__":
    main()
