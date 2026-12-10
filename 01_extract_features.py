"""
Step 1 - Feature extraction (run once; everyone reuses features_train.npz).

Backends:
  resnet (default): pretrained ResNet50 -> 2048-d embedding. Needs torch:
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  hog   : HOG + colour histogram (no torch needed):  pip install scikit-image
Usage:
    python 01_extract_features.py                 # resnet
    python 01_extract_features.py --backend hog   # if torch will not install
"""
import argparse, os
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from tqdm import tqdm

# Default paths are relative to the folder you run the script from
# (project/train/... and project/test/test/images). Override with --train_dir / --test_dir.
OUT_DIR = "."

CLASS_MAP = {"normal act": "normal", "looking friend": "looking_friend",
             "giving code": "giving_code", "giving object": "passing_objects",
             "cheating": "direct_cheating"}
EXT = (".jpg", ".jpeg", ".png")

ap = argparse.ArgumentParser()
ap.add_argument("--train_dir", default="train")
ap.add_argument("--test_dir", default=os.path.join("test", "test", "images"))
ap.add_argument("--backend", choices=["resnet", "hog"], default="resnet")
ap.add_argument("--batch", type=int, default=32)
args = ap.parse_args()
TRAIN_DIR, TEST_DIR = args.train_dir, args.test_dir

def find_class_root(base):
    """Works for train\\ or train\\train\\ : finds the folder that holds 'normal act'."""
    base = Path(base)
    for p in [base, *base.rglob("*")]:
        if p.is_dir() and (p / "normal act").is_dir():
            return p
    raise FileNotFoundError(f"Could not find class folders (e.g. 'normal act') under {base}")

train_root = find_class_root(TRAIN_DIR)
print("Train classes folder:", train_root)

rows = []
for folder, name in CLASS_MAP.items():
    d = train_root / folder
    if d.is_dir():
        rows += [(str(p), name) for p in sorted(d.iterdir()) if p.suffix.lower() in EXT]
df = pd.DataFrame(rows, columns=["path", "label5"])
df["y"] = (df["label5"] != "normal").astype(int)      # Normal=0, misconduct=1
print(df["label5"].value_counts(), "\nFraud share:", round(df["y"].mean(), 3))

test_paths = sorted(str(p) for p in Path(TEST_DIR).glob("*") if p.suffix.lower() in EXT) \
             if Path(TEST_DIR).is_dir() else []
print("Unlabeled test images:", len(test_paths))

# ---------------------------------------------------------------- backends
if args.backend == "resnet":
    import torch
    from torchvision import models, transforms
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    prep = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                               transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    @torch.no_grad()
    def embed(paths):
        out = []
        for i in tqdm(range(0, len(paths), args.batch)):
            x = torch.stack([prep(Image.open(p).convert("RGB")) for p in paths[i:i + args.batch]])
            out.append(net(x.to(device)).cpu().numpy())
        return np.vstack(out)
else:
    from skimage.feature import hog
    def one(p):
        im = Image.open(p).convert("RGB").resize((128, 128))
        a = np.asarray(im)
        h = hog(np.asarray(im.convert("L")), orientations=9, pixels_per_cell=(16, 16),
                cells_per_block=(2, 2))
        c = np.concatenate([np.histogram(a[..., k], bins=16, range=(0, 255), density=True)[0]
                            for k in range(3)])
        return np.concatenate([h, c])
    def embed(paths):
        return np.vstack([one(p) for p in tqdm(paths)])

# ---------------------------------------------------------------- run
X = embed(df["path"].tolist())
np.savez_compressed(os.path.join(OUT_DIR, "features_train.npz"), X=X, y=df["y"].values,
                    label5=df["label5"].values, path=df["path"].values)
if test_paths:
    np.savez_compressed(os.path.join(OUT_DIR, "features_test_unlabeled.npz"),
                        X=embed(test_paths), path=np.array(test_paths))
print("Done. Train feature matrix:", X.shape, "| backend:", args.backend)
