"""Pinned public model sources. Only the explicit fetch command uses the network."""

import hashlib
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

LA = "https://raw.githubusercontent.com/shallowdream204/LAformer/b4a3dc705874631fa180105b38f3478226d9933f/basicsr/models/archs"
LA_WEIGHTS = (
    "https://huggingface.co/shallowdream204/LAformer/resolve/6c2daa02b874085ed6a93a1591b299b4494d096c"
)
REAL = "https://raw.githubusercontent.com/OpenImagingLab/RealVDeblur/0c9a3cc876cd1b9eaea5f1852925ea9c2fb4b99b/model/src"
WAN = "https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/resolve/37ec512624d61f7aa208f7ea8140a131f93afc9a"
DMD = "https://huggingface.co/RBJin/RealVDeblur/resolve/e843105db1de21b0ee2058b51bb30d9821074ce1"
ARCH = "laformerv2_arch.py"
WEIGHTS = {"motion": "gopro.pth", "defocus": "dpdd_single.pth"}
VIDEO = "realvdeblur_dmd.safetensors"
SOURCES = {
    ARCH: (LA, "7dd1d17a84183aebe122c90c56e2c466fdf6df80d5b34e2bd7a3f79dd701beea"),
    "gopro.pth": (LA_WEIGHTS, "ef7a1529b850094c6e0f607ab932ee93c5e491860e89690c323f3e0fc28d8620"),
    "dpdd_single.pth": (LA_WEIGHTS, "28f09bf2566b3f82d5b5d8eb02533eb494bc45c422efbda9942bbe714097b88e"),
    "flow_match.py": (REAL, "cce34bb152e403b1004c4e854248ac0dcff271ca0921b58f6407f4b020d71581"),
    "lora.py": (REAL, "90cec8cc0ed8bc8cfe93765b0fb825fe9f30392fc9b968e398cf70d1b601d151"),
    "realvdeblur_pipeline.py": (REAL, "a6c375d8d34e9077fbc1d101ff7b7357bf0f6ab369c099498f69c6f8eea605df"),
    "utils.py": (REAL, "b498c2aec8c8741ac24877f023506d24440ac031fca61e66324f6ba7b1c73e46"),
    "wan_video_dit.py": (REAL, "5a3cd8863103d6eafab1b43d1f8eaec11e7599d9a654c68dee996b708a88e34c"),
    "wan_video_dit_twin.py": (REAL, "b935ff94e7bdda94c916bfb650796e0ad93953667692454019ff756b4c0971f7"),
    "wan_video_vae.py": (REAL, "d1ae2001d94741e361d0057b7d38b9d8186700b06b73f737d7d75d0123039020"),
    VIDEO: (DMD, "f016ed5fadd92383d39d1c53ce0b8111f51955a5a966d6d273955ef9bde70c80"),
    "Wan2.1_VAE.pth": (WAN, "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981"),
    "diffusion_pytorch_model.safetensors": (
        WAN,
        "96b6b242ca1c2f24e9d02cd6596066fab6d310e2d7538f33ae267cb18d957e8f",
    ),
}
MODES = {
    "motion": [ARCH, WEIGHTS["motion"]],
    "defocus": [ARCH, WEIGHTS["defocus"]],
    "both": [ARCH, *WEIGHTS.values()],
    "video": [name for name, (url, _) in SOURCES.items() if url in (REAL, WAN, DMD)],
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, name):
    if not path.is_file() or sha256(path) != SOURCES[name][1]:
        raise ValueError(f"Missing asset or SHA-256 mismatch: {path}")


def fetch(root: Path, mode: str):
    root.mkdir(parents=True, exist_ok=True)
    for name in SOURCES if mode == "all" else MODES[mode]:
        path = root / name
        if path.exists():
            verify(path, name)
        else:
            url = SOURCES[name][0] + "/" + name
            with tempfile.TemporaryDirectory(dir=root) as staging:
                tmp = Path(staging) / name
                with urllib.request.urlopen(url, timeout=120) as src, tmp.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                verify(tmp, name)
                path.hardlink_to(tmp)
        print(f"Verified {name}", file=sys.stderr, flush=True)
