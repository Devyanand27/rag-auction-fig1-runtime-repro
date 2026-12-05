"""Download the CIFAR-10 ResNet-50 embeddings cited by the paper ([42],
github.com/MatthewWilletts/Embeddings), verify SHA-256, and write the .npy
files that auction.load_cifar memory-maps.  Usage: python prepare_data.py"""
import bz2, hashlib, os, shutil, urllib.request
import numpy as np

URL = "https://www.dropbox.com/s/nflroijnpeqn3b2/cifar10_embeddings.npz.bz2?dl=1"
SHA_BZ2 = "0843e643383d05af3970484f5e82063b4e5e51a36c8bb4ff3f2ae2c2be5573e9"
SHA_NPZ = "d48f4bb1a27fbafb7fe26427c8210b93ac41d8e693bb43c71ae12b72d26e9b3c"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


os.makedirs("data", exist_ok=True)
bz, npz = "data/cifar10_embeddings.npz.bz2", "data/cifar10_embeddings.npz"
if not os.path.exists(bz):
    urllib.request.urlretrieve(URL, bz)
assert sha256(bz) == SHA_BZ2, "checksum mismatch for downloaded archive"
if not os.path.exists(npz):
    with bz2.open(bz) as src, open(npz, "wb") as dst:
        shutil.copyfileobj(src, dst)
assert sha256(npz) == SHA_NPZ, "checksum mismatch for npz"
d = np.load(npz, allow_pickle=False)  # no pickle: refuse executable payloads
np.save("data/cifar10_x_train.npy", np.ascontiguousarray(d["x_train"], dtype=np.float32))
np.save("data/cifar10_y_train.npy", d["y_train"].argmax(1).astype(np.int64))
print("ok", d["x_train"].shape)
