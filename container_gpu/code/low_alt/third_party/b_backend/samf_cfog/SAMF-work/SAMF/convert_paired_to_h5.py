import json, os, sys
import h5py, numpy as np
from PIL import Image
from tqdm import tqdm

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for in_split, out_split in [("train", "train"), ("valid", "val"), ("test", "test")]:
    pairs = json.load(open(os.path.join(src, in_split, "pairs.json")))
    # satellite = database (RGB), thermal = queries (IR)
    for kind, key in [("database", "satellite"), ("queries", "thermal")]:
        out = os.path.join(dst, f"{out_split}_{kind}.h5")
        with h5py.File(out, "w") as hf:
            data = hf.create_dataset("image_data", (len(pairs), 512, 512, 3), dtype="uint8")
            names = []
            for i, p in enumerate(tqdm(pairs, desc=out)):
                img = Image.open(os.path.join(src, p[key])).convert("RGB")
                if img.size != (512, 512):
                    img = img.resize((512, 512))
                data[i] = np.asarray(img)
                # loader parses UTM from name.split("@")[1:3]; pair_id keeps names unique
                names.append(f"@{p['center_map_x']:.3f}@{p['center_map_y']:.3f}@{p['pair_id']}")
            hf.create_dataset("image_name", data=np.array(names, dtype="S"))
            hf.create_dataset("image_size", data=np.full((len(pairs), 2), 512, dtype="int64"))
