"""Write a small synthetic sample set in the evaluation layout.

    python make_sample_data.py sample/ [--images 8]

    sample/map/sample_map.tif      1-band uint16 GeoTIFF, WGS84, embedded georeference
    sample/dataset/images/*.png    16-bit grayscale PNG, 320x256
    sample/dataset/metadata.csv    the real column set, ground truth included

The pixels are noise. The set tests the interface (harness, protocol,
scoring), not a method. To test a method, use the released development
data. The script uses only the standard library.
"""
import argparse
import csv
import os
import random
import struct
import uuid
import zlib

W, H = 320, 256
COLUMNS = ["filename", "lat_sc", "lon_sc", "lat_gtruth", "lon_gtruth", "alt", "alt_takeoff_pt_dem",
           "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx", "cam_cy",
           "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"]
LAT0, LON0 = 19.0, 73.0   # arbitrary


def png16(path, rows):
    raw = b"".join(b"\x00" + struct.pack(f">{len(r)}H", *r) for r in rows)

    def chunk(t, data):
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", len(rows[0]), len(rows), 16, 0, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def geotiff(path, size, lat_top, lon_left, deg_per_px, rng):
    pixels = struct.pack(f"<{size * size}H", *(rng.randrange(0, 2048) for _ in range(size * size)))
    scale = struct.pack("<3d", deg_per_px, deg_per_px, 0.0)
    tie = struct.pack("<6d", 0, 0, 0, lon_left, lat_top, 0)
    # GeoKeyDirectory: version 1.1.0, 3 keys: geographic model, pixel-is-area, EPSG:4326
    geokeys = struct.pack("<16H", 1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326)
    extra = [scale, tie, geokeys]
    tags = [(256, 3, 1, size), (257, 3, 1, size), (258, 3, 1, 16), (259, 3, 1, 1), (262, 3, 1, 1),
            (273, 4, 1, None), (277, 3, 1, 1), (278, 3, 1, size), (279, 4, 1, len(pixels)), (339, 3, 1, 1),
            (33550, 12, 3, 0), (33922, 12, 6, 1), (34735, 3, 16, 2)]
    ifd_off = 8
    ifd_len = 2 + 12 * len(tags) + 4
    data_off = ifd_off + ifd_len
    offsets = []
    for blob in extra:
        offsets.append(data_off)
        data_off += len(blob)
    pix_off = data_off
    out = bytearray(b"II*\x00" + struct.pack("<I", ifd_off) + struct.pack("<H", len(tags)))
    for tag, typ, count, val in tags:
        if tag == 273:
            val = pix_off
        if tag in (33550, 33922, 34735):
            out += struct.pack("<HHII", tag, typ, count, offsets[val])
        elif typ == 3:
            out += struct.pack("<HHIHH", tag, typ, count, val, 0)
        else:
            out += struct.pack("<HHII", tag, typ, count, val)
    out += struct.pack("<I", 0)
    for blob in extra:
        out += blob
    out += pixels
    with open(path, "wb") as f:
        f.write(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--images", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(os.path.join(args.out, "map"), exist_ok=True)
    img_dir = os.path.join(args.out, "dataset", "images")
    os.makedirs(img_dir, exist_ok=True)
    geotiff(os.path.join(args.out, "map", "sample_map.tif"), 256, LAT0 + 0.05, LON0 - 0.05, 0.1 / 256, rng)
    rows = []
    for _ in range(args.images):
        name = uuid.UUID(int=rng.getrandbits(128)).hex + ".png"
        png16(os.path.join(img_dir, name), [[rng.randrange(20000, 24000) for _ in range(W)] for _ in range(H)])
        lat, lon = LAT0 + rng.uniform(-0.03, 0.03), LON0 + rng.uniform(-0.03, 0.03)
        rows.append([name, f"{lat:.6f}", f"{lon:.6f}", f"{lat:.6f}", f"{lon:.6f}",
                     f"{rng.uniform(100, 3000):.1f}", "4", f"{rng.uniform(0, 360):.3f}",
                     f"{rng.uniform(-5, 5) % 360:.3f}", f"{rng.uniform(-5, 5) % 360:.3f}",
                     "200.27", "200.20", "158.88", "131.69", "-0.257", "0.0483", "0", "0.000122", "0.00147"])
    with open(os.path.join(args.out, "dataset", "metadata.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    print(f"wrote {args.images} images and a 256x256 map to {args.out}")


if __name__ == "__main__":
    main()
