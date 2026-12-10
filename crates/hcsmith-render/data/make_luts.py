"""Make the compressed LUT files of hcsmith-render from the Blender 5.2 colour management files.

Usage: python3 make_luts.py <blender>/5.2/datafiles/colormanagement <out dir>

Each output file `<name>.lut` is zlib data of: magic b"HCLUT1", u8 dims (1 or 3), u8 channels, u16 size,
then size^dims * channels float32 values (little endian), byte planes split (all byte 0, then byte 1, ...)
for a smaller file. 3D order: red changes fastest (the .cube order). The float32 values are the parsed text
values, as OpenColorIO reads them (float32).
"""
import struct
import sys
import zlib
from array import array

SRC = {
    "agx_base_srgb": "luts/AgX_Base_sRGB.cube",
    "luminance_compensation_bt2020": "luts/luminance_compensation_bt2020.cube",
    "filmic_desat_33": "filmic/filmic_desat_33.cube",
    "filmic_to_0-35_1-30": "filmic/filmic_to_0-35_1-30.spi1d",
    "filmic_to_0-48_1-09": "filmic/filmic_to_0-48_1-09.spi1d",
    "filmic_to_0-60_1-04": "filmic/filmic_to_0-60_1-04.spi1d",
    "filmic_to_0-70_1-03": "filmic/filmic_to_0-70_1-03.spi1d",
    "filmic_to_0-85_1-011": "filmic/filmic_to_0-85_1-011.spi1d",
    "filmic_to_0.99_1-0075": "filmic/filmic_to_0.99_1-0075.spi1d",
    "filmic_to_1.20_1-00": "filmic/filmic_to_1.20_1-00.spi1d",
}


def read_cube(path):
    size, vals = None, []
    for line in open(path):
        t = line.split()
        if not t or t[0].startswith("#"):
            continue
        if t[0] == "LUT_3D_SIZE":
            size = int(t[1])
        elif t[0] in ("TITLE", "DOMAIN_MIN", "DOMAIN_MAX"):
            if t[0] == "DOMAIN_MIN":
                assert [float(x) for x in t[1:]] == [0, 0, 0], path
            if t[0] == "DOMAIN_MAX":
                assert [float(x) for x in t[1:]] == [1, 1, 1], path
        else:
            vals.extend(float(x) for x in t)
    assert size and len(vals) == size ** 3 * 3, path
    return 3, 3, size, vals


def read_spi1d(path):
    size, comps, vals, body = None, None, [], False
    for line in open(path):
        t = line.split()
        if not t:
            continue
        if t[0] == "From":
            assert float(t[1]) == 0.0 and float(t[2]) == 1.0, path
        elif t[0] == "Length":
            size = int(t[1])
        elif t[0] == "Components":
            comps = int(t[1])
        elif t[0] == "{":
            body = True
        elif t[0] == "}":
            body = False
        elif body:
            vals.extend(float(x) for x in t)
    assert comps == 1 and len(vals) == size, path
    return 1, 1, size, vals


def main():
    src, out = sys.argv[1], sys.argv[2]
    for name, rel in SRC.items():
        p = src + "/" + rel
        dims, ch, size, vals = read_cube(p) if p.endswith(".cube") else read_spi1d(p)
        raw = array("f", vals).tobytes()  # float32, little endian on this machine
        planes = b"".join(raw[i::4] for i in range(4))
        data = b"HCLUT1" + struct.pack("<BBH", dims, ch, size) + planes
        open("%s/%s.lut" % (out, name), "wb").write(zlib.compress(data, 9))
        print(name, dims, size, len(raw), "->", len(zlib.compress(data, 9)))


if __name__ == "__main__":
    main()
