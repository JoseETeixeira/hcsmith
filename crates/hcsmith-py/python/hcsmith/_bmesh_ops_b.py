"""Python glue for the bmesh ops of lane M2-B (the ops that make elements).

Lane M2-B owns this file. Most ops need no glue: ``hcsmith.mesh.ops.<name>`` calls the native op
table (``crates/hcsmith-core/src/bm/ops_b.rs``) directly. Put a function in ``OPS`` only when an op
needs Python work before or after the native call (for example a result in a special shape).
Signature: ``fn(bm, **kwargs) -> dict`` like bmesh.ops.

``UTILS`` has the ``bmesh.utils`` functions of lane M2-B (``hcsmith.mesh.utils.<name>``). The
native part is the op ``_utils_<name>`` of the op table.
"""
import json as _json

OPS = {}


def _native_util(bm, name, args):
    from . import _bmesh
    try:
        out = bm._d.bmesh_op("_utils_" + name, _json.dumps({k: _bmesh._encode(x) for k, x in args.items()}))
    except ValueError as ex:
        # "bmesh.ops._utils_face_split(): face_split(...): ..." -> the bmesh.utils message.
        msg = str(ex)
        cut = msg.find("(): ")
        raise ValueError(msg[cut + 4:] if cut != -1 else msg) from None
    bm._touch()
    return _bmesh._decode(bm, _json.loads(out))


def face_split(face, vert_a, vert_b, *, coords=None, use_exist=True, source=None):
    """``bmesh.utils.face_split(face, vert_a, vert_b, coords=(), use_exist=True, source=None)``:
    returns ``(BMFace, BMLoop)``. ``coords`` is not ported."""
    if coords is not None and len(coords) == 0:
        coords = None
    r = _native_util(face._bm, "face_split", {"face": face, "vert_a": vert_a, "vert_b": vert_b,
                                              "coords": coords, "use_exist": bool(use_exist), "source": source})
    return r["face"], r["loop"]


UTILS = {"face_split": face_split}
