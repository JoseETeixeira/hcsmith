"""``bpy.data.collections`` and ``Collection`` (Blender 5.2 rules, measured with ``blender -b``).

- ``hcsmith.data.collections`` (= ``scene.collections``): ``new(name)`` (a unique name gets ".001"),
  ``remove(collection)``, ``get``, ``[name]``, ``len``, iteration in creation order.
- ``Collection``: ``name``, ``objects`` (``link``, ``unlink``), ``children`` (``link``, ``unlink``),
  ``all_objects`` (its objects, then the objects of the children, recursive, each object once), ``users``
  (parent links and modifier pointers), ``hide_viewport``, ``hide_render``, ``hide_select``.
- ``scene.collection`` is the scene collection: its ``children`` take collections. An object is in the scene
  when the scene collection or a collection under it has the object. ``scene.objects`` order: the
  objects of the scene collection, then ``all_objects`` of each child collection.
- ``remove(collection)``: the objects stay in the file data (only the link goes), the child links go, and
  modifier pointers to it become None.
- The collections live in the session. glTF has no collections: ``save`` writes the objects of the
  collections under the scene collection, but not the collections.
"""


class Collection:
    """A ``bpy.types.Collection``."""

    __slots__ = ("_s", "_rec")

    def __init__(self, scene, rec):
        self._s = scene
        self._rec = rec

    def __eq__(self, other):
        return isinstance(other, Collection) and other._rec is self._rec

    def __hash__(self):
        return id(self._rec)

    def __repr__(self):
        return '<bpy_struct, Collection("%s")>' % self._rec["name"]

    def _alive(self):
        if not any(r is self._rec for r in self._s._cols):
            raise ReferenceError("StructRNA of type Collection has been removed")
        return self._rec

    @property
    def name(self):
        return self._rec["name"]

    @name.setter
    def name(self, v):
        rec = self._alive()
        old = rec["name"]
        new = _unique(self._s, str(v), skip=rec)
        rec["name"] = new
        _rename_pointers(self._s, old, new)

    @property
    def objects(self):
        return _Objects(self._s, self._alive())

    @property
    def children(self):
        return _Children(self._s, self._alive())

    @property
    def all_objects(self):
        from . import Object
        return tuple(Object(self._s, u) for u in _all_uids(self._s, self._alive()))

    @property
    def users(self):
        rec = self._alive()
        n = sum(1 for r in self._s._cols if any(c is rec for c in r["children"]))
        n += sum(1 for c in self._s._root_children if c is rec)
        return n + len(_pointer_users(self._s, rec["name"]))

    def __getattr__(self, name):
        if name in ("hide_viewport", "hide_render", "hide_select"):
            return self._rec.get(name, False)
        raise AttributeError("'Collection' object has no attribute '%s'" % name)

    def __setattr__(self, name, v):
        if name in Collection.__slots__:
            object.__setattr__(self, name, v)
        elif name in ("hide_viewport", "hide_render", "hide_select"):
            self._alive()[name] = bool(v)
        elif name == "name":
            Collection.name.fset(self, v)
        else:
            raise AttributeError("'Collection' object attribute '%s' is read-only" % name)


class SceneCollection:
    """``scene.collection``: the scene collection (objects and child collections)."""

    __slots__ = ("_s",)

    def __init__(self, scene):
        self._s = scene

    def __eq__(self, other):
        return isinstance(other, SceneCollection) and other._s is self._s

    def __hash__(self):
        return id(self._s)

    name = property(lambda self: "Scene Collection")

    @property
    def objects(self):
        return _SceneObjects(self._s)

    @property
    def children(self):
        return _Children(self._s, None)

    @property
    def all_objects(self):
        return tuple(self._s.objects)

    users = property(lambda self: 1)


def _unique(scene, name, skip=None):
    names = {r["name"] for r in scene._cols if r is not skip}
    if name not in names:
        return name
    base = name
    if len(name) > 4 and name[-4] == "." and name[-3:].isdigit():
        base = name[:-4]
    i = 1
    while "%s.%03d" % (base, i) in names:
        i += 1
    return "%s.%03d" % (base, i)


def _all_uids(scene, rec, seen=None):
    """``BKE_collection_object_cache_get`` order: the objects of the collection, then the children."""
    out = [] if seen is None else seen
    for u in rec["objects"]:
        if u not in out:
            out.append(u)
    for c in rec["children"]:
        _all_uids(scene, c, out)
    return out


def scene_uids(scene):
    """Objects in a collection under the scene collection (in the ``all_objects`` order of the children)."""
    out = []
    for c in scene._root_children:
        _all_uids(scene, c, out)
    return out


def _is_ancestor(rec, other):
    """True when ``other`` is ``rec`` or is under ``rec``."""
    if rec is other:
        return True
    return any(_is_ancestor(c, other) for c in rec["children"])


def _parent_name(scene, rec):
    if any(c is rec for c in scene._root_children):
        return "Scene Collection"
    for r in scene._cols:
        if any(c is rec for c in r["children"]):
            return r["name"]
    return None


class _Objects:
    """``Collection.objects``."""

    __slots__ = ("_s", "_rec")

    def __init__(self, scene, rec):
        self._s = scene
        self._rec = rec

    def _list(self):
        from . import Object
        return [Object(self._s, u) for u in self._rec["objects"]]

    def link(self, ob):
        from . import Object
        if not isinstance(ob, Object):
            raise TypeError('CollectionObjects.link(): error with argument 1, "object" -  Function.object expected '
                            'a Object type, not %s' % type(ob).__name__)
        if ob._uid in self._rec["objects"]:
            raise RuntimeError("Error: Object '%s' already in collection '%s'\n" % (ob.name, self._rec["name"]))
        self._rec["objects"].append(ob._uid)

    def unlink(self, ob):
        if ob._uid not in self._rec["objects"]:
            raise RuntimeError("Error: Object '%s' not in collection '%s'\n" % (ob.name, self._rec["name"]))
        self._rec["objects"].remove(ob._uid)

    def __iter__(self):
        return iter(self._list())

    def __len__(self):
        return len(self._rec["objects"])

    def __getitem__(self, k):
        if isinstance(k, str):
            for ob in self._list():
                if ob.name == k:
                    return ob
            raise KeyError("bpy_prop_collection[key]: key %r not found" % k)
        return self._list()[k]

    def __contains__(self, k):
        return any(ob == k or ob.name == k for ob in self._list())

    def get(self, name, default=None):
        return next((ob for ob in self._list() if ob.name == name), default)

    def keys(self):
        return [ob.name for ob in self._list()]


class _SceneObjects(_Objects):
    """``scene.collection.objects``: the objects of the scene collection only."""

    def __init__(self, scene):
        super().__init__(scene, None)

    def _list(self):
        from . import Object
        return [Object(self._s, u) for u in self._s._d.object_order() if u not in self._s._unlinked]

    def link(self, ob):
        if ob._uid not in self._s._unlinked and ob._uid in self._s._d.object_order():
            raise RuntimeError("Error: Object '%s' already in collection 'Scene Collection'\n" % ob.name)
        self._s._unlinked.discard(ob._uid)

    def unlink(self, ob):
        if ob._uid in self._s._unlinked:
            raise RuntimeError("Error: Object '%s' not in collection 'Scene Collection'\n" % ob.name)
        self._s._unlinked.add(ob._uid)

    def __len__(self):
        return len(self._list())


class _Children:
    """``Collection.children`` (``rec`` None: the scene collection)."""

    __slots__ = ("_s", "_rec")

    def __init__(self, scene, rec):
        self._s = scene
        self._rec = rec

    def _recs(self):
        return self._s._root_children if self._rec is None else self._rec["children"]

    def _pname(self):
        return "Scene Collection" if self._rec is None else self._rec["name"]

    def link(self, child):
        if not isinstance(child, Collection):
            raise TypeError('CollectionChildren.link(): error with argument 1, "child" -  Function.child expected a '
                            'Collection type, not %s' % type(child).__name__)
        rec = child._alive()
        if any(c is rec for c in self._recs()):
            raise RuntimeError("Error: Collection '%s' already in collection '%s'\n" % (rec["name"], self._pname()))
        if self._rec is not None and _is_ancestor(rec, self._rec):
            # Blender gives this text for a cycle (BKE_collection_child_add fails).
            raise RuntimeError("Error: Collection '%s' already in collection '%s'\n" % (rec["name"], self._pname()))
        self._recs().append(rec)

    def unlink(self, child):
        rec = child._alive()
        lst = self._recs()
        for i, c in enumerate(lst):
            if c is rec:
                del lst[i]
                return
        raise RuntimeError("Error: Collection '%s' not in collection '%s'\n" % (rec["name"], self._pname()))

    def __iter__(self):
        return iter([Collection(self._s, r) for r in self._recs()])

    def __len__(self):
        return len(self._recs())

    def __getitem__(self, k):
        items = [Collection(self._s, r) for r in self._recs()]
        if isinstance(k, str):
            for c in items:
                if c.name == k:
                    return c
            raise KeyError("bpy_prop_collection[key]: key %r not found" % k)
        return items[k]

    def get(self, name, default=None):
        return next((Collection(self._s, r) for r in self._recs() if r["name"] == name), default)

    def keys(self):
        return [r["name"] for r in self._recs()]


class CollectionList:
    """``bpy.data.collections``."""

    __slots__ = ("_s",)

    def __init__(self, scene):
        self._s = scene

    def new(self, name):
        rec = {"name": _unique(self._s, str(name)), "objects": [], "children": []}
        self._s._cols.append(rec)
        return Collection(self._s, rec)

    def remove(self, collection, do_unlink=True, do_id_user=True, do_ui_user=True):
        rec = collection._alive()
        self._s._cols[:] = [r for r in self._s._cols if r is not rec]
        self._s._root_children[:] = [c for c in self._s._root_children if c is not rec]
        for r in self._s._cols:
            r["children"][:] = [c for c in r["children"] if c is not rec]
        _clear_pointers(self._s, rec["name"])

    def _sorted(self):
        # Blender keeps each ID list sorted by name
        return sorted(self._s._cols, key=lambda r: r["name"])

    def __iter__(self):
        return iter([Collection(self._s, r) for r in self._sorted()])

    def __len__(self):
        return len(self._s._cols)

    def __getitem__(self, k):
        if isinstance(k, str):
            for r in self._s._cols:
                if r["name"] == k:
                    return Collection(self._s, r)
            raise KeyError("bpy_prop_collection[key]: key %r not found" % k)
        return Collection(self._s, self._sorted()[k])

    def __contains__(self, k):
        return any(r["name"] == (k.name if isinstance(k, Collection) else k) for r in self._s._cols)

    def get(self, name, default=None):
        return next((Collection(self._s, r) for r in self._s._cols if r["name"] == name), default)

    def keys(self):
        return [r["name"] for r in self._sorted()]

    def values(self):
        return list(self)

    def items(self):
        return [(c.name, c) for c in self]


def users_collection(ob):
    """``Object.users_collection``: the collections that have the object, then the scene collection."""
    out = [Collection(ob._s, r) for r in ob._s._cols if ob._uid in r["objects"]]
    if ob._uid not in ob._s._unlinked:
        out.append(SceneCollection(ob._s))
    return tuple(out)


def forget_object(scene, uid):
    """``bpy.data.objects.remove``: the object leaves all collections."""
    for r in scene._cols:
        if uid in r["objects"]:
            r["objects"].remove(uid)


# Modifier pointers (``BooleanModifier.collection``) are stored by name in the node extras.

def _pointer_rows(scene):
    from . import _modstack
    for ob in scene.objects:
        if ob.type != "MESH":
            continue
        recs = _modstack._records(ob)
        for r in recs:
            for k, v in (r.get("props") or {}).items():
                p = _modstack._TYPES[r["type"]]["props"].get(k)
                if p is not None and p.get("fixed_type") == "Collection":
                    yield ob, recs, r, k, v


def _pointer_users(scene, name):
    return [1 for _, _, _, _, v in _pointer_rows(scene) if v == name]


def _rename_pointers(scene, old, new):
    from . import _modstack
    changed = {}
    for ob, recs, r, k, v in list(_pointer_rows(scene)):
        if v == old:
            r["props"][k] = new
            changed[ob._uid] = (ob, recs)
    for ob, recs in changed.values():
        _modstack._store(ob, recs)


def _clear_pointers(scene, name):
    from . import _modstack
    changed = {}
    for ob, recs, r, k, v in list(_pointer_rows(scene)):
        if v == name:
            r["props"][k] = None
            changed[ob._uid] = (ob, recs)
    for ob, recs in changed.values():
        _modstack._store(ob, recs)
