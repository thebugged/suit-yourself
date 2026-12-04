"""Build the realistic mannequin for the web app from MakeHuman's body model.

MakeHuman (https://github.com/makehumancommunity/makehuman) publishes its base
mesh and shape targets under CC0. This script takes the body mesh, makes a
young adult female and male version of it, and keeps a set of shape targets
(weight, muscle, height and MakeHuman's tape-measure targets) as morphs the
browser can blend.

It also measures the mesh the way ANSUR II measured people (circumferences as a
tape would go round, heights from the floor) and records how each morph
changes each measurement. The browser uses that table to find the morph
weights that give the measurements the body model predicts.

    git clone --depth 1 https://github.com/makehumancommunity/makehuman.git
    python src/build_body.py path/to/makehuman/makehuman/data

It also lowers the arms from MakeHuman's A pose with linear blend skinning, and
converts a set of MakeHuman clothing assets (.mhclo, CC0 and CC-BY, downloaded into
data/mh_assets/) into small binary files the browser fits to the morphed body.

Writes web/data/mannequin.json, web/data/mannequin.bin and web/data/garments/.
"""
import sys
import json
import numpy as np

from pathlib import Path
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
MH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "makehuman"
OUT = ROOT / "web" / "data"
N_BODY = 13380          # the body is the first 13,380 vertices of base.obj; the rest are helpers
DM_TO_CM = 10.0         # MakeHuman works in decimetres

# MakeHuman's own tape-measure vertex loops (plugins/0_modeling_a_measurement.py)
RULER = {
    "neck": [7514, 10358, 7631, 7496, 7488, 7489, 7474, 7475, 7531, 7537, 7543, 7549, 7555, 7561, 7743, 7722, 856, 1030, 1051, 850, 844, 838, 832, 826, 820, 756, 755, 770, 769, 777, 929, 3690, 804, 800, 808, 801, 799, 803, 7513, 7515, 7521, 7514],
    "upperarm": [8383, 8393, 8392, 8391, 8390, 8394, 8395, 8399, 10455, 10516, 8396, 8397, 8398, 8388, 8387, 8386, 10431, 8385, 8384, 8389, 8383],
    "bust": [8439, 8455, 8462, 8446, 8478, 8494, 8557, 8510, 8526, 8542, 10720, 10601, 10603, 10602, 10612, 10611, 10610, 10613, 10604, 10605, 10606, 3942, 3941, 3940, 3950, 3947, 3948, 3949, 3938, 3939, 3937, 4065, 1870, 1854, 1838, 1885, 1822, 1806, 1774, 1790, 1783, 1767, 1799, 8471],
    "waist": [4121, 10760, 10757, 10777, 10776, 10779, 10780, 10778, 10781, 10771, 10773, 10772, 10775, 10774, 10814, 10834, 10816, 10817, 10818, 10819, 10820, 10821, 4181, 4180, 4179, 4178, 4177, 4176, 4175, 4196, 4173, 4131, 4132, 4129, 4130, 4128, 4138, 4135, 4137, 4136, 4133, 4134, 4108, 4113, 4118, 4121],
    "hips": [4341, 10968, 10969, 10971, 10970, 10967, 10928, 10927, 10925, 10926, 10923, 10924, 10868, 10875, 10861, 10862, 4228, 4227, 4226, 4242, 4234, 4294, 4293, 4296, 4295, 4297, 4298, 4342, 4345, 4346, 4344, 4343, 4361, 4341],
    "thigh": [11071, 11080, 11081, 11086, 11076, 11077, 11074, 11075, 11072, 11073, 11069, 11070, 11087, 11085, 11084, 12994, 11083, 11082, 11079, 11071],
}
ACROMION, ELBOW, WRIST = 8274, 10037, 10548  # ends of MakeHuman's shoulder and arm rulers (left side)

# Which bones make up each body part, for cutting garments
PARTS = {
    "torso": ("spine", "pelvis", "breast", "clavicle", "root", "shoulder"),
    "neck": ("neck",),
    "upperarm": ("upperarm",),
    "lowerarm": ("lowerarm",),
    "hand": ("wrist", "finger", "metacarpal"),
    "upperleg": ("upperleg",),
    "lowerleg": ("lowerleg",),
    "foot": ("foot", "toe"),
}
PART_IDS = {p: i for i, p in enumerate(["head", *PARTS])}


def load_obj():
    """All base-mesh vertices (the body plus MakeHuman's helper geometry, which clothes
    bind to) and the body's faces."""
    verts, faces, group = [], [], None
    for line in open(MH / "3dobjs" / "base.obj"):
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("g "):
            group = line.split()[1]
        elif line.startswith("f ") and group == "body":
            faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return np.array(verts), np.array(faces)


N_ALL = 19158


def target(rel):
    d = np.zeros((N_ALL, 3))
    for line in open(MH / "targets" / rel):
        if line[0] in "#\n":
            continue
        i, x, y, z = line.split()
        d[int(i)] = float(x), float(y), float(z)
    return d


def frame_base(base, g):
    """A young adult of one sex, mixing MakeHuman's three ethnic targets equally."""
    shape = base.copy()
    for race in ("african", "asian", "caucasian"):
        shape += target(f"macrodetails/{race}-{g}-young.target") / 3
    shape += target(f"macrodetails/universal-{g}-young-averagemuscle-averageweight.target")
    shape += 0.5 * target(f"macrodetails/proportions/{g}-young-averagemuscle-averageweight-idealproportions.target")
    return shape


def neighbours(faces, n):
    nb = [set() for _ in range(n)]
    for f in faces:
        for a, b in zip(f, np.roll(f, -1)):
            nb[a].add(b); nb[b].add(a)
    return [np.array(sorted(x)) for x in nb]


def flatten_operator(P, core, ring, blend):
    """A linear map that replaces the forward (z) coordinate of the core vertices with a
    smooth quadratic surface fitted to the ring around them. Being linear, the same map
    can be applied to the base shape and to every morph, so detail never comes back."""
    basis = lambda q: np.column_stack([np.ones(len(q)), q[:, 0], q[:, 1], q[:, 0] ** 2, q[:, 0] * q[:, 1], q[:, 1] ** 2])
    return np.where(core)[0], np.where(ring)[0], basis(P[core]) @ np.linalg.pinv(basis(P[ring])), blend[core]


def modest_operators(P, part):
    """Areas a display mannequin leaves smooth: the nipples and the groin."""
    weights = json.load(open(MH / "rigs" / "default_weights.mhw"))["weights"]
    ops = []
    for side in ("L", "R"):
        ids = np.array([i for i, w in weights[f"breast.{side}"] if i < len(P) and w > 0.3])
        tip = P[ids[np.argmax(P[ids, 2])]]
        d = np.linalg.norm((P - tip)[:, :2], axis=1)
        front = P[:, 2] > tip[2] - 0.6
        blend = np.clip((0.5 - d) / 0.3, 0, 1) ** 2 * (3 - 2 * np.clip((0.5 - d) / 0.3, 0, 1))
        ops.append(flatten_operator(P, front & (d < 0.5), front & (d >= 0.5) & (d < 0.75), blend))
    torso = part == PART_IDS["torso"]
    crotch = P[torso & (np.abs(P[:, 0]) < 0.25), 1].min()
    c = np.array([0, crotch + 0.45])
    d = np.linalg.norm((P[:, :2] - c) * [1, 1.2], axis=1)
    # front-facing surface only; the underside between the legs is left alone
    front = (P[:, 2] > 0.35) & (P[:, 1] > crotch + 0.05)
    # fade out toward the edges of the area, including its lower and back edges
    blend = np.clip((0.75 - d) / 0.35, 0, 1) * np.clip((P[:, 1] - crotch - 0.05) / 0.35, 0, 1) * np.clip((P[:, 2] - 0.35) / 0.3, 0, 1)
    ops.append(flatten_operator(P, front & (d < 0.75), front & (d >= 0.75) & (d < 1.1), blend))
    return ops


def apply_ops(X, ops):
    X = X.copy()
    for core, ring, M, b in ops:
        X[core, 2] = (1 - b) * X[core, 2] + b * (M @ X[ring, 2])
    return X


def morphs(g):
    """Each morph is one signed direction: +1 is the 'more' target, -1 the 'less' one."""
    u = lambda m, w: target(f"macrodetails/universal-{g}-young-{m}-{w}.target")
    h = lambda end: target(f"macrodetails/height/{g}-young-averagemuscle-averageweight-{end}height.target")
    meas = lambda name: (target(f"measure/measure-{name}-incr.target") - target(f"measure/measure-{name}-decr.target")) / 2
    return {
        "weight": (u("averagemuscle", "maxweight") - u("averagemuscle", "minweight")) / 2,
        "muscle": (u("maxmuscle", "averageweight") - u("minmuscle", "averageweight")) / 2,
        "height": (h("max") - h("min")) / 2,
        "bust": meas("bust-circ"),
        "waist": meas("waist-circ"),
        "hips": meas("hips-circ"),
        "thigh": meas("thigh-circ"),
        "upperarm": meas("upperarm-circ"),
        "neck": meas("neck-circ"),
        "shoulders": meas("shoulder-dist"),
        "upperleg": meas("upperleg-height"),
        "lowerleg": meas("lowerleg-height"),
        "upperarm_len": meas("upperarm-length"),
        "lowerarm_len": meas("lowerarm-length"),
        "belly": (target("stomach/stomach-pregnant-incr.target") - target("stomach/stomach-pregnant-decr.target")) / 2,
    }


def parts_of(n):
    weights = json.load(open(MH / "rigs" / "default_weights.mhw"))["weights"]
    best = np.zeros(n)
    part = np.zeros(n, dtype=np.uint8)  # 0 = head
    for bone, pairs in weights.items():
        name = next((p for p, prefixes in PARTS.items() if bone.startswith(prefixes)), None)
        for i, w in pairs:
            if i < n and w > best[i]:
                best[i] = w
                part[i] = PART_IDS[name] if name else 0
    return part


def hull_perimeter(pts2d):
    if len(pts2d) < 3:
        return 0.0
    h = ConvexHull(pts2d)
    p = pts2d[h.vertices]
    return float(np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).sum())


def measure(P, part):
    """Body measurements in cm, defined to match ANSUR II as closely as a mesh allows."""
    floor = P[:, 1].min()
    torso = part == PART_IDS["torso"]
    left = P[:, 0] > 0

    def girth(ids, y, band=0.12):
        sel = ids & (np.abs(P[:, 1] - y) < band)
        return hull_perimeter(P[sel][:, [0, 2]]) * DM_TO_CM

    def loop(name):
        idx = RULER[name]
        return float(np.linalg.norm(np.diff(P[idx], axis=0), axis=1).sum()) * DM_TO_CM

    y_of = lambda name: P[RULER[name], 1].mean()
    upper_arm = (part == PART_IDS["upperarm"]) & left
    top_arm = upper_arm & (P[:, 1] > P[upper_arm, 1].max() - 1.0)
    crotch = P[torso & (np.abs(P[:, 0]) < 0.25), 1].min()
    return {
        "stature": (P[:, 1].max() - floor) * DM_TO_CM,
        "Chest": girth(torso, y_of("bust")),
        "Waist": girth(torso, y_of("waist")),
        "Hips": girth(torso | (part == PART_IDS["upperleg"]), y_of("hips")),
        "Thigh": girth((part == PART_IDS["upperleg"]) & left, y_of("thigh")),
        "Upper arm": loop("upperarm"),
        "Neck": loop("neck"),
        "Shoulder width": 2 * P[top_arm, 0].max() * DM_TO_CM,
        "Inside leg": (crotch - floor) * DM_TO_CM,
        "Arm length": (np.linalg.norm(P[ACROMION] - P[ELBOW]) + np.linalg.norm(P[ELBOW] - P[WRIST])) * DM_TO_CM,
        "Shoulder height": (P[ACROMION, 1] - floor) * DM_TO_CM,
        "Waist height": (y_of("waist") - floor) * DM_TO_CM,
    }


# ---------- pose: arms closer to the body ----------
ARM_DROP = np.radians(28)    # MakeHuman's rest pose holds the arms out in an A; bring them in
ARM_CHAIN = ("upperarm", "lowerarm", "wrist", "finger", "metacarpal")


def skin_weights(P):
    """Bone weights for every vertex. The helpers have none in MakeHuman's file, so they
    borrow the weights of the nearest body vertex."""
    from scipy.spatial import cKDTree
    weights = json.load(open(MH / "rigs" / "default_weights.mhw"))["weights"]
    W = {}
    for bone, pairs in weights.items():
        col = np.zeros(N_ALL)
        for i, w in pairs:
            if i < N_ALL:
                col[i] = w
        W[bone] = col
    _, near = cKDTree(P[:N_BODY]).query(P[N_BODY:])
    for col in W.values():
        col[N_BODY:] = col[near]
    total = sum(W.values())
    total[total == 0] = 1
    return {b: c / total for b, c in W.items()}


def joint(P, name):
    skel = json.load(open(MH / "rigs" / "default.mhskel"))
    return P[skel["joints"][name]].mean(0)


def pose_transform(P, W):
    """Per-vertex linear blend skinning of a rotation that lowers each arm about its
    shoulder joint. Returns (M, t) with posed = M @ p + t; since the joints are fixed,
    the same M applies to morph deltas."""
    M = np.tile(np.eye(3), (N_ALL, 1, 1))
    t = np.zeros((N_ALL, 3))
    for side, sign in (("L", -1), ("R", 1)):
        j = joint(P, f"upperarm01.{side}____head")
        for amount, bones in ((1.0, [b for b in W if b.startswith(ARM_CHAIN) and b.endswith(side)]),
                              (0.45, [b for b in W if b.startswith("shoulder") and b.endswith(side)])):
            a = sign * ARM_DROP * amount
            R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            w = sum(W[b] for b in bones)
            # blend toward R by the weight: M = I + w (R - I), t = w (j - R j)
            M += w[:, None, None] * (R - np.eye(3))
            t += w[:, None] * (j - R @ j)
    return M, t


def apply_pose(X, M, t=None):
    out = np.einsum("nij,nj->ni", M, X)
    return out + t if t is not None else out


# ---------- clothes: MakeHuman .mhclo assets ----------
ASSETS = ROOT / "data" / "mh_assets" / "ex"
GARMENTS = {
    # name in the app: MakeHuman asset folder
    "tee_f": "joepal_crude_t-shirt_female",
    "tee_m": "elvs_crude_t-shirt_male",
    "tank": "toigo_keyhole_tank_top",
    "longtop": "janexx_old_female_sweater",
    "polo": "namuhekam_male_polo_shirt",
    "blouse": "punkduck_lace_up_blouse",
    "shirt": "elvs_male_shirt_untucked_bd1",
    "sweater": "mindfront_knitted_sweater_01",
    "sweater_m": "toigo_fisherman_sweater",
    "cardigan": "mindfront_cardigan_long_open_front",
    "trousers_f": "mindfront_female_trousers_1",
    "skinny": "punkduck_female_tight_jeans",
    "wide": "elvs_gored_elephant_pants",
    "trousers_m": "elvs_male_trouser",
    "jeans_m": "punkduck_male_classic_jeans",
    "shorts": "cortu_jeans_shorts",  # CC0 (Cortu), listed in the pants01 asset pack
    "mini": "punkduck_black_mini_skirt",
    "pencil": "elvs_pencil_skirt",
    "midi": "elvs_gored_midi_skirt",
    "maxi": "toigo_long_full_skirt",
    "shift": "toigo_shift_dress",
    "flapper": "aethelraed_flapper_dress",
    "halter_midi": "toigo_halter_dress_midi",
}


def read_mhclo(folder):
    d = next(ASSETS.glob(f"*/clothes/{folder}"))
    clo = next(d.glob("*.mhclo"))
    info = {"refs": [], "weights": [], "offsets": [], "scale": [None, None, None], "delete": [], "license": "", "author": ""}
    mode = None
    obj_file = None
    for line in open(clo, encoding="utf-8", errors="replace"):
        w = line.split()
        if not w:
            continue
        if line.startswith("#"):
            low = line.lower()
            if "license" in low:
                info["license"] = line.split("license", 1)[-1].strip(" :\n")
            if "author" in low:
                info["author"] = line.split("author", 1)[-1].strip(" :\n")
            continue
        key = w[0]
        if key == "verts":
            mode = "verts"; continue
        if key == "delete_verts":
            mode = "delete"; continue
        if key in ("weights", "end"):
            mode = None; continue
        if mode == "verts":
            if len(w) == 1:
                info["refs"].append([int(w[0])] * 3); info["weights"].append([1, 0, 0]); info["offsets"].append([0, 0, 0])
            else:
                info["refs"].append([int(x) for x in w[:3]])
                info["weights"].append([float(x) for x in w[3:6]])
                info["offsets"].append([float(x) for x in w[6:9]] if len(w) > 6 else [0, 0, 0])
            continue
        if mode == "delete":
            seq, prev = False, None
            for tok in w:
                if tok == "-":
                    seq = True
                else:
                    v = int(tok)
                    if seq:
                        info["delete"].extend(range(prev, v + 1)); seq = False
                    else:
                        info["delete"].append(v)
                    prev = v
            continue
        if key == "obj_file":
            obj_file = d / w[1]
        elif key in ("x_scale", "y_scale", "z_scale"):
            n = "xyz".index(key[0])
            if info["scale"][n] is None:
                info["scale"][n] = [int(w[1]), int(w[2]), 0.0, float(w[3])]       # |a-b| / den
        elif key in ("shear_x", "shear_y", "shear_z", "l_shear_x", "l_shear_y", "l_shear_z"):
            n = "xyz".index(key[-1])
            if info["scale"][n] is None:
                info["scale"][n] = [int(w[1]), int(w[2]), float(w[3]), float(w[4])]  # (b-a) / (s2-s1)
    verts, faces = [], []
    for line in open(obj_file):
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            f = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            faces.extend([[f[0], f[i], f[i + 1]] for i in range(1, len(f) - 1)])
    info["faces"] = np.array(faces)
    info["n"] = len(verts)
    return info


def fit_garment(info, P):
    """MakeHuman's proxy fitting: each garment vertex is a weighted point on a body
    triangle plus an offset scaled to the body's size."""
    R, Wt, O = np.array(info["refs"]), np.array(info["weights"]), np.array(info["offsets"])
    S = np.ones(3)
    for n, sc in enumerate(info["scale"]):
        if sc is None:
            continue
        a, b, s1, s2 = sc
        S[n] = abs(P[a, n] - P[b, n]) / s2 if s1 == 0.0 else (P[b, n] - P[a, n]) / (s2 - s1)
    return (P[R] * Wt[..., None]).sum(1) + O * S


def vertex_normals(P, tris):
    fn = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    vn = np.zeros_like(P)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


def drop_small_parts(gi, share=0.03):
    """Remove small loose pieces (zip pulls, drawstrings, buttons) that render as shards
    once the colour is flat."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    f = gi["faces"]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(gi["n"], gi["n"]))
    _, lab = connected_components(g, directed=False)
    size = np.bincount(lab[f[:, 0]], minlength=lab.max() + 1)
    keep = size[lab[f[:, 0]]] >= share * len(f)
    gi["faces"] = f[keep]
    return int((~keep).sum())


def orient_faces(gi, P, body_normals, mode=None):
    """Many assets mix face windings, which makes smooth shading go dark in patches.
    Flip each face so its normal points away from the body underneath it."""
    G = fit_garment(gi, P)
    f = gi["faces"]
    fn = np.cross(G[f[:, 1]] - G[f[:, 0]], G[f[:, 2]] - G[f[:, 0]])
    R, Wt = np.array(gi["refs"]), np.array(gi["weights"])
    vref = (body_normals[R] * Wt[..., None]).sum(1)          # body normal under each garment vertex
    out = vref[f].sum(1)
    # below the hips, loose fabric (skirts, dresses, wide legs) hangs away from the body,
    # where the body normal underneath says little; use the direction out from the
    # body's axis (for skirts) or out from each leg's axis (for wide trousers)
    c = G[f].mean(1)
    hips = P[RULER["hips"], 1].mean()
    low = c[:, 1] < hips
    cz = P[RULER["hips"], 2].mean()
    if mode == "skirt":
        cx = np.zeros(len(c))
    elif mode == "legs":
        cx = np.sign(c[:, 0]) * np.abs(P[RULER["thigh"], 0]).mean()
    else:
        low[:] = False
        cx = 0
    radial = np.column_stack([c[:, 0] - cx, np.zeros(len(c)), c[:, 2] - cz])
    out[low] = radial[low]
    flip = (fn * out).sum(1) < 0
    f[flip] = f[flip][:, [0, 2, 1]]
    return int(flip.sum())


def main():
    allv, faces = load_obj()
    base = allv
    tris = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]).astype(np.uint16)
    part = parts_of(N_BODY)
    garments = {k: read_mhclo(v) for k, v in GARMENTS.items()}
    n_keep = max(N_BODY, 1 + max(np.max(g["refs"]) for g in garments.values()),
                 1 + max(max(sc[0], sc[1]) for g in garments.values() for sc in g["scale"] if sc))
    blobs, manifest = [], {"vertices": int(n_keep), "body_vertices": N_BODY, "frames": {}}
    offset = 0

    def add(arr, dtype, out=None):
        nonlocal offset
        b = np.ascontiguousarray(arr, dtype=dtype).tobytes()
        start = offset
        blobs.append(b)
        offset += len(b)
        pad = (-offset) % 4
        if pad:
            blobs.append(b"\0" * pad)
            offset += pad
        return {"offset": start, "length": int(np.asarray(arr).size), "type": np.dtype(dtype).name}

    manifest["index"] = add(tris.ravel(), np.uint16)
    # legs and hips, which skirts and dresses hide (they'd poke through the fabric otherwise)
    lower = np.isin(part, [PART_IDS["upperleg"], PART_IDS["lowerleg"]])
    torso = part == PART_IDS["torso"]
    hips_y = base[RULER["waist"], 1].mean()
    lower |= torso & (base[:N_BODY, 1] < hips_y)
    manifest["lower"] = add(lower.astype(np.uint8), np.uint8)
    # body normals for the helpers too: borrow from the nearest body vertex
    from scipy.spatial import cKDTree
    bn = np.zeros_like(base)
    bn[:N_BODY] = vertex_normals(base[:N_BODY], tris.astype(int))
    _, near = cKDTree(base[:N_BODY]).query(base[N_BODY:])
    bn[N_BODY:] = bn[near]
    for key, gi in garments.items():
        dropped = drop_small_parts(gi)
        if dropped:
            print(f"  {key}: dropped {dropped:,} faces in small loose parts")
        mode = "skirt" if key in ("mini", "pencil", "midi", "maxi", "shift", "flapper", "halter_midi", "cardigan") else "legs" if key == "wide" else None
        flipped = orient_faces(gi, base, bn, mode)
        if flipped:
            print(f"  {key}: flipped {flipped:,} of {len(gi['faces']):,} faces")
    for frame, g in [("Women", "female"), ("Men", "male")]:
        raw = frame_base(base, g)
        ops = modest_operators(raw[:N_BODY], part)
        rest = raw.copy()
        rest[:N_BODY] = apply_ops(raw[:N_BODY], ops)
        D = {}
        from scipy.spatial import cKDTree
        _, near = cKDTree(raw[:N_BODY]).query(raw[N_BODY:])
        for k, d in morphs(g).items():
            # the tape-measure targets don't move the helper geometry clothes bind to, so
            # the helpers borrow the movement of the nearest body vertex
            if np.abs(d[N_BODY:]).max() < 1e-6:
                d = d.copy()
                d[N_BODY:] = d[near]
            moved = raw + d
            moved[:N_BODY] = apply_ops(moved[:N_BODY], ops)
            D[k] = moved - rest
        names = list(D)
        # measurements are taken in the rest pose, the way the survey measured people
        m0 = measure(rest[:N_BODY], part)
        J = {k: {} for k in m0}
        for name, d in D.items():
            m1 = measure(rest[:N_BODY] + d[:N_BODY], part)
            for k in m0:
                J[k][name] = round(m1[k] - m0[k], 4)
        # then the arms are lowered for display
        W = skin_weights(rest)
        M, t = pose_transform(rest, W)
        P0 = apply_pose(rest, M, t)[:n_keep]
        deltas = np.stack([apply_pose(D[n], M)[:n_keep] for n in names])
        scale = 2.5e-4
        assert np.abs(deltas).max() / scale < 32767
        manifest["frames"][frame] = {
            "position": add(P0.ravel(), np.float32),
            "morphs": names,
            "deltas": add(np.round(deltas / scale).ravel(), np.int16),
            "delta_scale": scale,
            "m0": {k: round(v, 3) for k, v in m0.items()},
            "J": J,
        }
        print(f"{frame}: " + ", ".join(f"{k} {v:.1f}" for k, v in m0.items()))
    (OUT / "mannequin.bin").write_bytes(b"".join(blobs))
    (OUT / "mannequin.json").write_text(json.dumps(manifest, separators=(",", ":")))
    print(f"mannequin.bin:       {offset / 1e6:.1f} MB ({n_keep:,} vertices)")

    # each garment is its own small file, fetched the first time it's worn
    gdir = OUT / "garments"
    gdir.mkdir(exist_ok=True)
    gman = {}
    for key, gi in garments.items():
        refs = np.array(gi["refs"], np.uint16)
        # 4-byte types first, so every array starts on an aligned offset
        idx = gi["faces"].astype(np.uint16 if gi["n"] < 65536 else np.uint32)
        parts = [np.array(gi["weights"], np.float32).ravel().tobytes(),
                 np.array(gi["offsets"], np.float32).ravel().tobytes(),
                 idx.ravel().tobytes(), refs.ravel().tobytes()]
        dele = np.array(sorted(set(v for v in gi["delete"] if v < N_BODY)), np.uint16)
        parts.append(dele.tobytes())
        (gdir / f"{key}.bin").write_bytes(b"".join(parts))
        gman[key] = {"n": gi["n"], "faces": int(idx.size), "delete": int(dele.size),
                     "scale": gi["scale"], "asset": GARMENTS[key], "author": gi["author"], "license": gi["license"]}
    (gdir / "index.json").write_text(json.dumps(gman, indent=1))
    total = sum((gdir / f"{k}.bin").stat().st_size for k in gman)
    print(f"Garments:            {len(gman)} ({total / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
