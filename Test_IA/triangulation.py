"""Triangulation d'un drone vu par 3 caméras (méthode des rayons + contrôle par la taille des boîtes).

Repère sol : x = est, y = nord, z = haut (mètres). Angles : yaw = cap (0 = est, 90° = nord, sens trigo), pitch = inclinaison vers le haut.
"""
import csv

import numpy as np

# ---------- À RÉGLER / MESURER ----------
W_IMG, H_IMG = 640, 480
HFOV_DEG = 65.0            # champ de vision horizontal : à calibrer
TAILLE_DRONE = 0.35        # m, plus grande dimension du drone (pour le contrôle par la taille)

CAMS = {                   # position (x, y, hauteur), cap et inclinaison de chaque caméra : À MESURER
    "cam1": dict(pos=np.array([0.0, 0.0, 1.5]),   yaw=np.radians(38),  pitch=np.radians(10)),
    "cam2": dict(pos=np.array([25.0, 15.0, 1.5]),  yaw=np.radians(270), pitch=np.radians(45)),
    "cam3": dict(pos=np.array([6.0, 45.0, 1.5]), yaw=np.radians(170), pitch=np.radians(20)),
}

SYNC_MAX = 0.06            # s : écart max entre les 3 images utilisées (à 25 fps, une image = 40 ms)
ECART_MAX = 2.0            # m : si un rayon passe à plus de 2 m du point trouvé, on rejette
# -----------------------------------------

F_PX = (W_IMG / 2) / np.tan(np.radians(HFOV_DEG) / 2)
COLONNES = ["t", "x", "y", "z", "ecart_max", "x_taille", "y_taille", "z_taille", "desaccord"]


def rayon(cam, cx, cy):
    """Direction (vecteur unitaire, repère sol) du pixel (cx, cy), et norme brute (en pixels)."""
    y, p = cam["yaw"], cam["pitch"]
    avant = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)])
    droite = np.array([np.sin(y), -np.cos(y), 0.0])
    haut = np.cross(droite, avant)
    v = F_PX * avant + (cx - W_IMG / 2) * droite + (H_IMG / 2 - cy) * haut
    n = np.linalg.norm(v)
    return v / n, n


def point_proche_des_rayons(origines, dirs):
    """Point minimisant la somme des carrés des distances aux rayons (moindres carrés)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for p, d in zip(origines, dirs):
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ p
    pt = np.linalg.solve(A, b)
    ecarts = [float(np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (pt - p))) for p, d in zip(origines, dirs)]
    return pt, ecarts


def localiser(dets):
    """dets = {"cam1": (cx, cy, w, h), ...} en pixels. Renvoie un dict, ou None si la mesure est incohérente."""
    O, D, pts_taille = [], [], []
    for nom, (cx, cy, w, h) in dets.items():
        cam = CAMS[nom]
        d, n = rayon(cam, cx, cy)
        O.append(cam["pos"])
        D.append(d)
        dist = TAILLE_DRONE * n / max(w, h, 1)
        pts_taille.append(cam["pos"] + dist * d)
    pt, ecarts = point_proche_des_rayons(O, D)

    if any(float(d @ (pt - o)) <= 0 for o, d in zip(O, D)):     # point derrière une caméra
        return None
    if pt[2] < -0.5 or max(ecarts) > ECART_MAX:                   # sous le sol ou rayons qui ne se croisent pas
        return None
    pt_taille = np.mean(pts_taille, axis=0)
    return {"position": pt, "ecart_max": max(ecarts), "position_taille": pt_taille,
            "desaccord": float(np.linalg.norm(pt - pt_taille))}


class Trianguleur:
    """S'active uniquement quand TOUTES les caméras ont une détection récente (écart < SYNC_MAX)."""

    def __init__(self, noms):
        self.noms = list(noms)
        self.derniere = {n: None for n in self.noms}      # (t, cx, cy, w, h)
        self.points = []                                  # lignes pour le CSV
        self.n_rejets = 0

    def update(self, nom, t, dets):
        """dets : liste de (cx, cy, w, h, conf) pour l'image de la caméra `nom`, prise à l'instant t."""
        if not dets:
            return None
        d = max(dets, key=lambda d: d[2] * d[3])          # plus grande boîte = drone le plus proche
        self.derniere[nom] = (t, d[0], d[1], d[2], d[3])

        vus = [self.derniere[n] for n in self.noms]
        if any(v is None for v in vus):
            return None
        ts = [v[0] for v in vus]
        if max(ts) - min(ts) > SYNC_MAX:
            return None                                   # images pas assez synchrones : on attend la suivante

        res = localiser({n: v[1:] for n, v in zip(self.noms, vus)})
        self.derniere = {n: None for n in self.noms}      # on consomme ces images
        if res is None:
            self.n_rejets += 1
            return None
        t_moy = float(np.mean(ts))
        p, q = res["position"], res["position_taille"]
        self.points.append([t_moy, *p, res["ecart_max"], *q, res["desaccord"]])
        return res

    def sauver(self, chemin):
        if not self.points:
            print("Triangulation : aucun point (les 3 caméras n'ont jamais vu le drone ensemble).")
            return
        with open(chemin, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLONNES)
            w.writerows(self.points)
        print(f"Triangulation : {len(self.points)} points ({self.n_rejets} rejetés) -> {chemin}")
