"""MultiVisio RADAR : VEILLE (vert) -> DETECTION (orange) -> TRACKING (rouge).

Comme un radar, en trois phases :

VEILLE (vert)      On surveille toute l'image :
                   - recherche de MOUVEMENT sur toute l'image (quelques millisecondes) :
                     un drone de quelques pixels qui bouge est repéré, même très loin ;
                   - une image sur deux, YOLO regarde l'image entière (drones proches) ;
                   - l'autre image sur deux, YOLO regarde UNE tuile, à tour de rôle :
                     toute l'image est balayée en une seconde environ (drone immobile).
DETECTION (orange) Quelque chose a bougé (ou YOLO a vu quelque chose) : ZOOM immédiat
                   sur cette perturbation, et seulement elle, pour la classer au plus
                   vite : drone ou pas ?
                   - 3 images de suite à 0.8 ou plus : c'est un drone -> TRACKING ;
                   - pas confirmé en 1 s : ce n'est pas un drone (oiseau, branche...).
                     Sa zone est ignorée pendant 5 s et on retourne en veille.
TRACKING (rouge)   Une petite zone de 320 px suit le drone, en pleine résolution.
                   Drone introuvable pendant 2 s : retour en veille.

LA CAMÉRA DOIT ÊTRE FIXE (trépied, ou posée) : si elle bouge, toute l'image « bouge ».

Ce script utilise detect_tuiles.py (gestion des caméras) : les deux fichiers et le
modèle yolo26n_dut.pt doivent être dans le même dossier (Test_IA).

Lancer :
    python detect_radar.py --camera 2 --action4 0      # DJI Action 4
    python detect_radar.py                             # webcam du PC
    python detect_radar.py --camera 3 --esp32 192.168.1.42
    python detect_radar.py --video drone.mp4           # tester sur une vidéo, sans drone

À la souris : les boutons en haut. Au clavier :
    1 / 2 / 3 = caméra (sur AZERTY, & é " marchent aussi)
    g = afficher les zones (mouvement, tuile balayée, zones analysées)
    r = remise à zéro (retour en veille, oublie les zones ignorées)
    d = diagnostic : enregistre dans le dossier « diagnostic » ce que voit l'IA (zones, boîtes,
        confiances) pendant la détection et le tracking ; appuyer de nouveau pour arrêter
    h = panneau     p = capture d'écran     q = quitter
"""

import argparse
import os
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO

from detect_tuiles import CAMERAS, HAUTEUR_BARRE, IMGSZ, LARGEUR_FENETRE, Lecteur, decouper, texte, vers_source

# ================================================================ RÉGLAGES

MODELE = "yolo26n_dut.pt"

# --- Mouvement
ECHELLE_MOUVEMENT = 0.5   # le mouvement est cherché sur l'image réduite de moitié (2 fois plus rapide)
SEUIL_MOUVEMENT = 20      # écart de luminosité (0 à 255) pour dire qu'un pixel a bougé
AIRE_MIN = 2              # tache de mouvement plus petite (en pixels de l'image réduite) : bruit, ignorée
REGROUPEMENT = 9          # les taches à moins de 9 px (image réduite) sont fusionnées : une main ou un
                          # drone proche donnent plein de morceaux (bords, hélices), regroupés en un seul
DECALAGE_MAX = 1.0        # si la majorité de l'image s'est décalée de plus de 1 px, c'est la caméra qui a
                          # bougé (pas un objet) : l'image est ignorée. Une main ne décale pas le décor
PART_LUMIERE = 0.3        # plus de 30 % de l'image change d'un coup : la lumière a changé, image ignorée
IMAGES_CALME = 3          # après une image instable, on attend 3 images calmes avant de se fier au mouvement
MARGE_BORD = 4            # bande ignorée sur les bords (pixels de l'image réduite) : quand la caméra bouge,
                          # du nouveau décor y apparaît et ressemble à du mouvement
PERSISTANCE = 40          # une tache ne compte que si quelque chose bougeait déjà à moins de 40 px
                          # à l'image d'avant (élimine le bruit qui clignote au hasard)

# --- Veille
SEUIL_VEILLE = 0.5        # YOLO en veille : à partir de cette confiance, on passe en détection
TUILE_BALAYAGE = 640      # taille des tuiles balayées à tour de rôle

# --- Détection
MAX_CANDIDATS = 3         # nombre de perturbations examinées en même temps
SEUIL_LOCK = 0.6          # confiance pour compter une image de confirmation (0.8 était trop strict :
                          # un drone en mouvement, un peu flou, n'y arrivait jamais)
IMAGES_LOCK = 3           # images à SEUIL_LOCK ou plus...
FENETRE_LOCK = 4          # ...parmi les 4 dernières, pour passer en tracking (une image ratée, par exemple
                          # floue, ne remet plus tout à zéro)
DOSSIER_DIAGNOSTIC = "diagnostic"   # touche D : on y enregistre ce que voit l'IA pendant la détection
MAX_DIAGNOSTIC = 300      # nombre maximal d'images enregistrées par enregistrement
DELAI_CLASSEMENT = 1.0    # secondes : pas confirmé dans ce délai -> ce n'est pas un drone
DUREE_IGNORE = 5.0        # secondes pendant lesquelles un objet « pas un drone » est ignoré : sa zone,
                          # et l'objet lui-même s'il continue de bouger (oiseau qui poursuit son vol)
ECHELLE_ZOOM = [1, 2, 3]  # ANALYSE PRÉLIMINAIRE puis zoom : tant que YOLO n'a pas encore vu l'objet, on
                          # regarde d'abord LARGE (zone de 640 px, sans zoom : un drone entier y tient),
                          # puis zoom x2 (zone de 320 px), puis x3 (213 px) pour un drone minuscule,
                          # puis de nouveau large... Dès que YOLO voit l'objet, on connaît sa VRAIE
                          # taille et le zoom est réglé sur elle
MARGE_ZONE = 4            # objet vu par YOLO : la zone fait au moins 4 fois sa taille (il y tient en entier)
TAILLE_VISEE = 24         # objet vu par YOLO : zoom pour qu'il fasse au moins ~24 px pour YOLO
                          # (aussi en tracking, pour ne pas perdre un drone minuscule)
ZOOM_MAX = 3              # ...sans agrandir plus de 3 fois
CONF_DETECTION = 0.25     # YOLO en détection garde tout à partir de là, pour suivre l'objet

# --- Tracking
SEUIL_SUIVI = 0.4         # on sait où regarder : on accepte une détection moins sûre
DELAI_PERTE = 2.0         # secondes sans voir le drone avant de revenir en veille
FENETRE_SUIVI = 320       # côté minimal de la zone de tracking
MARGE_DRONE = 4           # la zone fait au moins 4 fois la taille du drone
AGRANDISSEMENT = 1.3      # drone pas vu : la zone grandit de 30 % à chaque image pour le retrouver
PORTEE_SUIVI = 3          # une détection ne compte que si elle est à moins de 3 tailles de drone
PORTEE_MIN = 40           # (et au moins 40 px) de la position prévue...
RAPPORT_TAILLE = 2.5      # ...et de taille comparable (au plus 2,5 fois plus grande ou plus petite)

VERT, ORANGE, ROUGE, GRIS = (0, 200, 0), (0, 140, 255), (0, 0, 255), (170, 170, 170)
COULEURS = {"veille": VERT, "detection": ORANGE, "tracking": ROUGE}
FENETRE = "MultiVisio - radar"
HAUTEUR_IMAGE_MAX = 720   # hauteur maximale de l'image à l'écran (sinon la fenêtre déborde de l'écran)


# ================================================================ OUTILS

def boites_de(resultat, dx=0, dy=0):
    """Boîtes YOLO en tableau numpy (x1, y1, x2, y2, confiance, classe), décalées de (dx, dy)."""
    b = resultat.boxes.data.cpu().numpy()[:, :6].copy()
    b[:, [0, 2]] += dx
    b[:, [1, 3]] += dy
    return b


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def fenetre_autour(cx, cy, cote, w, h):
    """Carré de 'cote' px centré sur (cx, cy), décalé pour rester dans l'image."""
    cw, ch = min(int(cote), w), min(int(cote), h)
    x1 = int(np.clip(cx - cw / 2, 0, w - cw))
    y1 = int(np.clip(cy - ch / 2, 0, h - ch))
    return x1, y1, x1 + cw, y1 + ch


def analyser_zone(model, image, zone, imgsz, conf):
    """Une passe de YOLO sur une zone de l'image. Si imgsz est plus grand que la zone,
    YOLO l'agrandit : c'est le zoom."""
    x1, y1, x2, y2 = zone
    r = model(np.ascontiguousarray(image[y1:y2, x1:x2]), imgsz=imgsz, conf=conf, verbose=False)[0]
    return boites_de(r, x1, y1)


def taille_yolo(cote, zoom=1.0):
    """imgsz pour une zone de 'cote' px agrandie 'zoom' fois : multiple de 32, entre 64 et 640."""
    return int(min(IMGSZ, max(64, np.ceil(cote * zoom / 32) * 32)))


# ================================================================ MOUVEMENT

class DetecteurMouvement:
    """Compare chaque image à la précédente et renvoie les taches de pixels qui ont bougé."""

    def __init__(self):
        self.oublier()

    def oublier(self):
        self.precedente = None
        self.centres_avant = []
        self.calme = 0          # images calmes restant à attendre après une image instable
        self.fenetre = None     # fenêtre de Hanning pour mesurer le décalage de l'image
        self.decalage = 0.0

    def camera_a_bouge(self, avant, apres):
        """La caméra a-t-elle bougé ? On découpe l'image en 6 x 4 cases et on mesure de combien
        chaque case s'est décalée (corrélation de phase). Si la caméra bouge, TOUTES les cases se
        décalent ensemble. Si une main passe, seules quelques cases bougent : la majorité (le
        décor) reste immobile. Les cases unies (ciel, mur) ne disent rien : elles sont sautées."""
        a = cv2.resize(avant, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
        b = cv2.resize(apres, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
        h, w = a.shape
        nx, ny = 6, 4
        cw, ch = w // nx, h // ny
        if self.fenetre is None or self.fenetre.shape != (ch, cw):
            self.fenetre = cv2.createHanningWindow((cw, ch), cv2.CV_32F)
        decalages = []
        for j in range(ny):
            for i in range(nx):
                ca = a[j * ch:(j + 1) * ch, i * cw:(i + 1) * cw]
                cb = b[j * ch:(j + 1) * ch, i * cw:(i + 1) * cw]
                if ca.std() < 4 or cb.std() < 4:
                    continue        # case unie : impossible de mesurer un décalage
                (dx, dy), reponse = cv2.phaseCorrelate(ca, cb, self.fenetre)
                if reponse > 0.1:
                    decalages.append((dx, dy))
        if len(decalages) < 4:
            self.decalage = 0.0     # pas assez de détails pour juger : on suppose la caméra immobile
            return False
        d = np.array(decalages) * 2 / ECHELLE_MOUVEMENT     # en pixels de l'image d'origine
        mediane = np.median(d, axis=0)                      # le décalage de la majorité des cases
        self.decalage = float(np.hypot(*mediane))
        accord = np.mean(np.hypot(*(d - mediane).T) < 1.5)  # part des cases d'accord avec elle
        return self.decalage > DECALAGE_MAX and accord >= 0.6

    def taches(self, image):
        """Renvoie (taches crédibles, part de l'image qui bouge, image instable ?).
        Une tache = (x1, y1, x2, y2) en pixels de l'image d'origine."""
        e = ECHELLE_MOUVEMENT
        petite = cv2.resize(image, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
        petite = cv2.GaussianBlur(cv2.cvtColor(petite, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        avant, self.precedente = self.precedente, petite
        if avant is None or avant.shape != petite.shape:
            return [], 0.0, False
        masque = (cv2.absdiff(petite, avant) > SEUIL_MOUVEMENT).astype(np.uint8)
        part = float(masque.mean())

        if part > PART_LUMIERE or (part > 0 and self.camera_a_bouge(avant, petite)):
            self.centres_avant = []
            self.calme = IMAGES_CALME
            return [], part, True
        if self.calme > 0:
            # La caméra vient de bouger : on attend qu'elle soit de nouveau stable
            self.calme -= 1
            self.centres_avant = []
            return [], part, True

        b = MARGE_BORD
        masque[:b], masque[-b:], masque[:, :b], masque[:, -b:] = 0, 0, 0, 0
        # Regroupe les morceaux proches d'un même objet, puis compte les vrais pixels de chaque objet
        regroupe = cv2.dilate(masque, np.ones((REGROUPEMENT, REGROUPEMENT), np.uint8))
        n, etiquettes, stats, _ = cv2.connectedComponentsWithStats(regroupe, connectivity=8)
        aires = np.bincount(etiquettes[masque > 0], minlength=n)
        r = REGROUPEMENT // 2     # on retire l'épaisseur ajoutée par le regroupement
        brutes = [((x + r) / e, (y + r) / e, (x + bw - r) / e, (y + bh - r) / e)
                  for i, (x, y, bw, bh, _) in enumerate(stats) if i > 0 and aires[i] >= AIRE_MIN]
        centres = [centre(t) for t in brutes]
        # On ne garde que les taches qui ont une voisine à l'image précédente : un objet qui
        # se déplace bouge deux fois de suite au même endroit, le bruit non
        credibles = [t for t, (cx, cy) in zip(brutes, centres)
                     if any(np.hypot(cx - px, cy - py) <= PERSISTANCE + max(t[2] - t[0], t[3] - t[1])
                            for px, py in self.centres_avant)]
        self.centres_avant = centres
        return credibles, part, False


class Rejets:
    """Objets déjà jugés « pas un drone » qui continuent de bouger (oiseau, personne...).
    On les suit avec le mouvement seul (sans YOLO, donc gratuitement) pendant DUREE_IGNORE,
    pour ne pas les réexaminer à chaque fois qu'ils sortent de leur zone ignorée."""

    def __init__(self):
        self.objets = []    # (cible, heure de fin)

    def ajouter(self, cible, t):
        self.objets.append((cible, t + DUREE_IGNORE))

    def filtrer(self, taches, t):
        """Met à jour la position des objets rejetés et renvoie les taches qui ne sont PAS eux."""
        self.objets = [(c, fin) for c, fin in self.objets if fin > t]
        restantes = list(taches)
        for c, _ in self.objets:
            if not restantes:
                break
            # Autour de sa dernière position connue, sans prévision : la vitesse estimée à partir
            # des taches de mouvement est trop irrégulière, elle enverrait la recherche n'importe où
            d = [np.hypot(*(np.array(centre(tc)) - (c.cx, c.cy))) for tc in restantes]
            i = int(np.argmin(d))
            if d[i] <= max(2 * PORTEE_MIN, 4 * c.taille):
                c.placer(restantes.pop(i), t, conf=0.0, mouvement=True)
        return restantes


class ZonesIgnorees:
    """Zones déjà jugées « pas un drone » : on ne s'en occupe plus pendant DUREE_IGNORE."""

    def __init__(self):
        self.zones = []     # (x1, y1, x2, y2, heure de fin)

    def ajouter(self, x1, y1, x2, y2, t):
        self.zones.append((x1, y1, x2, y2, t + DUREE_IGNORE))

    def nettoyer(self, t):
        self.zones = [z for z in self.zones if z[4] > t]

    def contient(self, x, y):
        return any(z[0] <= x <= z[2] and z[1] <= y <= z[3] for z in self.zones)


class LecteurVideo:
    """Lit un fichier vidéo COMME UNE CAMÉRA : à sa vitesse normale, en boucle.
    Pour tester sans drone avec de vraies vidéos de drones en vol (option --video)."""

    def __init__(self, chemin):
        self.source = chemin
        self.etat = "connexion"
        self.image, self.numero = None, 0
        self.temps = deque(maxlen=30)
        self.actif = True
        self.verrou = threading.Lock()
        self.fil = threading.Thread(target=self._boucle, daemon=True)
        self.fil.start()

    def _boucle(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.etat = "erreur"
            return
        fps = cap.get(cv2.CAP_PROP_FPS)
        periode = 1 / (fps if 1 < fps < 240 else 30)
        prochaine = time.perf_counter()
        self.etat = "ok"
        while self.actif:
            ok, image = cap.read()
            if not ok:                              # fin de la vidéo : on recommence
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, image = cap.read()
                if not ok:
                    self.etat = "erreur"
                    break
            with self.verrou:
                self.image = image
                self.numero += 1
                self.temps.append(time.perf_counter())
            # On attend le moment de l'image suivante, pour lire à la vitesse réelle
            prochaine += periode
            attente = prochaine - time.perf_counter()
            if attente > 0:
                time.sleep(attente)
            else:
                prochaine = time.perf_counter()
        cap.release()

    def lire(self):
        with self.verrou:
            return self.image, self.numero

    def fps(self):
        t = list(self.temps)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0

    def arreter(self):
        self.actif = False
        self.fil.join(timeout=1.5)


# ================================================================ CIBLES

class Cible:
    """Ce qu'on sait d'un objet suivi : position, taille, vitesse, trajectoire."""

    def __init__(self, boite, t, source="mouvement"):
        self.vx = self.vy = 0.0     # vitesse en pixels par seconde
        self.trace = deque(maxlen=60)
        self.ratees = 0             # images de suite où on ne l'a pas retrouvé
        self.debut = t
        self.source = source        # "mouvement" ou "yolo" : ce qui l'a fait repérer
        self.confirmations = 0
        self.historique = deque(maxlen=FENETRE_LOCK)   # dernières images : confirmée ou non
        self.manquees = 0           # images de suite où YOLO ne l'a pas vu
        self.zone, self.imgsz = None, None
        self.niveau = 0             # échelon de ECHELLE_ZOOM tant que YOLO ne l'a pas vu
        self.vu_par_yolo = (source == "yolo")   # vraie taille connue ?
        self.placer(boite, t, mouvement=(source == "mouvement"))
        self.etendue = list(self.boite)     # rectangle qui englobe tout son trajet

    def placer(self, boite, t, conf=None, mouvement=False):
        """mouvement=True : la boîte vient d'une tache de mouvement. Elle s'étire dans le sens
        du déplacement (ancienne + nouvelle position) : la taille de l'objet est alors son
        plus PETIT côté, sinon le zoom serait calculé pour un objet trop gros."""
        x1, y1, x2, y2 = boite[:4]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        # La vitesse n'est calculée qu'entre deux détections YOLO : les taches de mouvement sautent
        # d'un bout à l'autre de l'objet (hélices, bords), la vitesse obtenue serait absurde et la
        # position prévue partirait n'importe où
        if self.trace and not mouvement and getattr(self, "dernier_par_yolo", False):
            # Vitesse lissée : moitié l'ancienne, moitié la nouvelle mesure (évite les à-coups)
            dt = max(t - self.t, 1e-3)
            self.vx = 0.5 * self.vx + 0.5 * (cx - self.cx) / dt
            self.vy = 0.5 * self.vy + 0.5 * (cy - self.cy) / dt
        self.dernier_par_yolo = not mouvement
        self.cx, self.cy, self.t = cx, cy, t
        self.boite = (x1, y1, x2, y2)
        self.conf = float(boite[4]) if conf is None and len(boite) > 4 else (conf or 0.0)
        self.taille = max(min(x2 - x1, y2 - y1) if mouvement else max(x2 - x1, y2 - y1), 2)
        self.trace.append((cx, cy))
        self.ratees = 0
        if hasattr(self, "etendue"):
            e = self.etendue
            self.etendue = [min(e[0], x1), min(e[1], y1), max(e[2], x2), max(e[3], y2)]

    def prevoir(self, t):
        """Où l'objet devrait être à l'instant t, s'il garde sa vitesse."""
        dt = min(t - self.t, 0.5)   # au-delà d'une demi-seconde, la prévision ne vaut plus rien
        return self.cx + self.vx * dt, self.cy + self.vy * dt

    def instantane(self, t):
        """Copie figée pour l'affichage (l'IA continue de modifier l'original pendant ce temps)."""
        zoom = self.imgsz / max(self.zone[2] - self.zone[0], self.zone[3] - self.zone[1]) if self.zone else 1
        return {"boite": self.boite, "conf": self.conf, "trace": list(self.trace), "ratees": self.ratees,
                "taille": self.taille, "vitesse": float(np.hypot(self.vx, self.vy)), "zone": self.zone,
                "imgsz": self.imgsz, "zoom": zoom, "confirmations": self.confirmations,
                "age": t - self.debut, "source": self.source, "vu": self.vu_par_yolo}


def plus_proche(boites, x, y, portee):
    """La boîte la plus proche de (x, y), à moins de 'portee' px. None sinon."""
    if len(boites) == 0:
        return None
    d = [np.hypot(*(np.array(centre(b)) - (x, y))) for b in boites]
    i = int(np.argmin(d))
    return boites[i] if d[i] <= portee else None


def plus_sure(boites, x, y, portee):
    """La boîte la plus SÛRE à moins de 'portee' px de (x, y). On ne prend pas la plus proche :
    le centre d'une perturbation tombe souvent sur une hélice, et une petite détection peu sûre
    d'un morceau de drone passerait avant le drone entier."""
    if len(boites) == 0:
        return None
    d = np.hypot((boites[:, 0] + boites[:, 2]) / 2 - x, (boites[:, 1] + boites[:, 3]) / 2 - y)
    proches = np.flatnonzero(d <= portee)
    return boites[proches[boites[proches, 4].argmax()]] if len(proches) else None


def choisir_suivi(boites, cible, t):
    """En tracking : la détection qui est notre drone, ou None.
    Elle doit être PROCHE de la position prévue et de TAILLE COMPARABLE, sinon un autre
    objet détecté à 0.4 pourrait voler le lock."""
    if len(boites) == 0:
        return None
    px, py = cible.prevoir(t)
    d = np.hypot((boites[:, 0] + boites[:, 2]) / 2 - px, (boites[:, 1] + boites[:, 3]) / 2 - py)
    tailles = np.maximum(boites[:, 2] - boites[:, 0], boites[:, 3] - boites[:, 1])
    ref = max(cible.taille, 4)
    portee = max(PORTEE_MIN, PORTEE_SUIVI * ref) * AGRANDISSEMENT ** min(cible.ratees, 10)
    ok = (d <= portee) & (tailles <= ref * RAPPORT_TAILLE) & (tailles >= ref / RAPPORT_TAILLE)
    if not ok.any():
        return None
    candidates = np.flatnonzero(ok)
    return boites[candidates[d[candidates].argmin()]]


# ================================================================ DESSIN

def dessiner_viseur(img, x1, y1, x2, y2, couleur):
    """Viseur : 4 coins et une croix au centre."""
    l = max(int(min(x2 - x1, y2 - y1) * 0.3), 6)
    for x, y, sx, sy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (x, y), (x + sx * l, y), couleur, 2)
        cv2.line(img, (x, y), (x, y + sy * l), couleur, 2)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.line(img, (cx - l, cy), (cx + l, cy), couleur, 1)
    cv2.line(img, (cx, cy - l), (cx, cy + l), couleur, 1)


def dessiner_coins(img, x1, y1, x2, y2, couleur):
    """Rectangle discret, dessiné seulement par ses 4 coins."""
    l = max((x2 - x1) // 8, 6)
    for x, y, sx, sy in [(x1, y1, 1, 1), (x2 - 1, y1, -1, 1), (x1, y2 - 1, 1, -1), (x2 - 1, y2 - 1, -1, -1)]:
        cv2.line(img, (x, y), (x + sx * l, y), couleur, 1)
        cv2.line(img, (x, y), (x, y + sy * l), couleur, 1)


def boite_ecran(boite, k, mini=24):
    """Boîte à l'échelle de l'écran, agrandie à 'mini' px pour qu'un petit objet reste visible."""
    x1, y1, x2, y2 = boite[:4]
    cx, cy = (x1 + x2) / 2 * k, (y1 + y2) / 2 * k
    dx, dy = max((x2 - x1) * k, mini) / 2, max((y2 - y1) * k, mini) / 2
    return int(cx - dx), int(cy - dy), int(cx + dx), int(cy + dy)


def a_l_ecran(zone, k):
    return tuple(int(v * k) for v in zone[:4])


# ================================================================ APPLICATION

class Appli:

    def __init__(self, cameras, modele):
        self.cameras = cameras
        self.model = YOLO(modele, task="detect")
        self.nom_modele = modele
        self.i_cam = None
        self.lecteur = None
        self.grille = True
        self.panneau = True
        self.boutons = []
        self.clic = None
        self.mouvement = DetecteurMouvement()
        self.ignorees = ZonesIgnorees()
        self.rejets = Rejets()
        self.verrou = threading.Lock()  # l'IA et l'interface ne modifient pas l'état en même temps
        self.actif = True
        self.vue = None                 # résultat de la dernière analyse, prêt à dessiner
        self.n_vue = 0
        self.journal = deque(maxlen=4)  # derniers événements, affichés dans le panneau
        self.dossier_diag, self.n_diag = None, 0   # enregistrement diagnostic (touche D)

    def noter(self, message):
        ligne = f"{datetime.now():%H:%M:%S}  {message}"
        print(ligne)
        self.journal.append(ligne)

    # ------------------------------------------------------------ changements de phase
    # (toujours appelés avec self.verrou pris)

    def passer_en_veille(self, oublier_ignorees=False):
        self.mode = "veille"
        self.candidats = []
        self.cible = None
        self.i_balayage = 0
        self.tour_global = True     # alterne : image entière / une tuile du balayage
        self.mouvement.oublier()
        if oublier_ignorees:
            self.ignorees = ZonesIgnorees()
            self.rejets = Rejets()
        self.temps_ia = deque(maxlen=20)
        self.temps_analyse = deque(maxlen=20)

    def passer_en_detection(self):
        self.mode = "detection"
        self.temps_ia = deque(maxlen=20)
        self.temps_analyse = deque(maxlen=20)

    def passer_en_tracking(self, c, t):
        self.mode = "tracking"
        self.cible = c
        self.candidats = []
        self.dernier_vu = t
        self.debut_tracking = t
        self.temps_ia = deque(maxlen=20)
        self.temps_analyse = deque(maxlen=20)
        self.noter(f"TRACKING : drone confirme en {t - c.debut:.2f} s")

    def choisir_camera(self, i):
        if i == self.i_cam and self.lecteur and self.lecteur.etat != "erreur":
            return
        if self.lecteur:
            self.lecteur.arreter()
        self.i_cam = i
        cam = self.cameras[i]
        self.lecteur = LecteurVideo(cam["source"]) if cam.get("video") else Lecteur(cam["source"])
        self.dernier_numero = 0
        self.vue = None
        self.passer_en_veille(oublier_ignorees=True)
        print(f"Caméra : {self.cameras[i]['nom']} ({self.cameras[i]['source']})")

    def agir(self, action):
        with self.verrou:
            if action.startswith("cam"):
                self.choisir_camera(int(action[3:]))
            elif action == "grille":
                self.grille = not self.grille
            elif action == "diagnostic":
                self.basculer_diagnostic()
            elif action == "reset":
                self.passer_en_veille(oublier_ignorees=True)
                self.noter("Remise a zero : veille")

    def souris(self, evenement, x, y, *_):
        if evenement == cv2.EVENT_LBUTTONDOWN and y < HAUTEUR_BARRE:
            for x1, x2, action in self.boutons:
                if x1 <= x <= x2 and action:
                    self.clic = action

    # ------------------------------------------------------------ IA (fil à part)

    def boucle_ia(self):
        while self.actif:
            with self.verrou:
                nouvelle = self.analyser()
            if not nouvelle:
                time.sleep(0.003)   # pas encore de nouvelle image : on attend un peu

    def ajouter_candidats(self, sources, t, w, h):
        """Ajoute des perturbations à examiner, sans doublon ni zone ignorée."""
        for boite, source in sources:
            if len(self.candidats) >= MAX_CANDIDATS:
                break
            cx, cy = centre(boite)
            if self.ignorees.contient(cx, cy) or not (0 <= cx < w and 0 <= cy < h):
                continue
            # Déjà examinée ? (les deux bords d'un objet qui bouge font souvent deux taches, et les
            # hélices d'un drone proche aussi : une tache dans le cadre d'un objet déjà vu par YOLO
            # fait partie de cet objet)
            def dans(c):
                x1, y1, x2, y2 = c.boite
                mx, my = (x2 - x1) * 0.5, (y2 - y1) * 0.5
                return c.vu_par_yolo and x1 - mx <= cx <= x2 + mx and y1 - my <= cy <= y2 + my
            if any(np.hypot(cx - c.cx, cy - c.cy) < max(PORTEE_MIN, 2 * c.taille) or dans(c)
                   for c in self.candidats):
                continue
            conf = float(boite[4]) if len(boite) > 4 else 0.0
            self.candidats.append(Cible(tuple(boite[:4]) + (conf,), t, source))
            self.noter(f"DETECTION : perturbation ({source}) en x={cx:.0f}, y={cy:.0f}")

    def basculer_diagnostic(self):
        """Touche D : démarre ou arrête l'enregistrement de ce que voit l'IA."""
        if self.dossier_diag:
            self.noter(f"Diagnostic arrete : {self.n_diag} images dans {self.dossier_diag}")
            self.dossier_diag = None
            return
        self.dossier_diag = os.path.join(DOSSIER_DIAGNOSTIC, f"{datetime.now():%Y%m%d_%H%M%S}")
        os.makedirs(self.dossier_diag, exist_ok=True)
        self.n_diag = 0
        self.noter(f"Diagnostic : enregistrement dans {self.dossier_diag}")

    def diagnostic(self, image, c, boites, zoom):
        """Enregistre la zone analysée par YOLO, avec toutes ses boîtes et leurs confiances."""
        if not self.dossier_diag or self.n_diag >= MAX_DIAGNOSTIC:
            return
        x1, y1, x2, y2 = c.zone
        vue = image[y1:y2, x1:x2].copy()
        for b in boites:
            bx1, by1, bx2, by2 = (int(b[0] - x1), int(b[1] - y1), int(b[2] - x1), int(b[3] - y1))
            couleur = (0, 255, 0) if b[4] >= SEUIL_LOCK else (0, 200, 255)
            cv2.rectangle(vue, (bx1, by1), (bx2, by2), couleur, 1)
            texte(vue, f"{b[4]:.2f}", bx1, max(by1 - 3, 10), 0.4, couleur)
        meilleure = f"{boites[:, 4].max():.2f}" if len(boites) else "rien"
        info = f"{self.mode} zoom x{zoom:.1f} zone {x2 - x1}px imgsz {c.imgsz} meilleure {meilleure}"
        cv2.rectangle(vue, (0, 0), (vue.shape[1], 16), (0, 0, 0), -1)
        texte(vue, info, 3, 12, 0.4)
        self.n_diag += 1
        cv2.imwrite(os.path.join(self.dossier_diag, f"{self.n_diag:04d}_{self.mode}.jpg"), vue)

    def fusionner_candidats(self):
        """Deux perturbations qui se révèlent être le même objet (par exemple deux hélices du
        même drone) n'en font plus qu'une : on garde la plus avancée dans sa confirmation."""
        gardes = []
        for c in sorted(self.candidats, key=lambda c: (-c.confirmations, c.debut)):
            cx, cy = c.cx, c.cy
            def meme_objet(o):
                x1, y1, x2, y2 = o.boite
                mx, my = (x2 - x1) * 0.25, (y2 - y1) * 0.25
                return o.vu_par_yolo and x1 - mx <= cx <= x2 + mx and y1 - my <= cy <= y2 + my
            if not any(meme_objet(o) for o in gardes):
                gardes.append(c)
        self.candidats = gardes

    def analyser(self):
        """Analyse la dernière image selon la phase. Renvoie False s'il n'y a pas de nouvelle image."""
        image, numero = self.lecteur.lire()
        if image is None or numero == self.dernier_numero:
            return False
        self.dernier_numero = numero
        t = time.perf_counter()
        h, w = image.shape[:2]
        self.ignorees.nettoyer(t)
        taches, part, instable, passe, boites_veille = [], 0.0, False, None, np.zeros((0, 6))
        toutes = decouper(w, h, TUILE_BALAYAGE)

        if self.mode in ("veille", "detection"):
            taches, part, instable = self.mouvement.taches(image)
            taches = self.rejets.filtrer(taches, t)    # les objets déjà rejetés ne comptent plus

        # ---------------------------------------------------- VEILLE
        if self.mode == "veille":
            if self.tour_global or len(toutes) <= 1:
                passe = (0, 0, w, h)
                r = self.model(image, imgsz=IMGSZ, conf=SEUIL_VEILLE, verbose=False)[0]
                boites_veille = boites_de(r)
            else:
                passe = toutes[self.i_balayage % len(toutes)]
                self.i_balayage += 1
                boites_veille = analyser_zone(self.model, image, passe, IMGSZ, SEUIL_VEILLE)
            self.tour_global = not self.tour_global
            # YOLO d'abord (les plus sûres en premier), puis le mouvement (les plus grosses taches)
            sources = [(b, "yolo") for b in boites_veille[boites_veille[:, 4].argsort()[::-1]]]
            sources += [(np.array(tc), "mouvement")
                        for tc in sorted(taches, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))]
            self.ajouter_candidats(sources, t, w, h)
            if self.candidats:
                self.passer_en_detection()     # et on zoome tout de suite, sur cette même image

        # ---------------------------------------------------- DETECTION
        if self.mode == "detection":
            self.fusionner_candidats()
            self.ajouter_candidats([(np.array(tc), "mouvement") for tc in taches], t, w, h)
            restants = []
            for c in self.candidats:
                px, py = c.prevoir(t)
                if c.vu_par_yolo:
                    # Vraie taille connue : la zone contient l'objet en entier, zoom réglé sur sa taille
                    zoom = float(np.clip(TAILLE_VISEE / c.taille, 1, ZOOM_MAX))
                    cote = max(MARGE_ZONE * c.taille, IMGSZ / zoom)
                else:
                    # Pas encore vu : analyse préliminaire LARGE, puis zoom de plus en plus fort
                    zoom = ECHELLE_ZOOM[c.niveau % len(ECHELLE_ZOOM)]
                    cote = IMGSZ / zoom
                c.zone = fenetre_autour(px, py, cote, w, h)
                cote_reel = max(c.zone[2] - c.zone[0], c.zone[3] - c.zone[1])
                c.imgsz = taille_yolo(cote_reel, zoom)
                boites = analyser_zone(self.model, image, c.zone, c.imgsz, CONF_DETECTION)
                self.diagnostic(image, c, boites, zoom)
                b = plus_sure(boites, px, py, cote_reel / 2)
                if b is not None:
                    c.placer(b, t)
                    c.vu_par_yolo, c.manquees = True, 0
                    c.historique.append(b[4] >= SEUIL_LOCK)
                else:
                    # YOLO ne voit rien à ce zoom : échelon suivant à la prochaine image. On suit
                    # quand même la perturbation grâce au mouvement
                    c.historique.append(False)
                    c.manquees += 1
                    if c.vu_par_yolo and c.manquees >= 2:
                        c.vu_par_yolo, c.niveau = False, 0     # perdu 2 fois : retour à la vue large
                    elif not c.vu_par_yolo:
                        c.niveau += 1
                    # Le mouvement guide la zone : on le cherche assez loin, un drone rapide avance vite
                    tache = plus_proche(np.array(taches).reshape(-1, 4), px, py, max(cote_reel / 2, 200))
                    if tache is not None:
                        c.placer(tache, t, conf=0.0, mouvement=True)
                    else:
                        c.ratees += 1

                c.confirmations = sum(c.historique)
                if c.confirmations >= IMAGES_LOCK:
                    self.passer_en_tracking(c, t)
                    break
                if t - c.debut > DELAI_CLASSEMENT or c.ratees > 5:
                    # Pas un drone : on ignore sa zone quelques secondes (marge modérée, pour ne pas
                    # aveugler une grande partie de l'image)
                    m = max(PORTEE_MIN, 0.5 * c.taille)
                    e = c.etendue
                    self.ignorees.ajouter(e[0] - m, e[1] - m, e[2] + m, e[3] + m, t)
                    self.rejets.ajouter(c, t)
                    raison = "pas confirme en %.1f s" % DELAI_CLASSEMENT if c.ratees <= 5 else "disparu"
                    self.noter(f"Pas un drone ({raison}) : zone ignoree {DUREE_IGNORE:g} s")
                    continue
                restants.append(c)
            if self.mode == "detection":
                self.candidats = restants
                if not restants:
                    self.passer_en_veille()

        # ---------------------------------------------------- TRACKING
        elif self.mode == "tracking":
            c = self.cible
            px, py = c.prevoir(t)
            # Drone minuscule : on zoome aussi (sinon YOLO, qui l'a vu grâce au zoom, le perdrait).
            # La zone est alors un peu plus petite pour que le zoom reste rapide (640 px au plus)
            zoom = float(np.clip(TAILLE_VISEE / c.taille, 1, ZOOM_MAX))
            cote = max(MARGE_DRONE * c.taille, min(FENETRE_SUIVI, IMGSZ / zoom))
            cote *= AGRANDISSEMENT ** min(c.ratees, 10)
            c.zone = fenetre_autour(px, py, cote, w, h)
            c.imgsz = taille_yolo(max(c.zone[2] - c.zone[0], c.zone[3] - c.zone[1]), zoom)
            boites = analyser_zone(self.model, image, c.zone, c.imgsz, SEUIL_SUIVI)
            self.diagnostic(image, c, boites, zoom)
            b = choisir_suivi(boites, c, t)
            if b is not None:
                c.placer(b, t)
                self.dernier_vu = t
            else:
                c.ratees += 1
            if t - self.dernier_vu > DELAI_PERTE:
                self.noter(f"Drone perdu depuis {DELAI_PERTE:g} s : retour en veille")
                vue_cible = c.instantane(t)
                self.passer_en_veille()
                self.finir_vue(t, w, h, "tracking", taches, part, instable, passe, boites_veille, toutes,
                               [], vue_cible)
                return True

        # Le cas « drone perdu » est traité juste au-dessus ; ici, la phase de l'image = la phase actuelle
        cible = self.cible.instantane(t) if self.mode == "tracking" else None
        self.finir_vue(t, w, h, self.mode, taches, part, instable, passe, boites_veille, toutes,
                       [c.instantane(t) for c in self.candidats], cible)
        return True

    def finir_vue(self, t, w, h, mode, taches, part, instable, passe, boites_veille, toutes, candidats, cible):
        """Fige tout ce qu'il faut pour dessiner cette analyse."""
        fin = time.perf_counter()
        self.temps_analyse.append((fin - t) * 1000)
        self.temps_ia.append(fin)
        ti = self.temps_ia
        self.vue = {
            "taille": (w, h), "mode": mode, "taches": list(taches), "part": part, "instable": instable,
            "decalage": self.mouvement.decalage,
            "passe": passe, "boites_veille": boites_veille, "toutes": toutes,
            "candidats": candidats, "cible": cible,
            "ignorees": [(z[0], z[1], z[2], z[3], z[4] - t) for z in self.ignorees.zones],
            "rejets": [c.boite for c, _ in self.rejets.objets],
            "perdu": t - self.dernier_vu if mode == "tracking" else 0,
            "depuis": t - self.debut_tracking if mode == "tracking" else 0,
            "analyse": sum(self.temps_analyse) / len(self.temps_analyse),
            # Il faut quelques analyses dans la même phase pour que la mesure veuille dire quelque chose
            "fps_ia": (len(ti) - 1) / (ti[-1] - ti[0]) if len(ti) >= 4 and ti[-1] > ti[0] else None,
            "journal": list(self.journal),
        }
        self.n_vue += 1

    # ------------------------------------------------------------ dessin (fil principal)

    def dessiner_barre(self, mode):
        barre = np.full((HAUTEUR_BARRE, LARGEUR_FENETRE, 3), 40, np.uint8)
        gris, orange, rouge_fonce, bleu = (90, 90, 90), (0, 140, 255), (0, 0, 200), (180, 110, 0)
        etat = self.lecteur.etat if self.lecteur else ""
        boutons = []
        for i, cam in enumerate(self.cameras):
            couleur = gris
            if i == self.i_cam:
                couleur = {"ok": (0, 150, 0), "erreur": rouge_fonce}.get(etat, orange)
            boutons.append((f"{i + 1}  {cam['nom']}", f"cam{i}", couleur))
        boutons += [
            None,
            ("G  Zones", "grille", bleu if self.grille else gris),
            ("R  Remise a zero", "reset", COULEURS[mode] if mode != "veille" else gris),
        ]
        self.boutons, x = [], 6
        for b in boutons:
            if b is None:
                x += 24
                continue
            libelle, action, couleur = b
            largeur = cv2.getTextSize(libelle, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] + 22
            cv2.rectangle(barre, (x, 6), (x + largeur, HAUTEUR_BARRE - 6), couleur, -1)
            texte(barre, libelle, x + 11, HAUTEUR_BARRE // 2 + 6, 0.55)
            self.boutons.append((x, x + largeur, action))
            x += largeur + 6
        return barre

    def ecran_attente(self):
        ecran = np.zeros((LARGEUR_FENETRE * 9 // 16, LARGEUR_FENETRE, 3), np.uint8)
        cam = self.cameras[self.i_cam]
        source, etat = cam["source"], self.lecteur.etat
        if etat == "connexion":
            lignes = [f"Connexion a {cam['nom']}..."]
            if isinstance(source, str):
                lignes.append("(en Wi-Fi, cela peut prendre jusqu'a 30 s)")
        elif etat == "erreur" and isinstance(source, int):
            lignes = [f"{cam['nom']} : camera USB n.{source} introuvable.",
                      "Action 4 : est-elle branchee et en mode Webcam ?",
                      "Sinon, essaie un autre numero : --action4 0 (ou 1)",
                      "Clique de nouveau sur le bouton pour reessayer."]
        elif etat == "erreur" and cam.get("video"):
            lignes = [f"Video illisible : {source}",
                      "Verifie le chemin et le format (mp4, avi...)."]
        elif etat == "erreur":
            lignes = [f"{cam['nom']} injoignable : {source}",
                      "Le PC et l'ESP32 sont-ils sur le meme Wi-Fi ?",
                      "Lancer avec : python detect_radar.py --camera 3 --esp32 ADRESSE_IP"]
        else:
            lignes = ["Premiere image..."]
        for i, l in enumerate(lignes):
            texte(ecran, l, 40, ecran.shape[0] // 2 - 30 + i * 32, 0.7,
                  ROUGE if etat == "erreur" else (255, 255, 255), 2)
        return ecran

    def dessiner(self, image):
        """Dessine l'image la plus récente de la caméra, avec les résultats de la dernière analyse."""
        vue = self.vue
        mode = vue["mode"] if vue else "veille"
        if image is None:
            return np.vstack([self.dessiner_barre(mode), self.ecran_attente()])

        h, w = image.shape[:2]
        # L'image doit tenir à l'écran : 1280 px de large ET 720 px de haut au plus. Une vidéo presque
        # carrée (640x512) agrandie à 1280 de large ferait 1024 px de haut et sortirait de l'écran
        k = min(LARGEUR_FENETRE / w, HAUTEUR_IMAGE_MAX / h)
        ecran = cv2.resize(image, (round(w * k), round(h * k)),
                           interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        couleur = COULEURS[mode]

        if vue and vue["taille"] == (w, h):
            if self.grille:
                for x1, y1, x2, y2, reste in vue["ignorees"]:    # zones « pas un drone »
                    z = a_l_ecran((max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)), k)
                    cv2.rectangle(ecran, z[:2], z[2:], (80, 80, 80), 1)
                    texte(ecran, f"ignoree {reste:.0f}s", z[0] + 3, z[1] + 13, 0.4, (120, 120, 120))
                for b in vue["rejets"]:                           # objets rejetés suivis
                    x1, y1, x2, y2 = boite_ecran(b, k, 12)
                    cv2.line(ecran, (x1, y1), (x2, y2), (120, 120, 120), 1)
                    cv2.line(ecran, (x1, y2), (x2, y1), (120, 120, 120), 1)
                    texte(ecran, "pas drone", x1, y1 - 4, 0.4, (150, 150, 150))
                for tc in vue["taches"]:                          # ce qui bouge
                    x1, y1, x2, y2 = boite_ecran(tc, k, 8)
                    cv2.rectangle(ecran, (x1, y1), (x2, y2), (0, 255, 255), 1)
                if mode == "veille" and vue["passe"] and vue["passe"] != (0, 0, w, h):
                    dessiner_coins(ecran, *a_l_ecran(vue["passe"], k), VERT)   # tuile balayée

            if mode == "veille":
                for b in vue["boites_veille"]:
                    x1, y1, x2, y2 = boite_ecran(b, k, 16)
                    cv2.rectangle(ecran, (x1, y1), (x2, y2), VERT, 1)

            for c in vue["candidats"]:                            # DETECTION
                if self.grille and c["zone"]:
                    zx1, zy1, zx2, zy2 = a_l_ecran(c["zone"], k)
                    dessiner_coins(ecran, zx1, zy1, zx2, zy2, ORANGE)
                    texte(ecran, f"zoom x{c['zoom']:.1f}" if c["zoom"] > 1.05 else "vue large",
                          zx1 + 3, zy1 + 13, 0.4, ORANGE)
                x1, y1, x2, y2 = boite_ecran(c["boite"], k)
                dessiner_viseur(ecran, x1, y1, x2, y2, ORANGE)
                texte(ecran, f"? {c['conf']:.2f}  {c['confirmations']}/{IMAGES_LOCK}",
                      x1, max(y1 - 8, 14), 0.55, ORANGE, 2)

            c = vue["cible"]                                      # TRACKING
            if c is not None:
                if self.grille and c["zone"]:
                    zx1, zy1, zx2, zy2 = a_l_ecran(c["zone"], k)
                    dessiner_coins(ecran, zx1, zy1, zx2, zy2, GRIS)
                pts = np.array([(int(x * k), int(y * k)) for x, y in c["trace"]], np.int32)
                cv2.polylines(ecran, [pts], False, ROUGE, 2)
                x1, y1, x2, y2 = boite_ecran(c["boite"], k)
                dessiner_viseur(ecran, x1, y1, x2, y2, ROUGE)
                etiquette = f"LOCK {c['conf']:.2f}" if c["ratees"] == 0 else "LOCK - recherche..."
                texte(ecran, etiquette, x1, max(y1 - 8, 14), 0.6, ROUGE, 2)

            if vue["instable"]:
                texte(ecran, "Camera qui bouge ou lumiere qui change : mouvement ignore un instant",
                      20, 90, 0.6, (0, 255, 255), 2)

        # Image moins large que la fenêtre : on la centre avec des bandes grises sur les côtés
        marge = LARGEUR_FENETRE - ecran.shape[1]
        if marge > 0:
            ecran = cv2.copyMakeBorder(ecran, 0, 0, marge // 2, marge - marge // 2,
                                       cv2.BORDER_CONSTANT, value=(30, 30, 30))

        # Cadre et badge de couleur selon la phase
        cv2.rectangle(ecran, (0, 0), (ecran.shape[1] - 1, ecran.shape[0] - 1), couleur, 6)
        badge = {"veille": "VEILLE", "detection": "DETECTION - classement...",
                 "tracking": "LOCK  -  TRACKING"}[mode]
        (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        bx = ecran.shape[1] - tw - 40
        cv2.rectangle(ecran, (bx, 14), (bx + tw + 24, 14 + th + 20), couleur, -1)
        texte(ecran, badge, bx + 12, 14 + th + 10, 0.9, (255, 255, 255), 2)

        if self.dossier_diag:
            texte(ecran, f"REC diagnostic {self.n_diag}/{MAX_DIAGNOSTIC} (D pour arreter)", 20, 60, 0.6, ROUGE, 2)
        etat = self.lecteur.etat
        if etat in ("reconnexion", "erreur"):
            texte(ecran, "FLUX COUPE - reconnexion..." if etat == "reconnexion" else "CAMERA DECONNECTEE",
                  20, ecran.shape[0] - 20, 0.8, ROUGE, 2)
        if self.panneau:
            self.dessiner_panneau(ecran, w, h, vue)
        return np.vstack([self.dessiner_barre(mode), ecran])

    def dessiner_panneau(self, ecran, w, h, vue):
        lignes = [
            f"-- CAMERA : {self.cameras[self.i_cam]['nom']}",
            f"Resolution : {w}x{h}   FPS camera : {self.lecteur.fps():.1f}",
            f"Modele : {self.nom_modele}",
        ]
        if vue is None:
            lignes.append("Premiere analyse en cours...")
        elif vue["mode"] == "veille":
            p = vue["passe"]
            quoi = ("image entiere" if p == (0, 0, w, h)
                    else f"tuile {(self.i_balayage - 1) % max(len(vue['toutes']), 1) + 1}/{len(vue['toutes'])}")
            lignes += [
                "-- VEILLE",
                f"YOLO sur : {quoi} (alternance)",
                f"Mouvement : {len(vue['taches'])} tache(s), {100 * vue['part']:.2f} % de l'image",
                f"Decalage de l'image : {vue['decalage']:.1f} px (camera qui bouge si > {DECALAGE_MAX:g})",
                f"Zones ignorees : {len(vue['ignorees'])}",
            ]
        elif vue["mode"] == "detection":
            lignes.append("-- DETECTION : classement")
            for i, c in enumerate(vue["candidats"]):
                z = c["zone"]
                lignes.append(f"#{i + 1} ({c['source']}) : conf {c['conf']:.2f} (seuil {SEUIL_LOCK}), "
                              f"{c['confirmations']}/{IMAGES_LOCK}, zone {z[2] - z[0]} px x{c['zoom']:.1f}"
                              f"{' (taille connue)' if c['vu'] else ''}, "
                              f"{c['age']:.1f}/{DELAI_CLASSEMENT:g} s")
        else:
            c, z = vue["cible"], vue["cible"]["zone"]
            lignes += [
                "-- TRACKING",
                f"Zone analysee : {z[2] - z[0]}x{z[3] - z[1]} px, imgsz {c['imgsz']}",
                f"Drone : {c['taille']:.0f} px   vitesse : {c['vitesse']:.0f} px/s",
                f"Suivi depuis : {vue['depuis']:.1f} s",
                (f"Perdu depuis : {vue['perdu']:.1f} s / {DELAI_PERTE:g} s" if c["ratees"]
                 else f"Seuil de suivi : {SEUIL_SUIVI}"),
            ]
        if vue:
            fps = f"{vue['fps_ia']:.1f}" if vue["fps_ia"] is not None else "mesure..."
            lignes += ["-- IA", f"Analyse : {vue['analyse']:.0f} ms par image   FPS IA : {fps}"]
            if vue["journal"]:
                lignes += ["-- EVENEMENTS"] + vue["journal"][-3:]

        taille, interligne = 0.5, 20
        largeur = max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, taille, 1)[0][0] for l in lignes) + 20
        hauteur = interligne * len(lignes) + 12
        y0 = ecran.shape[0] - hauteur - 6
        zone_panneau = ecran[max(y0, 0):ecran.shape[0] - 6, 6:6 + largeur]
        zone_panneau[:] = (zone_panneau * 0.4).astype(np.uint8)
        for i, l in enumerate(lignes):
            texte(ecran, l, 16, y0 + 20 + i * interligne, taille,
                  (0, 255, 255) if l.startswith("--") else (255, 255, 255))

    # ------------------------------------------------------------ boucle principale

    def lancer(self, i_depart):
        cv2.namedWindow(FENETRE, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(FENETRE, self.souris)
        with self.verrou:
            self.choisir_camera(i_depart)
        fil_ia = threading.Thread(target=self.boucle_ia, daemon=True)
        fil_ia.start()

        touches = {ord("1"): "cam0", ord("&"): "cam0",
                   ord("2"): "cam1", 233: "cam1",           # 233 = é
                   ord("3"): "cam2", ord('"'): "cam2",
                   ord("4"): "cam3", ord("'"): "cam3",     # 4 = vidéo (option --video)
                   ord("g"): "grille", ord("r"): "reset", ord("d"): "diagnostic"}

        deja_affiche, a_redessiner, ecran = None, True, None
        while True:
            image, numero = self.lecteur.lire()
            etat_affichage = (id(self.lecteur), numero, self.n_vue)
            # On ne redessine que s'il y a du nouveau : le processeur reste pour l'IA
            if etat_affichage != deja_affiche or a_redessiner or image is None:
                ecran = self.dessiner(image)
                cv2.imshow(FENETRE, ecran)
                deja_affiche, a_redessiner = etat_affichage, False
            touche = cv2.waitKey(5) & 0xFF

            if touche == ord("q"):
                break
            if touche == ord("h"):
                self.panneau, a_redessiner = not self.panneau, True
            if touche == ord("p") and ecran is not None:
                nom = f"capture_radar_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(nom, ecran)
                print(f"Capture enregistrée : {nom}")
            if touche in touches:
                self.agir(touches[touche])
                a_redessiner = True
            if self.clic:
                self.agir(self.clic)
                self.clic, a_redessiner = None, True
            if cv2.getWindowProperty(FENETRE, cv2.WND_PROP_VISIBLE) < 1:
                break   # fenêtre fermée avec la croix

        self.actif = False
        fil_ia.join(timeout=3)
        self.lecteur.arreter()
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="Radar à drones : veille, détection, tracking.")
    p.add_argument("--webcam", help="numéro USB de la webcam du PC (défaut : 0)")
    p.add_argument("--action4", help="numéro USB de la DJI Action 4 (défaut : 1)")
    p.add_argument("--esp32", help="adresse IP de l'ESP32-CAM, ex. 192.168.1.42")
    p.add_argument("--camera", type=int, default=1, choices=[1, 2, 3], help="caméra au démarrage")
    p.add_argument("--modele", default=MODELE, help=f"fichier du modèle (défaut : {MODELE})")
    p.add_argument("--video", help="fichier vidéo lu comme une caméra (bouton 4), pour tester sans drone")
    args = p.parse_args()
    if not os.path.exists(args.modele):
        print(f"Modèle introuvable : {args.modele}")
        print(f"Mets le fichier dans ce dossier : {os.getcwd()}")
        return

    cameras = [dict(c) for c in CAMERAS]
    for i, valeur in enumerate([args.webcam, args.action4, args.esp32]):
        if valeur is not None:
            cameras[i]["source"] = valeur
    for c in cameras:
        c["source"] = vers_source(c["source"])
    depart = args.camera - 1
    if args.video:
        if not os.path.exists(args.video):
            print(f"Vidéo introuvable : {args.video}")
            return
        cameras.append({"nom": "Video", "source": args.video, "video": True})
        depart = len(cameras) - 1      # on démarre directement sur la vidéo

    Appli(cameras, args.modele).lancer(depart)


if __name__ == "__main__":
    main()
