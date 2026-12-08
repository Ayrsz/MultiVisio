"""MultiVisio : VEILLE puis POURSUITE automatique d'un drone.

VEILLE (vert)     : on cherche un drone dans toute l'image, en pleine résolution.
                    3 façons de chercher (bouton M) :
                      - RAPIDE    : image entière seulement. Fluide, mais ne voit pas loin.
                      - MOUVEMENT : image entière + les tuiles où quelque chose bouge
                                    (3 au plus). Bon compromis : un drone, ça bouge.
                      - COMPLETE  : image entière + toutes les tuiles. Voit le plus loin,
                                    mais lent sans carte graphique.
                    -> 3 images de suite avec le même drone à 0.8 ou plus : LOCK.
POURSUITE (rouge) : une seule petite zone (320 px), centrée là où le drone devrait
                    être, toujours en pleine résolution. Très rapide.
                    -> drone introuvable pendant 2 s : retour en VEILLE.

L'IA tourne dans un fil à part : l'image s'affiche à la vitesse de la caméra, même
quand l'IA est lente. Les cadres et viseurs sont ceux de la dernière analyse.

Ce script réutilise des morceaux de detect_tuiles.py : les deux fichiers doivent
être dans le même dossier (Test_IA), à côté de best_1h.pt.

Lancer :
    python detect_poursuite.py --camera 2 --action4 0     # DJI Action 4
    python detect_poursuite.py                            # webcam du PC
    python detect_poursuite.py --camera 3 --esp32 192.168.1.42

À la souris : les boutons en haut. Au clavier :
    1 / 2 / 3 = caméra (sur AZERTY, & é " marchent aussi)
    m = mode de veille (rapide / mouvement / complete)
    g = afficher les tuiles / la zone analysée     + / - = taille des tuiles
    r = lâcher le lock (retour en veille)     h = panneau     p = capture     q = quitter
"""

import argparse
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO

from detect_tuiles import (CAMERAS, HAUTEUR_BARRE, IMGSZ, LARGEUR_FENETRE, TAILLES_TUILE,
                           Lecteur, decouper, fusionner, texte, vers_source)

# ================================================================ RÉGLAGES DE LA STRATÉGIE

# --- Veille
MODES_VEILLE = ["rapide", "mouvement", "complete"]
MODE_VEILLE_DEPART = "mouvement"
MAX_TUILES_MOUVEMENT = 3    # mode mouvement : nombre maxi de tuiles analysées en plus de l'image entière
SEUIL_MOUVEMENT = 25        # écart de luminosité (0 à 255) pour dire qu'un pixel a bougé
PIXELS_MOUVEMENT = 3        # pixels qui bougent (sur l'image réduite de moitié) pour retenir une tuile
SEUIL_LOCK = 0.8            # confiance minimale pour compter une image de confirmation
IMAGES_LOCK = 3             # images de suite avec le drone pour passer en poursuite
ECART_MAX = 0.15            # d'une image à l'autre, le drone bouge de moins de 15 % de la
                            # diagonale, sinon ce n'est pas le même objet

# --- Poursuite
SEUIL_SUIVI = 0.4           # on sait où regarder : on accepte une détection moins sûre
DELAI_PERTE = 2.0           # secondes sans voir le drone avant de revenir en veille
FENETRE_SUIVI = 320         # taille mini de la zone analysée, en pixels de l'image d'origine
MARGE_DRONE = 4             # la zone fait au moins 4 fois la taille du drone (drone proche)
AGRANDISSEMENT = 1.3        # drone pas vu : la zone grandit de 30 % à chaque image pour le retrouver
PORTEE_SUIVI = 3            # une détection ne compte que si elle est à moins de 3 tailles de drone
PORTEE_MIN = 40             # (et au moins 40 px) de la position prévue...
RAPPORT_TAILLE = 2.5        # ...et de taille comparable (au plus 2,5 fois plus grande ou plus petite)

VERT, ROUGE, GRIS = (0, 200, 0), (0, 0, 255), (170, 170, 170)
FENETRE = "MultiVisio - veille / poursuite"


# ================================================================ VEILLE

def boites_de(resultat, dx=0, dy=0):
    """Boîtes YOLO en tableau numpy (x1, y1, x2, y2, confiance, classe), décalées de (dx, dy)."""
    b = resultat.boxes.data.cpu().numpy()[:, :6].copy()
    b[:, [0, 2]] += dx
    b[:, [1, 3]] += dy
    return b


class DetecteurMouvement:
    """Compare chaque image à la précédente pour savoir dans quelles tuiles quelque chose bouge.
    Ça coûte quelques millisecondes, contre plusieurs dizaines pour une passe de YOLO."""

    def __init__(self):
        self.precedente = None

    def oublier(self):
        self.precedente = None

    def scores(self, image, tuiles):
        """Nombre de pixels qui ont bougé dans chaque tuile (sur l'image réduite de moitié)."""
        petite = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        petite = cv2.GaussianBlur(cv2.cvtColor(petite, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        avant, self.precedente = self.precedente, petite
        if avant is None or avant.shape != petite.shape:
            return [0] * len(tuiles)
        bouge = cv2.absdiff(petite, avant) > SEUIL_MOUVEMENT
        return [int(bouge[y1 // 2:y2 // 2, x1 // 2:x2 // 2].sum()) for x1, y1, x2, y2 in tuiles]


def tuile_contenant(tuiles, x, y):
    """La tuile qui contient le point (x, y), en préférant celle où il est le plus au centre."""
    dedans = [t for t in tuiles if t[0] <= x < t[2] and t[1] <= y < t[3]]
    if not dedans:
        return None
    return min(dedans, key=lambda t: abs((t[0] + t[2]) / 2 - x) + abs((t[1] + t[3]) / 2 - y))


def analyser_veille(model, image, tuile, mode, mouvement, cible, t):
    """Image entière + les tuiles choisies selon le mode.
    Renvoie les boîtes sûres, toutes les tuiles et celles qui ont été analysées."""
    h, w = image.shape[:2]
    morceaux = [boites_de(model(image, imgsz=IMGSZ, conf=SEUIL_LOCK, verbose=False)[0])]

    toutes = decouper(w, h, tuile)
    if toutes == [(0, 0, w, h)]:
        toutes = []     # image déjà à la taille de YOLO : l'image entière suffit
    if mode == "rapide" or not toutes:
        choisies = []
    elif mode == "complete":
        choisies = toutes
    else:   # mouvement : les tuiles où ça bouge le plus
        scores = mouvement.scores(image, toutes)
        ordre = sorted(range(len(toutes)), key=lambda i: -scores[i])
        choisies = [toutes[i] for i in ordre[:MAX_TUILES_MOUVEMENT] if scores[i] >= PIXELS_MOUVEMENT]
        # La tuile du drone en cours de confirmation est toujours regardée (même s'il fait du
        # surplace), sinon le compte de confirmation retomberait à zéro
        if cible is not None:
            t_cible = tuile_contenant(toutes, *cible.prevoir(t))
            if t_cible and t_cible not in choisies:
                choisies.append(t_cible)

    if choisies:
        images = [np.ascontiguousarray(image[y1:y2, x1:x2]) for x1, y1, x2, y2 in choisies]
        for (x1, y1, _, _), r in zip(choisies, model(images, imgsz=IMGSZ, conf=SEUIL_LOCK, verbose=False)):
            morceaux.append(boites_de(r, x1, y1))
    return fusionner(np.concatenate(morceaux)), toutes, choisies


# ================================================================ POURSUITE

def fenetre_autour(cx, cy, cote, w, h):
    """Carré de 'cote' px centré sur (cx, cy), décalé pour rester dans l'image."""
    cw, ch = min(int(cote), w), min(int(cote), h)
    x1 = int(np.clip(cx - cw / 2, 0, w - cw))
    y1 = int(np.clip(cy - ch / 2, 0, h - ch))
    return x1, y1, x1 + cw, y1 + ch


def analyser_fenetre(model, image, zone):
    """Une seule passe de YOLO, sur la zone de poursuite, en pleine résolution."""
    x1, y1, x2, y2 = zone
    # imgsz = taille de la zone (arrondie au multiple de 32 que YOLO demande), sans dépasser 640 :
    # une petite zone est analysée telle quelle, sans être agrandie pour rien
    imgsz = min(IMGSZ, int(np.ceil(max(x2 - x1, y2 - y1) / 32) * 32))
    r = model(np.ascontiguousarray(image[y1:y2, x1:x2]), imgsz=imgsz, conf=SEUIL_SUIVI, verbose=False)[0]
    return boites_de(r, x1, y1), imgsz


class Cible:
    """Ce qu'on sait du drone : position, taille, vitesse, trajectoire."""

    def __init__(self, boite, t):
        self.vx = self.vy = 0.0     # vitesse en pixels par seconde
        self.trace = deque(maxlen=60)
        self.ratees = 0             # images de suite où on ne l'a pas retrouvé
        self.placer(boite, t)

    def placer(self, boite, t):
        x1, y1, x2, y2, conf = boite[:5]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if self.trace:
            # Vitesse lissée : moitié l'ancienne, moitié la nouvelle mesure (évite les à-coups)
            dt = max(t - self.t, 1e-3)
            self.vx = 0.5 * self.vx + 0.5 * (cx - self.cx) / dt
            self.vy = 0.5 * self.vy + 0.5 * (cy - self.cy) / dt
        self.cx, self.cy, self.t = cx, cy, t
        self.boite, self.conf = (x1, y1, x2, y2), conf
        self.taille = max(x2 - x1, y2 - y1)
        self.trace.append((cx, cy))
        self.ratees = 0

    def prevoir(self, t):
        """Où le drone devrait être à l'instant t, s'il garde sa vitesse."""
        dt = min(t - self.t, 0.5)   # au-delà d'une demi-seconde, la prévision ne vaut plus rien
        return self.cx + self.vx * dt, self.cy + self.vy * dt

    def instantane(self):
        """Copie figée pour l'affichage (l'IA continue de modifier l'original pendant ce temps)."""
        return {"boite": self.boite, "conf": self.conf, "trace": list(self.trace),
                "ratees": self.ratees, "taille": self.taille, "vitesse": float(np.hypot(self.vx, self.vy))}


def choisir_veille(boites, cible, t, ecart_max):
    """En veille : le drone en cours de confirmation (le plus proche de sa position prévue),
    ou le plus sûr s'il n'y en a pas encore. None s'il est trop loin."""
    if len(boites) == 0:
        return None
    if cible is None:
        return boites[boites[:, 4].argmax()]
    px, py = cible.prevoir(t)
    d = np.hypot((boites[:, 0] + boites[:, 2]) / 2 - px, (boites[:, 1] + boites[:, 3]) / 2 - py)
    i = d.argmin()
    return boites[i] if d[i] <= ecart_max else None


def choisir_suivi(boites, cible, t):
    """En poursuite : la détection qui est notre drone, ou None.

    Elle doit être PROCHE de la position prévue et de TAILLE COMPARABLE. Sans ces deux
    règles, un autre objet de la zone (visage, lampe, reflet...) détecté à 0.4 peut
    voler le lock : le système le suit à la place du drone et ne repasse jamais en veille.
    La portée grandit un peu quand on a perdu le drone, comme la zone.
    """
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
    """Viseur de lock : 4 coins et une croix au centre."""
    l = max(int(min(x2 - x1, y2 - y1) * 0.3), 6)
    for x, y, sx, sy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (x, y), (x + sx * l, y), couleur, 2)
        cv2.line(img, (x, y), (x, y + sy * l), couleur, 2)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.line(img, (cx - l, cy), (cx + l, cy), couleur, 1)
    cv2.line(img, (cx, cy - l), (cx, cy + l), couleur, 1)


def dessiner_coins(img, x1, y1, x2, y2, couleur):
    """Rectangle discret, dessiné seulement par ses 4 coins."""
    l = max((x2 - x1) // 8, 8)
    for x, y, sx, sy in [(x1, y1, 1, 1), (x2 - 1, y1, -1, 1), (x1, y2 - 1, 1, -1), (x2 - 1, y2 - 1, -1, -1)]:
        cv2.line(img, (x, y), (x + sx * l, y), couleur, 1)
        cv2.line(img, (x, y), (x, y + sy * l), couleur, 1)


def boite_ecran(boite, k, mini=24):
    """Boîte à l'échelle de l'écran, agrandie à 'mini' px pour qu'un petit drone reste visible."""
    x1, y1, x2, y2 = boite[:4]
    cx, cy = (x1 + x2) / 2 * k, (y1 + y2) / 2 * k
    dx, dy = max((x2 - x1) * k, mini) / 2, max((y2 - y1) * k, mini) / 2
    return int(cx - dx), int(cy - dy), int(cx + dx), int(cy + dy)


def a_l_ecran(zone, k):
    return tuple(int(v * k) for v in zone)


# ================================================================ APPLICATION

class Appli:

    def __init__(self, cameras, modele):
        self.cameras = cameras
        self.model = YOLO(modele, task="detect")
        self.i_cam = None
        self.lecteur = None
        self.grille = True
        self.i_taille = TAILLES_TUILE.index(640)
        self.mode_veille = MODE_VEILLE_DEPART
        self.mouvement = DetecteurMouvement()
        self.panneau = True
        self.boutons = []
        self.clic = None
        self.verrou = threading.Lock()  # l'IA et l'interface ne modifient pas l'état en même temps
        self.actif = True
        self.vue = None                 # résultat de la dernière analyse, prêt à dessiner
        self.n_vue = 0

    # ------------------------------------------------------------ états
    # (toujours appelées avec self.verrou pris)

    def passer_en_veille(self):
        self.mode = "veille"
        self.cible = None           # en veille : le drone en cours de confirmation
        self.confirmations = 0
        self.mouvement.oublier()
        self.temps_ia = deque(maxlen=20)
        self.temps_analyse = deque(maxlen=20)

    def passer_en_poursuite(self, t):
        self.mode = "poursuite"
        self.dernier_vu = t
        self.debut_poursuite = t
        self.temps_ia = deque(maxlen=20)
        self.temps_analyse = deque(maxlen=20)
        print(f"{datetime.now():%H:%M:%S}  LOCK : drone confirmé, passage en poursuite")

    def choisir_camera(self, i):
        if i == self.i_cam and self.lecteur and self.lecteur.etat != "erreur":
            return
        if self.lecteur:
            self.lecteur.arreter()
        self.i_cam = i
        self.lecteur = Lecteur(self.cameras[i]["source"])
        self.dernier_numero = 0
        self.vue = None
        self.passer_en_veille()
        print(f"Caméra : {self.cameras[i]['nom']} ({self.cameras[i]['source']})")

    def agir(self, action):
        with self.verrou:
            if action.startswith("cam"):
                self.choisir_camera(int(action[3:]))
            elif action == "grille":
                self.grille = not self.grille
            elif action == "mode":
                i = MODES_VEILLE.index(self.mode_veille)
                self.mode_veille = MODES_VEILLE[(i + 1) % len(MODES_VEILLE)]
                self.mouvement.oublier()
            elif action == "moins":
                self.i_taille = max(0, self.i_taille - 1)
            elif action == "plus":
                self.i_taille = min(len(TAILLES_TUILE) - 1, self.i_taille + 1)
            elif action == "veille":
                self.passer_en_veille()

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

    def analyser(self):
        """Analyse la dernière image selon le mode. Renvoie False s'il n'y a pas de nouvelle image."""
        image, numero = self.lecteur.lire()
        if image is None or numero == self.dernier_numero:
            return False
        self.dernier_numero = numero
        t = time.perf_counter()
        h, w = image.shape[:2]
        toutes, choisies, zone, imgsz = [], [], None, None

        if self.mode == "veille":
            boites, toutes, choisies = analyser_veille(self.model, image, TAILLES_TUILE[self.i_taille],
                                                       self.mode_veille, self.mouvement, self.cible, t)
            ecart = max(ECART_MAX * np.hypot(w, h), 3 * self.cible.taille if self.cible else 0)
            b = choisir_veille(boites, self.cible, t, ecart)
            if b is None:
                # Rien, ou un objet trop loin du candidat : on recommence le compte à zéro
                self.cible = Cible(boites[boites[:, 4].argmax()], t) if len(boites) else None
                self.confirmations = 1 if len(boites) else 0
            else:
                if self.cible is None:
                    self.cible = Cible(b, t)
                else:
                    self.cible.placer(b, t)
                self.confirmations += 1
            mode_image, confirmations = "veille", self.confirmations
            cible = self.cible.instantane() if self.cible else None
            if self.confirmations >= IMAGES_LOCK:
                self.passer_en_poursuite(t)

        else:   # poursuite
            c = self.cible
            px, py = c.prevoir(t)
            cote = max(FENETRE_SUIVI, MARGE_DRONE * c.taille) * AGRANDISSEMENT ** min(c.ratees, 10)
            zone = fenetre_autour(px, py, cote, w, h)
            boites, imgsz = analyser_fenetre(self.model, image, zone)
            b = choisir_suivi(boites, c, t)
            if b is not None:
                c.placer(b, t)
                self.dernier_vu = t
            else:
                c.ratees += 1
            mode_image, confirmations, cible = "poursuite", 0, c.instantane()
            perdu, depuis = t - self.dernier_vu, t - self.debut_poursuite
            if perdu > DELAI_PERTE:
                print(f"{datetime.now():%H:%M:%S}  Drone perdu depuis {DELAI_PERTE:g} s : retour en veille")
                self.passer_en_veille()

        fin = time.perf_counter()
        self.temps_analyse.append((fin - t) * 1000)
        self.temps_ia.append(fin)
        ti = self.temps_ia
        # Tout ce qu'il faut pour dessiner, figé au moment de l'analyse
        self.vue = {
            "taille": (w, h), "mode": mode_image, "boites": boites, "cible": cible,
            "confirmations": confirmations, "toutes": toutes, "choisies": choisies,
            "zone": zone, "imgsz": imgsz,
            "perdu": perdu if mode_image == "poursuite" else 0,
            "depuis": depuis if mode_image == "poursuite" else 0,
            "analyse": sum(self.temps_analyse) / len(self.temps_analyse),
            "fps_ia": (len(ti) - 1) / (ti[-1] - ti[0]) if len(ti) > 1 and ti[-1] > ti[0] else 0.0,
        }
        self.n_vue += 1
        return True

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
            boutons.append((f"{i + 1} {cam['nom']}", f"cam{i}", couleur))
        boutons += [
            None,
            (f"M  Veille : {self.mode_veille}", "mode", bleu),
            ("G  Zones", "grille", bleu if self.grille else gris),
            ("-", "moins", gris),
            (f"{TAILLES_TUILE[self.i_taille]} px", None, (40, 40, 40)),
            ("+", "plus", gris),
            None,
            ("R  Lacher", "veille", ROUGE if mode == "poursuite" else gris),
        ]
        self.boutons, x = [], 6
        for b in boutons:
            if b is None:
                x += 16
                continue
            libelle, action, couleur = b
            largeur = cv2.getTextSize(libelle, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 18
            cv2.rectangle(barre, (x, 6), (x + largeur, HAUTEUR_BARRE - 6), couleur, -1)
            texte(barre, libelle, x + 9, HAUTEUR_BARRE // 2 + 5, 0.5)
            self.boutons.append((x, x + largeur, action))
            x += largeur + 5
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
                      "Sinon, essaie un autre numero : --action4 0 (ou --webcam 1)",
                      "Clique de nouveau sur le bouton pour reessayer."]
        elif etat == "erreur":
            lignes = [f"{cam['nom']} injoignable : {source}",
                      "Le PC et l'ESP32 sont-ils sur le meme Wi-Fi ?",
                      "L'IP s'affiche dans le moniteur serie Arduino au demarrage.",
                      "Lancer avec : python detect_poursuite.py --camera 3 --esp32 ADRESSE_IP"]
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
        k = LARGEUR_FENETRE / w
        ecran = cv2.resize(image, (LARGEUR_FENETRE, round(h * k)),
                           interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        couleur = VERT if mode == "veille" else ROUGE

        if vue and vue["taille"] == (w, h):
            c = vue["cible"]
            if mode == "veille":
                if self.grille:
                    for t in vue["toutes"]:
                        x1, y1, x2, y2 = a_l_ecran(t, k)
                        cv2.rectangle(ecran, (x1, y1), (x2 - 1, y2 - 1), (90, 90, 90), 1)
                    for t in vue["choisies"]:   # les tuiles réellement analysées
                        dessiner_coins(ecran, *a_l_ecran(t, k), VERT)
                for b in vue["boites"]:
                    x1, y1, x2, y2 = boite_ecran(b, k, 16)
                    cv2.rectangle(ecran, (x1, y1), (x2, y2), VERT, 1)
                if c is not None and vue["confirmations"] > 0:
                    x1, y1, x2, y2 = boite_ecran(c["boite"], k)
                    dessiner_viseur(ecran, x1, y1, x2, y2, VERT)
                    texte(ecran, f"{vue['confirmations']}/{IMAGES_LOCK}  {c['conf']:.2f}",
                          x1, max(y1 - 8, 14), 0.6, VERT, 2)
            else:
                if self.grille:
                    zx1, zy1, zx2, zy2 = a_l_ecran(vue["zone"], k)
                    dessiner_coins(ecran, zx1, zy1, zx2, zy2, GRIS)
                    texte(ecran, "zone analysee", zx1 + 4, zy1 + 14, 0.4, GRIS)
                pts = np.array([(int(x * k), int(y * k)) for x, y in c["trace"]], np.int32)
                cv2.polylines(ecran, [pts], False, ROUGE, 2)
                x1, y1, x2, y2 = boite_ecran(c["boite"], k)
                dessiner_viseur(ecran, x1, y1, x2, y2, ROUGE)
                etiquette = f"LOCK {c['conf']:.2f}" if c["ratees"] == 0 else "LOCK - recherche..."
                texte(ecran, etiquette, x1, max(y1 - 8, 14), 0.6, ROUGE, 2)

        # Cadre et badge de couleur : vert = veille, rouge = poursuite
        cv2.rectangle(ecran, (0, 0), (ecran.shape[1] - 1, ecran.shape[0] - 1), couleur, 6)
        if mode == "veille":
            n = vue["confirmations"] if vue else 0
            badge = f"VEILLE   {n}/{IMAGES_LOCK}" if n else "VEILLE"
        else:
            badge = "LOCK  -  POURSUITE"
        (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        bx = ecran.shape[1] - tw - 40
        cv2.rectangle(ecran, (bx, 14), (bx + tw + 24, 14 + th + 20), couleur, -1)
        texte(ecran, badge, bx + 12, 14 + th + 10, 0.9, (255, 255, 255), 2)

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
        ]
        if vue is None:
            lignes.append("Premiere analyse en cours...")
        elif vue["mode"] == "veille":
            avec = min(IMGSZ / w, IMGSZ / h)
            if vue["toutes"]:
                x1, y1, x2, y2 = vue["toutes"][0]
                avec = min(IMGSZ / (x2 - x1), IMGSZ / (y2 - y1))
            lignes += [
                f"-- VEILLE : mode {self.mode_veille}",
                (f"{len(vue['choisies'])} tuile(s) analysee(s) sur {len(vue['toutes'])}"
                 f" + image entiere" if vue["toutes"] else "Image entiere seulement"),
                (f"Drone de 20 px vu par YOLO : {20 * min(IMGSZ / w, IMGSZ / h):.0f} px"
                 f" (image entiere), {20 * avec:.0f} px (tuiles)" if vue["toutes"]
                 else f"Drone de 20 px vu par YOLO : {20 * avec:.0f} px"),
                f"Lock : {vue['confirmations']}/{IMAGES_LOCK} images a {SEUIL_LOCK} ou plus",
            ]
        else:
            c, zone = vue["cible"], vue["zone"]
            lignes += [
                "-- POURSUITE",
                f"Zone analysee : {zone[2] - zone[0]}x{zone[3] - zone[1]} px, imgsz {vue['imgsz']}",
                f"Drone : {c['taille']:.0f} px   vitesse : {c['vitesse']:.0f} px/s",
                f"Suivi depuis : {vue['depuis']:.1f} s",
                (f"Perdu depuis : {vue['perdu']:.1f} s / {DELAI_PERTE:g} s" if c["ratees"]
                 else f"Seuil de suivi : {SEUIL_SUIVI}"),
            ]
        if vue:
            lignes += ["-- IA", f"Analyse : {vue['analyse']:.0f} ms par image   FPS IA : {vue['fps_ia']:.1f}"]

        taille, interligne = 0.5, 20
        largeur = max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, taille, 1)[0][0] for l in lignes) + 20
        hauteur = interligne * len(lignes) + 12
        y0 = ecran.shape[0] - hauteur - 6
        zone_panneau = ecran[y0:ecran.shape[0] - 6, 6:6 + largeur]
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
                   ord("m"): "mode", ord("g"): "grille", ord("r"): "veille",
                   ord("-"): "moins", ord("+"): "plus", ord("="): "plus"}

        deja_affiche, a_redessiner = None, True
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
            if touche == ord("p"):
                nom = f"capture_poursuite_{datetime.now():%Y%m%d_%H%M%S}.jpg"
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
    p = argparse.ArgumentParser(description="Veille puis poursuite automatique d'un drone.")
    p.add_argument("--webcam", help="numéro USB de la webcam du PC (défaut : 0)")
    p.add_argument("--action4", help="numéro USB de la DJI Action 4 (défaut : 1)")
    p.add_argument("--esp32", help="adresse IP de l'ESP32-CAM, ex. 192.168.1.42")
    p.add_argument("--camera", type=int, default=1, choices=[1, 2, 3], help="caméra au démarrage")
    p.add_argument("--modele", default="best_1h.pt")
    args = p.parse_args()

    cameras = [dict(c) for c in CAMERAS]
    for i, valeur in enumerate([args.webcam, args.action4, args.esp32]):
        if valeur is not None:
            cameras[i]["source"] = valeur
    for c in cameras:
        c["source"] = vers_source(c["source"])

    Appli(cameras, args.modele).lancer(args.camera - 1)


if __name__ == "__main__":
    main()
