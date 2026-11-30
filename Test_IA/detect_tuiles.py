"""Détection de drones PAR TUILES, avec choix de la caméra en un clic.

Pourquoi des tuiles ? YOLO travaille sur des images de 640 px. Une image Full HD
(1920x1080) est donc réduite 3 fois avant d'être analysée : un drone de 20 px
n'en fait plus que 7, et le modèle ne le voit plus. Ici, l'image est découpée en
carrés de 640 px qui se chevauchent un peu ; chaque carré est analysé à sa vraie
résolution, puis les détections sont recollées sur l'image entière.

Lancer (dans Test_IA, à côté de best_1h.pt) :
    python detect_tuiles.py
    python detect_tuiles.py --esp32 192.168.1.42    # IP affichée par l'ESP32 au démarrage
    python detect_tuiles.py --action4 2             # si l'Action 4 n'est pas la caméra n°1

Tout se fait à la souris avec les boutons en haut de la fenêtre, ou au clavier :
    1 / 2 / 3 = changer de caméra (sur AZERTY, & é " marchent aussi)
    t = tuiles oui/non (pour comparer)     g = grille des tuiles
    s = suivi (un numéro par drone)        + / - = taille des tuiles
    h = cacher le panneau    p = capture d'écran    q = quitter
"""

import argparse
import platform
import threading
import time
from collections import deque
from datetime import datetime
from types import SimpleNamespace

import cv2
import numpy as np
from ultralytics import YOLO

# ================================================================ RÉGLAGES

# Les 3 caméras du projet. "source" = numéro USB, ou adresse IP de l'ESP32-CAM.
# Les options --webcam, --action4 et --esp32 remplacent ces valeurs sans toucher au code.
CAMERAS = [
    {"nom": "Webcam PC", "source": 0},
    {"nom": "DJI Action 4", "source": 1},
    {"nom": "ESP32-CAM", "source": "192.168.1.42"},
]

IMGSZ = 640                          # taille des images vues par YOLO (= taille d'entraînement)
TAILLES_TUILE = [320, 480, 640, 960]  # + / - pour changer ; 640 au démarrage
RECOUVREMENT = 0.2                   # chevauchement des tuiles : un drone n'est jamais coupé partout
CONF_MIN = 0.1                       # YOLO garde tout à partir de là (le suivi aime les détections faibles)
FUSION = 0.5                         # deux boîtes qui se recouvrent à plus de 50 % = le même drone
LARGEUR_FENETRE = 1280               # largeur de la fenêtre à l'écran, en pixels
HAUTEUR_BARRE = 44                   # hauteur de la barre de boutons
FENETRE = "MultiVisio - tuiles"

# Sous Windows, DirectShow permet de choisir la résolution de façon fiable
BACKEND = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY


# ================================================================ CAMÉRAS

def vers_source(valeur):
    """'1' -> caméra USB n°1 ; '192.168.1.42' -> flux de l'ESP32-CAM
    (exemple Arduino CameraWebServer : port 81, chemin /stream)."""
    if isinstance(valeur, int) or str(valeur).isdigit():
        return int(valeur)
    if "://" not in valeur:
        return f"http://{valeur}:81/stream"
    return valeur


def ouvrir_camera(source, largeur=1920, hauteur=1080):
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, BACKEND)
        if cap.isOpened():
            # MJPG d'abord, sinon beaucoup de caméras USB restent en basse résolution
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, largeur)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, hauteur)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        # Flux Wi-Fi : la résolution se règle sur la page web de l'ESP32
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        return None
    ok, _ = cap.read()
    if not ok:
        cap.release()
        return None
    return cap


class Lecteur:
    """Ouvre puis lit une caméra dans un fil séparé.

    L'ouverture peut prendre plusieurs secondes (surtout l'ESP32 en Wi-Fi) :
    comme elle se fait à part, la fenêtre ne se fige pas pendant ce temps.
    On ne garde que la dernière image : l'IA prend toujours la plus récente.
    """

    def __init__(self, source):
        self.source = source
        self.etat = "connexion"      # connexion, ok, reconnexion ou erreur
        self.image = None
        self.numero = 0
        self.temps = deque(maxlen=30)
        self.actif = True
        self.verrou = threading.Lock()
        self.fil = threading.Thread(target=self._boucle, daemon=True)
        self.fil.start()

    def _boucle(self):
        cap = ouvrir_camera(self.source)
        if cap is None:
            self.etat = "erreur"
            return
        self.etat = "ok"
        while self.actif:
            ok, image = cap.read()
            if not ok:
                if isinstance(self.source, str):
                    # Flux Wi-Fi coupé : on réessaie toutes les 2 s au lieu d'abandonner
                    self.etat = "reconnexion"
                    cap.release()
                    time.sleep(2)
                    cap = cv2.VideoCapture(self.source)
                    continue
                self.etat = "erreur"
                break
            self.etat = "ok"
            with self.verrou:
                self.image = image
                self.numero += 1
                self.temps.append(time.perf_counter())
        cap.release()   # libérée par le fil lui-même : pas de conflit avec cap.read()

    def lire(self):
        with self.verrou:
            return self.image, self.numero

    def fps(self):
        t = list(self.temps)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0

    def arreter(self):
        self.actif = False
        self.fil.join(timeout=1.5)   # laisse le temps de libérer la caméra USB


# ================================================================ TUILES

def positions(longueur, tuile):
    """Départs des tuiles le long d'un côté : répartis régulièrement, avec au moins
    RECOUVREMENT de chevauchement, la dernière tuile touchant le bord."""
    if longueur <= tuile:
        return [0]
    pas = tuile * (1 - RECOUVREMENT)
    n = int(np.ceil((longueur - tuile) / pas)) + 1
    return [round(i * (longueur - tuile) / (n - 1)) for i in range(n)]


def decouper(largeur, hauteur, tuile):
    """Liste des tuiles (x1, y1, x2, y2) qui couvrent toute l'image."""
    tl, th = min(tuile, largeur), min(tuile, hauteur)
    return [(x, y, x + tl, y + th)
            for y in positions(hauteur, th)
            for x in positions(largeur, tl)]


def fusionner(boites):
    """Supprime les doublons : un drone vu par deux tuiles qui se chevauchent,
    ou par une tuile et par la passe globale, ne doit compter qu'une fois.

    On compare l'intersection à la PLUS PETITE des deux boîtes (et pas à leur
    union) : un drone coupé au bord d'une tuile donne une petite boîte incluse
    dans la grande, et elle doit quand même être fusionnée.
    """
    if len(boites) == 0:
        return boites
    boites = boites[boites[:, 4].argsort()[::-1]]        # la plus sûre d'abord
    aires = (boites[:, 2] - boites[:, 0]) * (boites[:, 3] - boites[:, 1])
    gardees, restantes = [], np.arange(len(boites))
    while len(restantes):
        i, autres = restantes[0], restantes[1:]
        gardees.append(i)
        x1 = np.maximum(boites[i, 0], boites[autres, 0])
        y1 = np.maximum(boites[i, 1], boites[autres, 1])
        x2 = np.minimum(boites[i, 2], boites[autres, 2])
        y2 = np.minimum(boites[i, 3], boites[autres, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        recouvrement = inter / np.maximum(np.minimum(aires[i], aires[autres]), 1e-6)
        restantes = autres[recouvrement < FUSION]
    return boites[gardees]


def detecter(model, image, avec_tuiles, tuile):
    """Renvoie les boîtes (x1, y1, x2, y2, confiance, classe) et les tuiles utilisées."""
    h, w = image.shape[:2]

    # 1) Passe globale sur l'image entière réduite : attrape les drones proches,
    #    trop gros pour tenir dans une seule tuile.
    r = model(image, imgsz=IMGSZ, conf=CONF_MIN, verbose=False)[0]
    morceaux = [r.boxes.data.cpu().numpy()[:, :6]]

    # 2) Une passe par tuile, à pleine résolution, toutes envoyées d'un coup (batch).
    tuiles = decouper(w, h, tuile) if avec_tuiles else []
    if tuiles == [(0, 0, w, h)]:
        tuiles = []     # une seule tuile = toute l'image : identique à la passe globale
    if tuiles:
        images = [np.ascontiguousarray(image[y1:y2, x1:x2]) for x1, y1, x2, y2 in tuiles]
        resultats = model(images, imgsz=IMGSZ, conf=CONF_MIN, verbose=False)
        for (x1, y1, _, _), r in zip(tuiles, resultats):
            b = r.boxes.data.cpu().numpy()[:, :6].copy()
            b[:, [0, 2]] += x1      # on replace la boîte dans l'image entière
            b[:, [1, 3]] += y1
            morceaux.append(b)
    return fusionner(np.concatenate(morceaux)), tuiles


# ================================================================ SUIVI

class Suivi:
    """Suivi ByteTrack branché à la main.

    model.track() ne marche pas avec les tuiles : il ne voit qu'une image à la
    fois. On donne donc directement au tracker nos boîtes déjà fusionnées.
    """

    def __init__(self, conf, fps=30):
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker
        self.Boxes = Boxes
        reglages = SimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=conf,     # détections sûres : associées en premier
            track_low_thresh=CONF_MIN,  # détections faibles : servent à ne pas perdre un drone
            new_track_thresh=conf,      # il faut être sûr pour créer un nouveau drone
            track_buffer=60,            # un drone perdu est gardé environ 2 s
            match_thresh=0.8,
            fuse_score=True,
        )
        self.tracker = BYTETracker(reglages, frame_rate=fps)
        self.traces = {}    # numéro du drone -> ses dernières positions
        self.vu = {}        # numéro du drone -> dernière image où il était là
        self.n = 0

    def mettre_a_jour(self, boites, image):
        """Renvoie des lignes (x1, y1, x2, y2, numéro, confiance)."""
        self.n += 1
        pistes = np.zeros((0, 6))
        if len(boites):
            res = np.asarray(self.tracker.update(self.Boxes(boites, image.shape[:2]), image),
                             dtype=float)
            if len(res):
                pistes = res[:, :6]
        for x1, y1, x2, y2, num, _ in pistes:
            num = int(num)
            self.traces.setdefault(num, deque(maxlen=40)).append((int((x1 + x2) / 2),
                                                                  int((y1 + y2) / 2)))
            self.vu[num] = self.n
        for num in [k for k, v in self.vu.items() if self.n - v > 60]:
            del self.vu[num]
            self.traces.pop(num, None)
        return pistes


# ================================================================ INTERFACE

COULEURS = [(0, 255, 0), (255, 128, 0), (0, 200, 255), (255, 0, 255),
            (0, 128, 255), (255, 255, 0), (128, 0, 255), (0, 255, 255)]


def texte(img, t, x, y, taille=0.5, couleur=(255, 255, 255), epaisseur=1):
    cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, taille, couleur, epaisseur, cv2.LINE_AA)


class Appli:

    def __init__(self, cameras, modele, conf):
        self.cameras = cameras
        self.modele = modele
        self.model = YOLO(modele, task="detect")
        self.conf = conf
        self.i_cam = None
        self.lecteur = None
        self.tuiles = True
        self.grille = True
        self.suivi_actif = False
        self.suivi = None
        self.i_taille = TAILLES_TUILE.index(640)
        self.panneau = True
        self.message = ""
        self.boutons = []   # (x1, x2, action) des boutons dessinés dans la barre
        self.clic = None

    # ------------------------------------------------------------ actions

    def choisir_camera(self, i):
        if i == self.i_cam and self.lecteur and self.lecteur.etat != "erreur":
            return      # déjà dessus (un nouveau clic sur une caméra en erreur = réessayer)
        if self.lecteur:
            self.lecteur.arreter()
        self.i_cam = i
        self.lecteur = Lecteur(self.cameras[i]["source"])
        self.dernier_numero = 0
        self.vue = None     # dernier résultat : (image, boîtes, tuiles, pistes)
        self.temps_ia = deque(maxlen=20)
        self.temps_infer = deque(maxlen=20)
        self.activer_suivi(self.suivi_actif)    # nouvelle caméra = numéros remis à zéro
        print(f"Caméra : {self.cameras[i]['nom']} ({self.cameras[i]['source']})")

    def activer_suivi(self, oui):
        self.suivi_actif, self.suivi, self.message = oui, None, ""
        if oui:
            try:
                self.suivi = Suivi(self.conf)
            except Exception as e:
                self.suivi_actif = False
                self.message = f"Suivi indisponible : {e}"
                print(self.message)

    def agir(self, action):
        if action.startswith("cam"):
            self.choisir_camera(int(action[3:]))
        elif action == "tuiles":
            self.tuiles = not self.tuiles
        elif action == "grille":
            self.grille = not self.grille
        elif action == "suivi":
            self.activer_suivi(not self.suivi_actif)
        elif action == "moins":
            self.i_taille = max(0, self.i_taille - 1)
        elif action == "plus":
            self.i_taille = min(len(TAILLES_TUILE) - 1, self.i_taille + 1)

    def souris(self, evenement, x, y, *_):
        if evenement == cv2.EVENT_LBUTTONDOWN and y < HAUTEUR_BARRE:
            for x1, x2, action in self.boutons:
                if x1 <= x <= x2 and action:
                    self.clic = action

    # ------------------------------------------------------------ analyse

    def analyser(self):
        """Analyse la dernière image de la caméra. Renvoie False s'il n'y en a pas de nouvelle."""
        image, numero = self.lecteur.lire()
        if image is None or numero == self.dernier_numero:
            return False
        self.dernier_numero = numero

        t0 = time.perf_counter()
        boites, tuiles = detecter(self.model, image, self.tuiles, TAILLES_TUILE[self.i_taille])
        pistes = None
        if self.suivi_actif and self.suivi:
            try:
                pistes = self.suivi.mettre_a_jour(boites, image)
            except Exception as e:
                self.activer_suivi(False)
                self.message = f"Suivi arrete : {e}"
                print(self.message)
        self.temps_infer.append((time.perf_counter() - t0) * 1000)
        self.temps_ia.append(time.perf_counter())

        self.vue = (image, boites[boites[:, 4] >= self.conf], tuiles, pistes)
        return True

    # ------------------------------------------------------------ dessin

    def dessiner_barre(self):
        barre = np.full((HAUTEUR_BARRE, LARGEUR_FENETRE, 3), 40, np.uint8)
        gris, vert, orange, rouge, bleu = (90, 90, 90), (0, 150, 0), (0, 140, 255), (0, 0, 200), (180, 110, 0)
        etat = self.lecteur.etat if self.lecteur else ""
        boutons = []
        for i, cam in enumerate(self.cameras):
            couleur = gris
            if i == self.i_cam:
                couleur = {"ok": vert, "erreur": rouge}.get(etat, orange)
            boutons.append((f"{i + 1}  {cam['nom']}", f"cam{i}", couleur))
        boutons.append(None)    # espace entre les caméras et les options
        boutons += [
            ("T  Tuiles", "tuiles", bleu if self.tuiles else gris),
            ("G  Grille", "grille", bleu if self.grille else gris),
            ("S  Suivi", "suivi", bleu if self.suivi_actif else gris),
            ("-", "moins", gris),
            (f"{TAILLES_TUILE[self.i_taille]} px", None, (40, 40, 40)),
            ("+", "plus", gris),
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
        """Écran noir avec un message quand il n'y a pas (encore) d'image."""
        ecran = np.zeros((LARGEUR_FENETRE * 9 // 16, LARGEUR_FENETRE, 3), np.uint8)
        cam = self.cameras[self.i_cam]
        source = cam["source"]
        if self.lecteur.etat == "connexion":
            lignes = [f"Connexion a {cam['nom']}..."]
            if isinstance(source, str):
                lignes.append("(en Wi-Fi, cela peut prendre jusqu'a 30 s)")
        elif self.lecteur.etat == "erreur" and isinstance(source, int):
            lignes = [f"{cam['nom']} : camera USB n.{source} introuvable.",
                      "Action 4 : est-elle branchee et en mode Webcam ?",
                      "Sinon, essaie un autre numero : --action4 2 (ou --webcam 1)",
                      "Clique de nouveau sur le bouton pour reessayer."]
        elif self.lecteur.etat == "erreur":
            lignes = [f"{cam['nom']} injoignable : {source}",
                      "Le PC et l'ESP32 sont-ils sur le meme Wi-Fi ?",
                      "L'IP s'affiche dans le moniteur serie Arduino au demarrage.",
                      "Lancer avec : python detect_tuiles.py --esp32 ADRESSE_IP"]
        else:
            lignes = ["Analyse de la premiere image..."]
        for i, l in enumerate(lignes):
            texte(ecran, l, 40, ecran.shape[0] // 2 - 30 + i * 32, 0.7,
                  (0, 0, 255) if self.lecteur.etat == "erreur" else (255, 255, 255), 2)
        return ecran

    def dessiner(self):
        if self.vue is None:
            return np.vstack([self.dessiner_barre(), self.ecran_attente()])

        image, boites, tuiles, pistes = self.vue
        h, w = image.shape[:2]
        k = LARGEUR_FENETRE / w     # échelle image -> écran
        ecran = cv2.resize(image, (LARGEUR_FENETRE, round(h * k)),
                           interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)

        if self.grille:
            for i, (x1, y1, x2, y2) in enumerate(tuiles):
                couleur = (255, 255, 0) if i % 2 == 0 else (255, 0, 255)
                cv2.rectangle(ecran, (int(x1 * k), int(y1 * k)), (int(x2 * k) - 1, int(y2 * k) - 1),
                              couleur, 1)

        # Les boîtes : avec le suivi, une couleur et un numéro par drone
        if pistes is not None:
            for num, trace in self.suivi.traces.items():
                pts = np.array([(int(x * k), int(y * k)) for x, y in trace], np.int32)
                cv2.polylines(ecran, [pts], False, COULEURS[num % len(COULEURS)], 2)
            a_dessiner = [(p[:4], f"#{int(p[4])} {p[5]:.2f}", COULEURS[int(p[4]) % len(COULEURS)])
                          for p in pistes]
        else:
            a_dessiner = [(b[:4], f"drone {b[4]:.2f}", (0, 255, 0)) for b in boites]
        for (x1, y1, x2, y2), etiquette, couleur in a_dessiner:
            # Boîte agrandie à 16 px minimum à l'écran : sinon un petit drone est invisible
            cx, cy = (x1 + x2) / 2 * k, (y1 + y2) / 2 * k
            dx, dy = max((x2 - x1) * k, 16) / 2, max((y2 - y1) * k, 16) / 2
            cv2.rectangle(ecran, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), couleur, 2)
            texte(ecran, etiquette, int(cx - dx), max(int(cy - dy) - 6, 14), 0.55, couleur, 2)

        etat = self.lecteur.etat
        if etat in ("reconnexion", "erreur"):
            texte(ecran, "FLUX COUPE - reconnexion..." if etat == "reconnexion" else "CAMERA DECONNECTEE",
                  20, ecran.shape[0] - 20, 0.8, (0, 0, 255), 2)
        if self.panneau:
            self.dessiner_panneau(ecran, w, h, boites, tuiles, pistes)
        return np.vstack([self.dessiner_barre(), ecran])

    def dessiner_panneau(self, ecran, w, h, boites, tuiles, pistes):
        # Taille apparente d'un drone de 20 px pour YOLO, sans et avec tuiles
        sans = min(IMGSZ / w, IMGSZ / h)
        avec = min(IMGSZ / (tuiles[0][2] - tuiles[0][0]), IMGSZ / (tuiles[0][3] - tuiles[0][1])) if tuiles else sans
        infer = sum(self.temps_infer) / len(self.temps_infer) if self.temps_infer else 0
        t = self.temps_ia
        fps_ia = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0
        nb = len(pistes) if pistes is not None else len(boites)
        conf_max = f"{boites[:, 4].max():.2f}" if len(boites) else "-"

        lignes = [
            f"-- CAMERA : {self.cameras[self.i_cam]['nom']}",
            f"Resolution : {w}x{h}   FPS camera : {self.lecteur.fps():.1f}",
            "-- TUILES",
            (f"{len(tuiles)} tuiles de {TAILLES_TUILE[self.i_taille]} px + 1 passe globale"
             if tuiles else "Non : image entiere seulement"),
            f"Drone de 20 px vu par YOLO : {20 * sans:.0f} px sans tuiles, {20 * avec:.0f} px avec",
            "-- IA",
            f"Analyse : {infer:.0f} ms par image   FPS IA : {fps_ia:.1f}",
            f"{'Drones suivis' if pistes is not None else 'Drones'} : {nb}   conf max : {conf_max}",
        ]
        if self.message:
            lignes.append(self.message[:70])

        taille, interligne = 0.5, 20
        largeur = max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, taille, 1)[0][0] for l in lignes) + 20
        hauteur = interligne * len(lignes) + 12
        y0 = ecran.shape[0] - hauteur
        zone = ecran[y0:, :largeur]
        zone[:] = (zone * 0.4).astype(np.uint8)     # fond assombri, semi-transparent
        for i, l in enumerate(lignes):
            texte(ecran, l, 10, y0 + 20 + i * interligne, taille,
                  (0, 255, 255) if l.startswith("--") else (255, 255, 255))

    # ------------------------------------------------------------ boucle principale

    def lancer(self, i_depart):
        cv2.namedWindow(FENETRE, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(FENETRE, self.souris)
        self.choisir_camera(i_depart)

        touches = {ord("1"): "cam0", ord("&"): "cam0",
                   ord("2"): "cam1", 233: "cam1",           # 233 = é
                   ord("3"): "cam2", ord('"'): "cam2",
                   ord("t"): "tuiles", ord("g"): "grille", ord("s"): "suivi",
                   ord("-"): "moins", ord("+"): "plus", ord("="): "plus"}

        while True:
            nouvelle = self.analyser()
            ecran = self.dessiner()
            cv2.imshow(FENETRE, ecran)
            touche = cv2.waitKey(1 if nouvelle else 20) & 0xFF

            if touche == ord("q"):
                break
            if touche == ord("h"):
                self.panneau = not self.panneau
            if touche == ord("p"):
                nom = f"capture_tuiles_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(nom, ecran)
                print(f"Capture enregistrée : {nom}")
            if touche in touches:
                self.agir(touches[touche])
            if self.clic:
                self.agir(self.clic)
                self.clic = None
            if cv2.getWindowProperty(FENETRE, cv2.WND_PROP_VISIBLE) < 1:
                break   # fenêtre fermée avec la croix

        self.lecteur.arreter()
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="Détection de drones par tuiles, 3 caméras.")
    p.add_argument("--webcam", help="numéro USB de la webcam du PC (défaut : 0)")
    p.add_argument("--action4", help="numéro USB de la DJI Action 4 (défaut : 1)")
    p.add_argument("--esp32", help="adresse IP de l'ESP32-CAM, ex. 192.168.1.42")
    p.add_argument("--camera", type=int, default=1, choices=[1, 2, 3], help="caméra au démarrage")
    p.add_argument("--modele", default="best_1h.pt")
    p.add_argument("--conf", type=float, default=0.4, help="seuil de confiance affiché")
    args = p.parse_args()

    cameras = [dict(c) for c in CAMERAS]
    for i, valeur in enumerate([args.webcam, args.action4, args.esp32]):
        if valeur is not None:
            cameras[i]["source"] = valeur
    for c in cameras:
        c["source"] = vers_source(c["source"])

    Appli(cameras, args.modele, args.conf).lancer(args.camera - 1)


if __name__ == "__main__":
    main()
