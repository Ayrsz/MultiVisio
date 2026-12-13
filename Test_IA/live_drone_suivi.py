import os
# À définir AVANT d'importer cv2 : demande à FFmpeg de ne pas bufferiser le flux
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "fflags;nobuffer|flags;low_delay")

import cv2
import time
import threading
import numpy as np
from collections import deque
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

# Capture le flux dans un thread séparé (toujours la dernière image dispo),
# puis sur la dernière image : YOLO + filtre de mouvement + secours + SUIVI.
# Enregistre :
#   - la vidéo brute : TOUTES les images reçues, à la bonne vitesse
#   - la vidéo annotée : les images traitées par l'IA, à la bonne vitesse
#
# Code couleur (DEBUG_BOITES = True) :
#   vert    = détection YOLO validée par le mouvement
#   rouge   = détection YOLO rejetée (rien ne bouge dans la boîte)
#   bleu    = drone retrouvé par le secours, confirmé sur plusieurs images
#   orange  = candidat du secours en attente de confirmation
#   jaune   = tache de mouvement testée par le secours, rien trouvé
#   magenta = SUIVI : boîte + numéro + trajectoire du drone
#             (cercle "estime" = drone perdu, position prédite par le filtre de Kalman)

# ---------- RÉGLAGES ----------
MODEL = "bestmatheus.pt"
SOURCE = "http://10.249.34.130:81/stream"   # ou 0 pour la webcam du PC
CONF = 0.7                # bas : c'est le filtre de mouvement qui élimine les faux positifs
IMGSZ = 640                 # baisser (ex: 416) pour aller plus vite
FPS_ENREG = 15              # cadence des vidéos enregistrées (lecture à vitesse réelle)
ENREGISTRER_BRUT = True
ENREGISTRER_ANNOTE = True
AFFICHER_MASQUE = False     # True = fenêtre séparée avec le masque de mouvement (pour régler)
DEBUG_BOITES = True         # False = n'afficher que le suivi (image propre)

# Filtre de mouvement
UTILISER_FILTRE = False
HISTORY = 200               # mémoire du fond, en images TRAITÉES (pas en secondes)
VAR_THRESHOLD = 40          # sensibilité de MOG2 (plus bas = plus sensible, plus de bruit)
WARMUP = 30                 # images au début où le fond n'est pas encore appris (pas de filtrage ni de suivi)
MARGE = 10                  # pixels ajoutés autour de la boîte
SEUIL_MOUVEMENT = 0.03      # part minimale de pixels en mouvement dans la boîte (3 %)

# Secours
SECOURS = False
AIRE_MIN, AIRE_MAX = 20, 3000   # taille (en pixels²) d'une tache de mouvement plausible pour un drone
TAILLE_CROP = 160               # côté de la zone découpée autour de la tache
CONF_SECOURS = 0.30             # seuil de YOLO sur la zone agrandie (monter si trop de bleu)
MAX_TACHES = 2                  # on ne teste que les plus grosses taches (en live, rester bas)
CONFIRMATION = 3                # une boîte bleue n'apparaît qu'après N images consécutives au même endroit
DIST_MAX = 50                   # distance max (pixels) entre deux images pour parler du même objet
TAILLE_BOITE_MAX = 0.6          # rejette une boîte qui remplit plus de 60 % du crop

# Suivi
SUIVI = True
MIN_HITS = 3                # nombre de détections avant de confirmer une cible (et lui donner un numéro)
MAX_MANQUE = 15             # images traitées sans détection avant d'abandonner une cible
DIST_ASSOC = 120            # distance max (pixels) entre la position prédite et une détection
TRAJ_LONGUEUR = 40          # nombre de points de la trajectoire affichée
# ------------------------------

model = YOLO(MODEL)
# Si tu as une carte NVIDIA : model.to("cuda") et ajoute half=True dans model(...)

dossier = Path("enregistrements")
dossier.mkdir(exist_ok=True)
horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")


class TimedWriter:
    """VideoWriter qui suit l'horloge réelle : duplique/saute des images
    pour que la vidéo dure exactement le temps réel, même si le flux est irrégulier."""

    def __init__(self, path, fps, size):
        self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.fps, self.t0, self.n = fps, None, 0

    def write(self, frame, t):
        if self.t0 is None:
            self.t0 = t
        due = int((t - self.t0) * self.fps) + 1
        while self.n < due:
            self.w.write(frame)
            self.n += 1

    def release(self):
        self.w.release()


class Grabber(threading.Thread):
    """Lit le flux en continu pour que le buffer ne se remplisse jamais."""

    def __init__(self, source):
        super().__init__(daemon=True)
        self.source = source
        self.lock = threading.Lock()
        self.frame, self.t, self.id = None, 0.0, 0
        self.stop_evt = threading.Event()
        self.reconnects = 0
        self.writer = None

    def _open(self):
        cap = cv2.VideoCapture(self.source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def run(self):
        cap = self._open()
        while not self.stop_evt.is_set():
            ok, frame = cap.read()
            t = time.time()
            if not ok:  # coupure : on se reconnecte au lieu de tout arrêter
                self.reconnects += 1
                print("[!] Flux perdu, reconnexion...")
                cap.release()
                time.sleep(1)
                cap = self._open()
                continue
            if ENREGISTRER_BRUT:
                if self.writer is None:
                    h, w = frame.shape[:2]
                    self.writer = TimedWriter(dossier / f"{horodatage}_brut.mp4", FPS_ENREG, (w, h))
                self.writer.write(frame, t)
            with self.lock:
                self.frame, self.t, self.id = frame, t, self.id + 1
        cap.release()
        if self.writer:
            self.writer.release()

    def get(self):
        with self.lock:
            return self.frame, self.t, self.id


class Cible:
    """Une cible suivie : filtre de Kalman (position + vitesse) + trajectoire."""

    def __init__(self, cx, cy, w, h, conf):
        self.id = None                       # attribué quand la cible est confirmée
        self.kf = cv2.KalmanFilter(4, 2)     # état : x, y, vx, vy
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.processNoiseCov = np.diag([2, 2, 400, 400]).astype(np.float32)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 10
        self.kf.errorCovPost = np.diag([10, 10, 1000, 1000]).astype(np.float32)
        self.kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
        self.pos = (float(cx), float(cy))
        self.pred = self.pos
        self.wh = (w, h)
        self.conf = conf
        self.hits = 1
        self.manque = 0
        self.traj = deque(maxlen=TRAJ_LONGUEUR)
        self.traj.append((int(cx), int(cy)))

    def predire(self, dt):
        self.kf.transitionMatrix = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        p = self.kf.predict()
        self.pred = (float(p[0, 0]), float(p[1, 0]))

    def corriger(self, det):
        cx, cy, w, h, conf = det
        s = self.kf.correct(np.array([[cx], [cy]], np.float32))
        self.pos = (float(s[0, 0]), float(s[1, 0]))
        self.wh, self.conf = (w, h), conf
        self.hits += 1
        self.manque = 0
        self.traj.append((int(self.pos[0]), int(self.pos[1])))

    def rater(self):
        # pas de mesure : on avance "à l'estime" (sans ça, OpenCV ne fait pas avancer l'état)
        self.kf.statePost = self.kf.statePre.copy()
        self.kf.errorCovPost = self.kf.errorCovPre.copy()
        self.pos = self.pred
        self.manque += 1
        self.traj.append((int(self.pos[0]), int(self.pos[1])))


class Suivi:
    """Associe les détections de chaque image aux cibles existantes (distance à la position prédite)."""

    def __init__(self):
        self.cibles = []
        self.next_id = 1
        self.t_prec = None

    def update(self, dets, t):
        dt = 1 / 15 if self.t_prec is None else max(1e-3, min(t - self.t_prec, 0.5))
        self.t_prec = t

        for c in self.cibles:
            c.predire(dt)

        # association gloutonne : les paires les plus proches d'abord
        paires = []
        for i, c in enumerate(self.cibles):
            for j, d in enumerate(dets):
                dist = np.hypot(c.pred[0] - d[0], c.pred[1] - d[1])
                if dist <= DIST_ASSOC:
                    paires.append((dist, i, j))
        paires.sort()

        cibles_vues, dets_vues = set(), set()
        for _, i, j in paires:
            if i in cibles_vues or j in dets_vues:
                continue
            self.cibles[i].corriger(dets[j])
            cibles_vues.add(i)
            dets_vues.add(j)

        for i, c in enumerate(self.cibles):
            if i not in cibles_vues:
                c.rater()
        for j, d in enumerate(dets):
            if j not in dets_vues:
                self.cibles.append(Cible(*d))

        # on supprime les cibles perdues depuis trop longtemps,
        # et les cibles jamais confirmées qui ont déjà raté 2 images
        self.cibles = [c for c in self.cibles
                       if c.manque <= MAX_MANQUE and not (c.hits < MIN_HITS and c.manque > 2)]

        # numéro attribué seulement à la confirmation
        for c in self.cibles:
            if c.id is None and c.hits >= MIN_HITS:
                c.id = self.next_id
                self.next_id += 1

        return [c for c in self.cibles if c.id is not None]


# Soustracteur de fond : il doit voir TOUTES les images traitées pour apprendre le fond
bg = cv2.createBackgroundSubtractorMOG2(history=HISTORY, varThreshold=VAR_THRESHOLD, detectShadows=False)
noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
suivi = Suivi()
ep = 1 if SUIVI else 2          # épaisseur des boîtes de détection (fines quand le suivi est affiché)

grabber = Grabber(SOURCE)
grabber.start()

writer_annote = None
last_id = 0
n_traitees = 0
n_brutes = n_gardees = n_secours = 0
memoire_secours = []        # candidats du secours vus récemment (pour la confirmation)
latences = []
t0 = time.time()
t_print, n_print = t0, 0

try:
    while True:
        frame, t_cap, fid = grabber.get()
        if frame is None or fid == last_id:   # pas de nouvelle image : on attend un peu
            time.sleep(0.002)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue
        last_id = fid
        h, w = frame.shape[:2]

        # 1) Masque de mouvement
        flou = cv2.GaussianBlur(frame, (5, 5), 0)                    # réduit le scintillement JPEG de l'ESP32
        masque = bg.apply(flou)
        masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau)     # enlève les points isolés
        masque = cv2.dilate(masque, noyau, iterations=2)             # regroupe les petits morceaux

        # 2) Détection YOLO sur l'image entière
        r = model(frame, conf=CONF, imgsz=IMGSZ, verbose=False)[0]

        annotee = frame.copy()
        detections = []          # détections finales de cette image (envoyées au suivi)
        nb_vertes = 0
        for box, conf in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            x1, y1, x2, y2 = map(int, box)
            n_brutes += 1

            # 3) Part de pixels en mouvement dans la boîte (agrandie de MARGE)
            ax1, ay1 = max(0, x1 - MARGE), max(0, y1 - MARGE)
            ax2, ay2 = min(w, x2 + MARGE), min(h, y2 + MARGE)
            zone = masque[ay1:ay2, ax1:ax2]
            part = (zone > 0).mean() if zone.size else 0.0

            if not UTILISER_FILTRE or n_traitees < WARMUP or part >= SEUIL_MOUVEMENT:
                couleur = (0, 255, 0)           # vert = gardé
                n_gardees += 1
                nb_vertes += 1
                detections.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, conf))
            else:
                couleur = (0, 0, 255)           # rouge = rejeté (pas de mouvement)

            if DEBUG_BOITES:
                cv2.rectangle(annotee, (x1, y1), (x2, y2), couleur, ep)
                cv2.putText(annotee, f"{conf:.2f} m={part:.2f}", (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleur, 1)

        # 3bis) Secours : si YOLO n'a rien gardé, on teste les taches de mouvement
        if SECOURS and n_traitees >= WARMUP and nb_vertes == 0:
            contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            taches = [c for c in contours if AIRE_MIN <= cv2.contourArea(c) <= AIRE_MAX]
            taches = sorted(taches, key=cv2.contourArea, reverse=True)[:MAX_TACHES]
            crop_taille = min(TAILLE_CROP, w, h)
            nouvelles = []
            for c in taches:
                bx, by, bw, bh = cv2.boundingRect(c)
                cx, cy = bx + bw // 2, by + bh // 2
                demi = crop_taille // 2
                x0 = min(max(0, cx - demi), w - crop_taille)
                y0 = min(max(0, cy - demi), h - crop_taille)
                crop = frame[y0:y0 + crop_taille, x0:x0 + crop_taille]

                # le crop est agrandi à 640 par YOLO : le drone paraît plus gros
                rc = model(crop, imgsz=640, conf=CONF_SECOURS, verbose=False)[0]
                if len(rc.boxes) == 0 and DEBUG_BOITES:
                    cv2.rectangle(annotee, (bx, by), (bx + bw, by + bh), (0, 255, 255), 1)  # jaune
                for b, cf in zip(rc.boxes.xyxy.tolist(), rc.boxes.conf.tolist()):
                    bx1, by1, bx2, by2 = int(b[0]) + x0, int(b[1]) + y0, int(b[2]) + x0, int(b[3]) + y0
                    # une boîte énorme par rapport au crop n'est pas un petit drone
                    if (bx2 - bx1) > TAILLE_BOITE_MAX * crop_taille or (by2 - by1) > TAILLE_BOITE_MAX * crop_taille:
                        continue
                    cxd, cyd = (bx1 + bx2) // 2, (by1 + by2) // 2

                    # combien d'images de suite un candidat est-il apparu à peu près ici ?
                    precedents = [p for p in memoire_secours
                                  if n_traitees - p["f"] <= 2 and np.hypot(p["x"] - cxd, p["y"] - cyd) <= DIST_MAX]
                    nb = max(p["n"] for p in precedents) + 1 if precedents else 1
                    nouvelles.append({"x": cxd, "y": cyd, "n": nb, "f": n_traitees})

                    if nb >= CONFIRMATION:
                        n_secours += 1
                        detections.append((cxd, cyd, bx2 - bx1, by2 - by1, cf))
                        if DEBUG_BOITES:
                            cv2.rectangle(annotee, (bx1, by1), (bx2, by2), (255, 0, 0), ep)   # bleu = confirmé
                            cv2.putText(annotee, f"S {cf:.2f}", (bx1, max(12, by1 - 4)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
                    elif DEBUG_BOITES:
                        cv2.rectangle(annotee, (bx1, by1), (bx2, by2), (0, 165, 255), 1)     # orange = en attente
            # on garde les candidats récents + les nouveaux
            memoire_secours = [p for p in memoire_secours if n_traitees - p["f"] <= 2] + nouvelles

        # 4) Suivi : appelé à CHAQUE image (même sans détection) pour que les cibles avancent "à l'estime"
        if SUIVI and n_traitees >= WARMUP:
            for c in suivi.update(detections, t_cap):
                px, py = int(c.pos[0]), int(c.pos[1])
                couleur = (255, 0, 255)
                if len(c.traj) > 1:
                    pts = np.array(c.traj, np.int32).reshape(-1, 1, 2)
                    cv2.polylines(annotee, [pts], False, couleur, 2)
                if c.manque == 0:
                    bw2, bh2 = int(c.wh[0] / 2), int(c.wh[1] / 2)
                    cv2.rectangle(annotee, (px - bw2, py - bh2), (px + bw2, py + bh2), couleur, 2)
                    texte = f"drone #{c.id}"
                else:
                    cv2.circle(annotee, (px, py), 12, couleur, 1)
                    texte = f"#{c.id} (estime)"
                cv2.putText(annotee, texte, (px + 8, max(14, py - 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, couleur, 2)

        now = time.time()

        if ENREGISTRER_ANNOTE:
            if writer_annote is None:
                writer_annote = TimedWriter(
                    dossier / f"{horodatage}_annote_{Path(MODEL).stem}.mp4", FPS_ENREG, (w, h))
            writer_annote.write(annotee, now)

        n_traitees += 1
        n_print += 1
        latences.append((now - t_cap) * 1000)

        cv2.imshow("Detection", annotee)
        if AFFICHER_MASQUE:
            cv2.imshow("Mouvement", masque)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        if now - t_print >= 2:
            print(f"IA : {n_print / (now - t_print):4.1f} img/s | "
                  f"flux reçu : {grabber.id / (now - t0):4.1f} img/s | "
                  f"latence image->affichage : {sum(latences[-30:]) / len(latences[-30:]):4.0f} ms | "
                  f"YOLO brutes/gardées/secours : {n_brutes}/{n_gardees}/{n_secours} | "
                  f"cibles suivies : {sum(1 for c in suivi.cibles if c.id is not None)}")
            t_print, n_print = now, 0
finally:
    grabber.stop_evt.set()
    grabber.join(timeout=3)
    if writer_annote is not None:
        writer_annote.release()
    cv2.destroyAllWindows()
    duree = time.time() - t0
    if duree > 0:
        print(f"\nImages reçues : {grabber.id} ({grabber.id / duree:.1f}/s) | "
              f"traitées par l'IA : {n_traitees} ({n_traitees / duree:.1f}/s) | "
              f"reconnexions : {grabber.reconnects}")
        print(f"Détections YOLO brutes : {n_brutes} | gardées après filtre : {n_gardees} | "
              f"récupérées par secours : {n_secours}")
        print(f"Cibles différentes suivies (numéros attribués) : {suivi.next_id - 1}")
        if grabber.id > n_traitees:
            print(f"-> L'IA a ignoré {grabber.id - n_traitees} images (elle est plus lente que la caméra).")
    print(f"Vidéos enregistrées dans : {dossier.resolve()}")