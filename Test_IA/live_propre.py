import os
# Avant d'importer cv2 : FFmpeg ne bufferise pas le flux
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "fflags;nobuffer|flags;low_delay")

import queue
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ---------- RÉGLAGES ----------
MODEL = "yolo26s.pt"                            # chemin du modèle .pt
SOURCE = "http://10.249.34.130:81/stream"    # URL du flux ESP32 (ou 0 pour la webcam du PC)
CONF = 0.65                                   # seuil de confiance YOLO
IMGSZ = 640                                  # baisser (416, 320) pour aller plus vite
FPS_ENREG = 15                               # cadence de lecture des vidéos enregistrées

SUIVI = False               # True = suivi (trajectoire, numéro, Kalman) / False = boîtes YOLO simples
ENREGISTRER_BRUT = False     # vidéo brute (toutes les images reçues)
ENREGISTRER_ANNOTE = True    # vidéo annotée (images traitées par l'IA)
AFFICHER = True              # False = pas de fenêtre (économise du CPU)

CODEC = "MJPG"               # "MJPG" = très léger en CPU (.avi, gros fichiers) / "mp4v" = fichiers plus petits mais plus lourd

# Paramètres du suivi
MIN_HITS = 3                 # détections avant de confirmer une cible
MAX_MANQUE = 15              # images sans détection avant d'abandonner une cible
DIST_ASSOC = 120             # distance max (px) entre position prédite et détection
TRAJ_LONGUEUR = 40           # nombre de points de la traînée
# ------------------------------

EXT = ".avi" if CODEC == "MJPG" else ".mp4"
if isinstance(SOURCE, str) and SOURCE.isdigit():
    SOURCE = int(SOURCE)

# ---------- MODÈLE ----------
device = "cuda" if torch.cuda.is_available() else "cpu"
model = YOLO(MODEL)
#predict_kwargs = dict(imgsz=IMGSZ, verbose=False, device=device)
predict_kwargs = dict(imgsz=IMGSZ, verbose=False, device=device)
use_half = device == "cuda"
nom_modele = Path(MODEL).stem
print(f"Modèle : {nom_modele} | device : {device} | imgsz : {IMGSZ}")

dossier = Path("enregistrement")
dossier.mkdir(exist_ok=True)
horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")


# ---------- ENREGISTREMENT (threads séparés) ----------
class AsyncWriter(threading.Thread):
    """Écrit la vidéo dans son propre thread : la boucle IA et la capture ne sont jamais bloquées.
    Suit l'horloge réelle (duplique des images si le flux est irrégulier)."""

    def __init__(self, path, fps):
        super().__init__(daemon=True)
        self.path, self.fps = Path(path), fps
        self.q = queue.Queue(maxsize=90)
        self.dropped = 0
        self.start()

    def push(self, frame, t):
        try:
            self.q.put_nowait((frame, t))
        except queue.Full:
            self.dropped += 1       # disque/CPU trop lent : on saute plutôt que de bloquer

    def run(self):
        w, t0, n = None, None, 0
        while True:
            item = self.q.get()
            if item is None:
                break
            frame, t = item
            if w is None:
                h, wd = frame.shape[:2]
                w = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*CODEC), self.fps, (wd, h))
                t0 = t
            due = int((t - t0) * self.fps) + 1
            while n < due:
                w.write(frame)
                n += 1
        if w:
            w.release()

    def close(self):
        self.q.put(None)
        self.join()


# ---------- CAPTURE (thread) ----------
class Grabber(threading.Thread):
    """Lit le flux en continu et garde toujours la DERNIÈRE image."""

    def __init__(self, source, writer_brut):
        super().__init__(daemon=True)
        self.source, self.writer = source, writer_brut
        self.cond = threading.Condition()
        self.frame, self.t, self.id = None, 0.0, 0
        self.t_first = self.t_last = None
        self.stop_evt = threading.Event()
        self.reconnects = 0

    def _open(self):
        cap = cv2.VideoCapture(self.source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def run(self):
        cap = self._open()
        while not self.stop_evt.is_set():
            ok, frame = cap.read()
            t = time.time()
            if not ok:
                self.reconnects += 1
                print("[!] Flux perdu, reconnexion...")
                cap.release()
                time.sleep(1)
                cap = self._open()
                continue
            if self.writer:
                self.writer.push(frame, t)          # brut : toutes les images reçues
            with self.cond:
                self.frame, self.t, self.id = frame, t, self.id + 1
                if self.t_first is None:
                    self.t_first = t
                self.t_last = t
                self.cond.notify_all()
        cap.release()

    def wait_new(self, last_id, timeout=0.5):
        with self.cond:
            self.cond.wait_for(lambda: self.id != last_id, timeout)
            return self.frame, self.t, self.id

    def fps_recu(self):
        if self.id < 2 or self.t_last <= self.t_first:
            return 0.0
        return (self.id - 1) / (self.t_last - self.t_first)


# ---------- SUIVI (Kalman) ----------
class Cible:
    def __init__(self, cx, cy, w, h, conf):
        self.id = None
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.processNoiseCov = np.diag([2, 2, 400, 400]).astype(np.float32)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 10
        self.kf.errorCovPost = np.diag([10, 10, 1000, 1000]).astype(np.float32)
        self.kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
        self.pos = self.pred = (float(cx), float(cy))
        self.wh, self.conf = (w, h), conf
        self.hits, self.manque = 1, 0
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
        self.kf.statePost = self.kf.statePre.copy()
        self.kf.errorCovPost = self.kf.errorCovPre.copy()
        self.pos = self.pred
        self.manque += 1
        self.traj.append((int(self.pos[0]), int(self.pos[1])))


class Suivi:
    def __init__(self):
        self.cibles, self.next_id, self.t_prec = [], 1, None

    def update(self, dets, t):
        dt = 1 / 15 if self.t_prec is None else max(1e-3, min(t - self.t_prec, 0.5))
        self.t_prec = t
        for c in self.cibles:
            c.predire(dt)

        paires = sorted((np.hypot(c.pred[0] - d[0], c.pred[1] - d[1]), i, j)
                        for i, c in enumerate(self.cibles) for j, d in enumerate(dets)
                        if np.hypot(c.pred[0] - d[0], c.pred[1] - d[1]) <= DIST_ASSOC)
        cv_, dv_ = set(), set()
        for _, i, j in paires:
            if i in cv_ or j in dv_:
                continue
            self.cibles[i].corriger(dets[j])
            cv_.add(i)
            dv_.add(j)
        for i, c in enumerate(self.cibles):
            if i not in cv_:
                c.rater()
        for j, d in enumerate(dets):
            if j not in dv_:
                self.cibles.append(Cible(*d))

        self.cibles = [c for c in self.cibles
                       if c.manque <= MAX_MANQUE and not (c.hits < MIN_HITS and c.manque > 2)]
        for c in self.cibles:
            if c.id is None and c.hits >= MIN_HITS:
                c.id, self.next_id = self.next_id, self.next_id + 1
        return [c for c in self.cibles if c.id is not None]


# ---------- LANCEMENT ----------
tmp_brut = dossier / f"{horodatage}_{nom_modele}_brut_tmp{EXT}"
tmp_annote = dossier / f"{horodatage}_{nom_modele}_annote_tmp{EXT}"
w_brut = AsyncWriter(tmp_brut, FPS_ENREG) if ENREGISTRER_BRUT else None
w_annote = AsyncWriter(tmp_annote, FPS_ENREG) if ENREGISTRER_ANNOTE else None

grabber = Grabber(SOURCE, w_brut)
grabber.start()

suivi = Suivi()
suivi_actif = SUIVI
last_id, n_traitees = 0, 0
t_ia_total = 0.0                 # temps passé dans YOLO uniquement
latences = deque(maxlen=30)
t0 = time.time()
t_print, n_print = t0, 0

# image "à blanc" pour que la 1re inférence (lente) ne fausse pas les mesures
model(np.zeros((IMGSZ, IMGSZ, 3), np.uint8), **predict_kwargs)

try:
    while True:
        frame, t_cap, fid = grabber.wait_new(last_id)
        if frame is None or fid == last_id:
            if AFFICHER and cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue
        last_id = fid

        # --- IA ---
        t_a = time.perf_counter()
        r = model(frame, conf=CONF, **predict_kwargs)[0]
        t_ia_total += time.perf_counter() - t_a

        boxes = r.boxes.xyxy.tolist()
        confs = r.boxes.conf.tolist()

        need_img = ENREGISTRER_ANNOTE or AFFICHER
        annotee = frame.copy() if need_img else None
        dets = [((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, c)
                for (x1, y1, x2, y2), c in zip(boxes, confs)]

        # Le suivi doit tourner à chaque image si activé, même sans dessin
        cibles_visibles = suivi.update(dets, t_cap) if suivi_actif else []

        # --- Dessin ---
        if need_img:
            if suivi_actif:
                for c in cibles_visibles:
                    px, py = int(c.pos[0]), int(c.pos[1])
                    col = (255, 0, 255)
                    if len(c.traj) > 1:
                        cv2.polylines(annotee, [np.array(c.traj, np.int32).reshape(-1, 1, 2)], False, col, 2)
                    if c.manque == 0:
                        bw, bh = int(c.wh[0] / 2), int(c.wh[1] / 2)
                        cv2.rectangle(annotee, (px - bw, py - bh), (px + bw, py + bh), col, 2)
                        txt = f"drone #{c.id}"
                    else:
                        cv2.circle(annotee, (px, py), 12, col, 1)
                        txt = f"#{c.id} (estime)"
                    cv2.putText(annotee, txt, (px + 8, max(14, py - 14)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
            else:
                for (x1, y1, x2, y2), c in zip(boxes, confs):
                    cv2.rectangle(annotee, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(annotee, f"{c:.2f}", (int(x1), max(12, int(y1) - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        now = time.time()
        if w_annote is not None:
            w_annote.push(annotee, now)

        n_traitees += 1
        n_print += 1
        latences.append((now - t_cap) * 1000)

        if AFFICHER:
            cv2.imshow("Detection", annotee)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("t"):
                suivi_actif = not suivi_actif
                suivi = Suivi()
                print(f"Suivi : {'ON' if suivi_actif else 'OFF'}")

        if now - t_print >= 2:
            print(f"IA : {n_print / (now - t_print):4.1f} img/s | "
                  f"flux ESP : {grabber.fps_recu():4.1f} img/s | "
                  f"YOLO seul : {1000 * t_ia_total / n_traitees:4.0f} ms/img | "
                  f"latence : {sum(latences) / len(latences):4.0f} ms | "
                  f"suivi : {'ON' if suivi_actif else 'OFF'}")
            t_print, n_print = now, 0
finally:
    grabber.stop_evt.set()
    grabber.join(timeout=3)
    duree = max(1e-3, time.time() - t0)
    fps_esp = grabber.fps_recu()
    fps_ia = n_traitees / duree
    ms_yolo = 1000 * t_ia_total / max(1, n_traitees)

    for w in (w_brut, w_annote):
        if w:
            w.close()
    cv2.destroyAllWindows()

    # Renommage final : date_modele_espXXfps_iaXXfps_YOLOXXms_type
    base = f"{horodatage}_{nom_modele}_esp{fps_esp:.1f}fps_ia{fps_ia:.1f}fps_yolo{ms_yolo:.0f}ms"
    for w, tmp, label in ((w_brut, tmp_brut, "brut"), (w_annote, tmp_annote, "annote")):
        if w and tmp.exists():
            final = dossier / f"{base}_{label}{EXT}"
            tmp.replace(final)
            print(f"Enregistré : {final.name}" + (f" ({w.dropped} images sautées)" if w.dropped else ""))

    print(f"\nImages reçues : {grabber.id} ({fps_esp:.1f}/s) | traitées : {n_traitees} ({fps_ia:.1f}/s) "
          f"| reconnexions : {grabber.reconnects}")
    if grabber.id > n_traitees:
        print(f"-> L'IA a ignoré {grabber.id - n_traitees} images (plus lente que la caméra).")