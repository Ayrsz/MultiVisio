import os
# Avant d'importer cv2 : FFmpeg ne bufferise pas le flux
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "fflags;nobuffer|flags;low_delay")

import queue
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from triangulation import Trianguleur

import cv2
import numpy as np
import psutil
import torch
from ultralytics import YOLO

# ---------- RÉGLAGES ----------
MODEL = "yolo26n_dut.pt"                         # chemin du modèle .pt
SOURCES = [
    ("cam1", "http://192.168.137.101:81/stream"),
    ("cam2", "http://192.168.137.102:81/stream"),
    ("cam3", "http://192.168.137.103:81/stream"),
]
CONF = 0.65                                  # seuil de confiance YOLO
IMGSZ = 640                                  # baisser (416, 320) pour aller plus vite
FPS_ENREG = 15                               # cadence de lecture des vidéos enregistrées

SUIVI = False               # True = suivi (trajectoire, numéro, Kalman) / False = boîtes YOLO simples
ENREGISTRER_BRUT = False    # vidéo brute (toutes les images reçues)
ENREGISTRER_ANNOTE = True   # vidéo annotée (images traitées par l'IA)
AFFICHER = False            # False = pas de fenêtre (économise du CPU)

CODEC = "MJPG"              # "MJPG" = léger en CPU (.avi, gros fichiers) / "mp4v" = fichiers plus petits mais plus lourd
QUEUE_ENREG = 45            # images max en attente d'écriture par vidéo (limite la RAM)

# Paramètres du suivi
MIN_HITS = 3                # détections avant de confirmer une cible
MAX_MANQUE = 15             # images sans détection avant d'abandonner une cible
DIST_ASSOC = 120            # distance max (px) entre position prédite et détection
TRAJ_LONGUEUR = 40          # nombre de points de la traînée
# ------------------------------

EXT = ".avi" if CODEC == "MJPG" else ".mp4"

# ---------- MODÈLE (un seul pour toutes les caméras) ----------
device = "cuda" if torch.cuda.is_available() else "cpu"
model = YOLO(MODEL)
predict_kwargs = dict(imgsz=IMGSZ, verbose=False, device=device)
nom_modele = Path(MODEL).stem
print(f"Modèle : {nom_modele} | device : {device} | imgsz : {IMGSZ} | caméras : {len(SOURCES)}")

dossier = Path("enregistrement")
dossier.mkdir(exist_ok=True)
horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------- MÉMOIRE ----------
processus = psutil.Process()


def mem_info():
    """(RAM du script, VRAM allouée par torch, pic VRAM, VRAM GPU totale utilisée) en Mo."""
    ram = processus.memory_info().rss / 1024**2
    if device != "cuda":
        return ram, 0, 0, 0
    alloue = torch.cuda.memory_allocated() / 1024**2
    pic = torch.cuda.max_memory_allocated() / 1024**2
    libre, total = torch.cuda.mem_get_info()
    return ram, alloue, pic, (total - libre) / 1024**2


# ---------- ENREGISTREMENT (threads séparés) ----------
class AsyncWriter(threading.Thread):
    """Écrit la vidéo dans son propre thread : la boucle IA et la capture ne sont jamais bloquées.
    Suit l'horloge réelle (duplique des images si le flux est irrégulier)."""

    def __init__(self, path, fps):
        super().__init__(daemon=True)
        self.path, self.fps = Path(path), fps
        self.q = queue.Queue(maxsize=QUEUE_ENREG)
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


# ---------- CAPTURE (un thread par caméra) ----------
class Grabber(threading.Thread):
    """Lit le flux en continu et garde toujours la DERNIÈRE image.
    La condition `cond` est partagée entre les caméras pour réveiller la boucle IA."""

    def __init__(self, source, writer_brut, cond):
        super().__init__(daemon=True)
        self.source, self.writer, self.cond = source, writer_brut, cond
        self.frame, self.t, self.id = None, 0.0, 0
        self.t_first = self.t_last = None
        self.stop_evt = threading.Event()
        self.ts = deque(maxlen=60)   # dans __init__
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
                print(f"[!] Flux perdu ({self.source}), reconnexion...")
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
                self.ts.append(t)
                self.cond.notify_all()
        cap.release()

    def fps_recu(self):
        if len(self.ts) < 2 or self.ts[-1] <= self.ts[0]:
            return 0.0
        return (len(self.ts) - 1) / (self.ts[-1] - self.ts[0])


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


# ---------- CAMÉRA : regroupe tout ce qui est propre à une caméra ----------
class Camera:
    def __init__(self, name, source, cond):
        self.name = name
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        self.tmp_brut = dossier / f"{horodatage}_{nom_modele}_{name}_brut_tmp{EXT}"
        self.tmp_annote = dossier / f"{horodatage}_{nom_modele}_{name}_annote_tmp{EXT}"
        self.w_brut = AsyncWriter(self.tmp_brut, FPS_ENREG) if ENREGISTRER_BRUT else None
        self.w_annote = AsyncWriter(self.tmp_annote, FPS_ENREG) if ENREGISTRER_ANNOTE else None
        self.grabber = Grabber(source, self.w_brut, cond)
        self.suivi = Suivi()
        self.last_id = 0
        self.n_traitees = 0
        self.n_print = 0
        self.latences = deque(maxlen=30)
        self.fenetre = f"Detection {name}"


def dessiner(cam, frame, boxes, confs, suivi_actif, cibles_visibles):
    annotee = frame.copy()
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
    cv2.putText(annotee, cam.name, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return annotee


def attendre_nouvelles(cams, cond, timeout=0.5):
    """Attend qu'au moins une caméra ait une nouvelle image et renvoie [(cam, frame, t_cap), ...]."""
    with cond:
        cond.wait_for(lambda: any(c.grabber.id != c.last_id for c in cams), timeout)
        out = []
        for c in cams:
            g = c.grabber
            if g.id != c.last_id and g.frame is not None:
                out.append((c, g.frame, g.t))
                c.last_id = g.id
        return out


# ---------- LANCEMENT ----------
cond = threading.Condition()
cams = [Camera(nom, src, cond) for nom, src in SOURCES]
trig = Trianguleur([c.name for c in cams])
for c in cams:
    c.grabber.start()

suivi_actif = SUIVI
n_images_total = 0
n_batches = 0
t_ia_total = 0.0                 # temps passé dans YOLO uniquement
t0 = time.time()
t_print = t0

# images "à blanc" (batch de 1 et de N) pour que les premières inférences (lentes) ne faussent pas les mesures
blanc = np.zeros((IMGSZ, IMGSZ, 3), np.uint8)
model(blanc, **predict_kwargs)
if len(cams) > 1:
    model([blanc] * len(cams), **predict_kwargs)

try:
    while True:
        nouveaux = attendre_nouvelles(cams, cond)
        if not nouveaux:
            if AFFICHER and cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        # --- IA : un seul appel pour toutes les images prêtes (batch) ---
        t_a = time.perf_counter()
        resultats = model([f for _, f, _ in nouveaux], conf=CONF, **predict_kwargs)
        t_ia_total += time.perf_counter() - t_a
        n_batches += 1
        n_images_total += len(nouveaux)

        quitter = False
        for (cam, frame, t_cap), r in zip(nouveaux, resultats):
            boxes = r.boxes.xyxy.tolist()
            confs = r.boxes.conf.tolist()
            dets = [((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, c)
                    for (x1, y1, x2, y2), c in zip(boxes, confs)]
            dets_px = [(cx, cy, w, h, c) for (cx, cy, w, h, c) in dets]   # même format que dets
            trig.update(cam.name, t_cap, dets_px)

            # Le suivi doit tourner à chaque image si activé, même sans dessin
            cibles_visibles = cam.suivi.update(dets, t_cap) if suivi_actif else []

            now = time.time()
            if ENREGISTRER_ANNOTE or AFFICHER:
                annotee = dessiner(cam, frame, boxes, confs, suivi_actif, cibles_visibles)
                if cam.w_annote is not None:
                    cam.w_annote.push(annotee, now)
                if AFFICHER:
                    cv2.imshow(cam.fenetre, annotee)

            cam.n_traitees += 1
            cam.n_print += 1
            cam.latences.append((now - t_cap) * 1000)

        if AFFICHER:
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("t"):
                suivi_actif = not suivi_actif
                for c in cams:
                    c.suivi = Suivi()
                print(f"Suivi : {'ON' if suivi_actif else 'OFF'}")

        now = time.time()
        if now - t_print >= 2:
            dt = now - t_print
            ram, vram, vram_pic, vram_gpu = mem_info()
            parts = []
            for c in cams:
                lat = sum(c.latences) / len(c.latences) if c.latences else 0
                parts.append(f"{c.name}: recu {c.grabber.fps_recu():4.1f} | IA {c.n_print / dt:4.1f} img/s | lat {lat:4.0f} ms")
                c.n_print = 0
            print(" || ".join(parts) +
                  f" || YOLO {1000 * t_ia_total / max(1, n_images_total):3.0f} ms/img "
                  f"({1000 * t_ia_total / max(1, n_batches):3.0f} ms/batch)"
                  f" || RAM {ram:5.0f} Mo | VRAM {vram:4.0f} Mo (pic {vram_pic:4.0f}, GPU {vram_gpu:4.0f})"
                  f" | suivi {'ON' if suivi_actif else 'OFF'}")
            t_print = now
finally:
    for c in cams:
        c.grabber.stop_evt.set()
    for c in cams:
        c.grabber.join(timeout=3)
    duree = max(1e-3, time.time() - t0)
    ms_yolo = 1000 * t_ia_total / max(1, n_images_total)

    for c in cams:
        for w in (c.w_brut, c.w_annote):
            if w:
                w.close()
    cv2.destroyAllWindows()
    trig.sauver(dossier / f"{horodatage}_trajectoire.csv")

    # Renommage final : date_modele_camX_espXXfps_iaXXfps_YOLOXXms_type
    for c in cams:
        fps_esp = c.grabber.fps_recu()
        fps_ia = c.n_traitees / duree
        base = f"{horodatage}_{nom_modele}_{c.name}_esp{fps_esp:.1f}fps_ia{fps_ia:.1f}fps_yolo{ms_yolo:.0f}ms"
        for w, tmp, label in ((c.w_brut, c.tmp_brut, "brut"), (c.w_annote, c.tmp_annote, "annote")):
            if w and tmp.exists():
                final = dossier / f"{base}_{label}{EXT}"
                tmp.replace(final)
                print(f"Enregistré : {final.name}" + (f" ({w.dropped} images sautées)" if w.dropped else ""))
        print(f"{c.name} : reçues {c.grabber.id} ({fps_esp:.1f}/s) | traitées {c.n_traitees} ({fps_ia:.1f}/s) "
              f"| reconnexions {c.grabber.reconnects}"
              + (f" | ignorées {c.grabber.id - c.n_traitees}" if c.grabber.id > c.n_traitees else ""))

    ram, vram, vram_pic, vram_gpu = mem_info()
    print(f"Mémoire : RAM {ram:.0f} Mo | VRAM torch {vram:.0f} Mo (pic {vram_pic:.0f} Mo) | GPU total {vram_gpu:.0f} Mo")