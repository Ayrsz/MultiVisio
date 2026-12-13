import cv2
import time
import queue
import threading
import numpy as np
import requests
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

# Principe (aucune image perdue) :
#   Thread capture : reçoit le flux ESP32, écrit CHAQUE image dans un fichier .mjpeg
#                    et la met dans une file d'attente. Il ne fait rien d'autre -> il ne ralentit jamais.
#   Boucle principale : prend les images de la file DANS L'ORDRE, les passe à YOLO, enregistre
#                    la vidéo brute + annotée. Si l'IA est plus lente que la caméra, un retard
#                    s'accumule (affiché), mais aucune image n'est sautée.
#   Touche 'q' : arrête la capture, puis l'IA termine de traiter tout le retard avant de fermer.

MODEL = "best_1h.pt"
SOURCE = "http://10.170.243.130:81/stream"
CONF = 0.7
IMGSZ = 640
FPS_ENREG = 15              # cadence de lecture des vidéos (durée réelle respectée)
ENREGISTRER_BRUT = True
ENREGISTRER_ANNOTE = True

SOI, EOI = b"\xff\xd8", b"\xff\xd9"

model = YOLO(MODEL)
# GPU NVIDIA : model.to("cuda") et ajouter half=True dans model(...)

dossier = Path("enregistrements")
dossier.mkdir(exist_ok=True)
horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")


class TimedWriter:
    """VideoWriter qui suit l'horloge de CAPTURE : la vidéo dure le temps réel
    même si le flux est irrégulier ou si l'IA traite avec du retard."""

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
    def __init__(self):
        super().__init__(daemon=True)
        self.q = queue.Queue()          # illimitée : rien n'est jamais jeté
        self.stop_evt = threading.Event()
        self.n = 0
        self.reconnects = 0
        self.raw = open(dossier / f"{horodatage}_complet.mjpeg", "wb")

    def run(self):
        while not self.stop_evt.is_set():
            r = None
            try:
                r = requests.get(SOURCE, stream=True, timeout=3)
                r.raise_for_status()
                buf = bytearray()
                for chunk in r.iter_content(chunk_size=4096):
                    if self.stop_evt.is_set():
                        break
                    t = time.time()
                    buf += chunk
                    while True:
                        s = buf.find(SOI)
                        if s == -1:
                            del buf[:-1]
                            break
                        e = buf.find(EOI, s + 2)
                        if e == -1:
                            if s > 0:
                                del buf[:s]
                            break
                        jpg = bytes(buf[s:e + 2])
                        del buf[:e + 2]
                        self.raw.write(jpg)         # sauvegarde brute, sans perte
                        self.q.put((t, jpg))
                        self.n += 1
            except Exception as ex:
                if not self.stop_evt.is_set():
                    self.reconnects += 1
                    print(f"[!] Flux perdu ({ex.__class__.__name__}), reconnexion...")
                    time.sleep(1)
            finally:
                if r is not None:
                    r.close()
        self.raw.close()


grabber = Grabber()
grabber.start()

writer_brut = writer_annote = None
traitees = corrompues = 0
max_retard = 0
draining = False
t0 = time.time()
t_print, n_print = t0, 0

try:
    while True:
        try:
            t_cap, jpg = grabber.q.get(timeout=0.1)
        except queue.Empty:
            if draining and not grabber.is_alive():
                break                              # tout est traité
            if not draining and cv2.waitKey(1) & 0xFF == ord("q"):
                grabber.stop_evt.set(); draining = True; cv2.destroyAllWindows()
                print("Arrêt de la capture, traitement du retard restant...")
            continue

        frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            corrompues += 1
            continue

        results = model(frame, conf=CONF, imgsz=IMGSZ, verbose=False)
        annotee = results[0].plot()

        h, w = frame.shape[:2]
        if ENREGISTRER_BRUT:
            if writer_brut is None:
                writer_brut = TimedWriter(dossier / f"{horodatage}_brut.mp4", FPS_ENREG, (w, h))
            writer_brut.write(frame, t_cap)
        if ENREGISTRER_ANNOTE:
            if writer_annote is None:
                writer_annote = TimedWriter(
                    dossier / f"{horodatage}_annote_{Path(MODEL).stem}.mp4", FPS_ENREG, (w, h))
            writer_annote.write(annotee, t_cap)

        traitees += 1
        n_print += 1
        retard = grabber.q.qsize()
        max_retard = max(max_retard, retard)

        if not draining:
            cv2.imshow("Detection", annotee)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                grabber.stop_evt.set(); draining = True; cv2.destroyAllWindows()
                print("Arrêt de la capture, traitement du retard restant...")

        now = time.time()
        if now - t_print >= 2:
            print(f"IA : {n_print / (now - t_print):4.1f} img/s | "
                  f"reçues : {grabber.n / (now - t0):4.1f} img/s | "
                  f"en attente : {retard} img | "
                  f"retard affichage : {now - t_cap:5.1f} s")
            t_print, n_print = now, 0
finally:
    grabber.stop_evt.set()
    grabber.join(timeout=3)
    for wr in (writer_brut, writer_annote):
        if wr is not None:
            wr.release()
    cv2.destroyAllWindows()
    print(f"\nImages reçues : {grabber.n} | traitées par l'IA : {traitees} | "
          f"corrompues : {corrompues} | reconnexions : {grabber.reconnects} | "
          f"retard max : {max_retard} img")
    print(f"Fichiers dans : {dossier.resolve()}")