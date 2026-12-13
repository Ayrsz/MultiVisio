import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ---------- RÉGLAGES ----------
VIDEO_ENTREE = r"esp32.mp4"
MODELE = "yolo26s_v1.pt"
CONF = 0.05
APERCU = True               # 'q' pour arrêter

#Secours
SECOURS = True
AIRE_MIN, AIRE_MAX = 20, 200   # taille (en pixels²) d'une tache de mouvement plausible pour un drone
TAILLE_CROP = 160               # côté de la zone découpée autour de la tache
CONF_SECOURS = 0.4            # seuil de YOLO sur la zone agrandie
MAX_TACHES = 5                  # on ne teste que les plus grosses taches


# Filtre de mouvement
UTILISER_FILTRE = True
HISTORY = 200               # mémoire du fond (images). Plus grand = absorbe moins vite un drone immobile
VAR_THRESHOLD = 30         # sensibilité de MOG2 (plus bas = plus sensible, plus de bruit)
WARMUP = 30                 # images au début où le fond n'est pas encore appris (pas de filtrage)
MARGE = 10                  # pixels ajoutés autour de la boîte (le drone bouge, la boîte est souvent décalée)
SEUIL_MOUVEMENT = 0.06     # part minimale de pixels en mouvement dans la boîte (2 %)
# ------------------------------

entree = Path(VIDEO_ENTREE)
sortie = entree.with_name(f"{entree.stem}_filtre3_{MODELE}.mp4")

model = YOLO(MODELE)
cap = cv2.VideoCapture(str(entree))
if not cap.isOpened():
    raise SystemExit(f"Impossible d'ouvrir la vidéo : {entree}")

fps = cap.get(cv2.CAP_PROP_FPS) or 30
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"{entree.name} : {w}x{h}, {fps:.1f} images/s, {total} images")

# La vidéo de sortie montre côte à côte : image annotée | masque de mouvement
writer = cv2.VideoWriter(str(sortie), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * 2, h))

bg = cv2.createBackgroundSubtractorMOG2(history=HISTORY, varThreshold=VAR_THRESHOLD, detectShadows=False)
noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

n = n_brutes = n_gardees = n_secours = 0
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # 1) Masque de mouvement (à appeler sur TOUTES les images pour que le fond s'apprenne)
        flou = cv2.GaussianBlur(frame, (5, 5), 0)          # réduit le scintillement JPEG de l'ESP32
        masque = bg.apply(flou)
        masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau)    # enlève les points isolés
        masque = cv2.dilate(masque, noyau, iterations=2)            # regroupe les petits morceaux

        # 2) Détection YOLO
        r = model(frame, conf=CONF, verbose=False)[0]

        annotee = frame.copy()
        nb_vertes=0
        for box, conf in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            x1, y1, x2, y2 = map(int, box)
            n_brutes += 1

            # 3) Part de pixels en mouvement dans la boîte (agrandie de MARGE)
            ax1, ay1 = max(0, x1 - MARGE), max(0, y1 - MARGE)
            ax2, ay2 = min(w, x2 + MARGE), min(h, y2 + MARGE)
            zone = masque[ay1:ay2, ax1:ax2]
            part = (zone > 0).mean() if zone.size else 0.0

            if not UTILISER_FILTRE or n < WARMUP or part >= SEUIL_MOUVEMENT:
                couleur = (0, 255, 0)           # vert = gardé
                n_gardees += 1
                nb_vertes += 1
            else:
                couleur = (0, 0, 255)           # rouge = rejeté (pas de mouvement)

            cv2.rectangle(annotee, (x1, y1), (x2, y2), couleur, 2)
            cv2.putText(annotee, f"{conf:.2f} m={part:.2f}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleur, 1)
                    # 3bis) Secours : si YOLO n'a rien gardé, on teste les taches de mouvement
        if SECOURS and n >= WARMUP and nb_vertes == 0:
            contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            taches = [c for c in contours if AIRE_MIN <= cv2.contourArea(c) <= AIRE_MAX]
            taches = sorted(taches, key=cv2.contourArea, reverse=True)[:MAX_TACHES]
            for c in taches:
                bx, by, bw, bh = cv2.boundingRect(c)
                cx, cy = bx + bw // 2, by + bh // 2
                demi = TAILLE_CROP // 2
                x0 = min(max(0, cx - demi), w - TAILLE_CROP)
                y0 = min(max(0, cy - demi), h - TAILLE_CROP)
                crop = frame[y0:y0 + TAILLE_CROP, x0:x0 + TAILLE_CROP]

                # le crop est agrandi à 640 par YOLO : le drone paraît 4x plus gros
                rc = model(crop, imgsz=640, conf=CONF_SECOURS, verbose=False)[0]
                if len(rc.boxes) == 0:
                    cv2.rectangle(annotee, (bx, by), (bx + bw, by + bh), (0, 255, 255), 1)  # jaune = tache testée, rien trouvé
                for b, cf in zip(rc.boxes.xyxy.tolist(), rc.boxes.conf.tolist()):
                    bx1, by1, bx2, by2 = int(b[0]) + x0, int(b[1]) + y0, int(b[2]) + x0, int(b[3]) + y0
                    cv2.rectangle(annotee, (bx1, by1), (bx2, by2), (255, 0, 0), 2)           # bleu = trouvé par secours
                    cv2.putText(annotee, f"S {cf:.2f}", (bx1, max(12, by1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
                    n_secours += 1
        # 4) Sortie : image annotée à gauche, masque à droite
        masque_bgr = cv2.cvtColor(masque, cv2.COLOR_GRAY2BGR)
        sortie_frame = np.hstack([annotee, masque_bgr])
        writer.write(sortie_frame)
        n += 1

        if n % 50 == 0:
            print(f"  {n}/{total} images traitées")
        if APERCU:
            cv2.imshow("Gauche : detections | Droite : mouvement (q pour arreter)", sortie_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Arrêt demandé.")
                break
finally:
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

print(f"\nTerminé : {n} images")
print(f"Détections YOLO brutes : {n_brutes} | gardées après filtre : {n_gardees}| récupérées par secours : {n_secours}")
print(f"Vidéo annotée : {sortie.resolve()}")