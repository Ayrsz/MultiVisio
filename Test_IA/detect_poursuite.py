"""MultiVisio : VEILLE puis POURSUITE automatique d'un drone.

VEILLE (vert)     : toute l'image est analysée par tuiles, en pleine résolution.
                    C'est lent, mais un drone lointain reste visible.
                    -> 5 images de suite avec le même drone à 0.8 ou plus : LOCK.
POURSUITE (rouge) : une seule fenêtre de 640 px, centrée là où le drone devrait
                    être, toujours en pleine résolution. Une seule passe de YOLO
                    par image au lieu de 7 à 9 : beaucoup plus de FPS.
                    -> drone introuvable pendant 2 s : retour en VEILLE.

Ce script réutilise des morceaux de detect_tuiles.py : les deux fichiers doivent
être dans le même dossier (Test_IA), à côté de best_1h.pt.

Lancer :
    python detect_poursuite.py
    python detect_poursuite.py --esp32 192.168.1.42
    python detect_poursuite.py --action4 2 --camera 2

À la souris : les boutons en haut. Au clavier :
    1 / 2 / 3 = caméra (sur AZERTY, & é " marchent aussi)
    g = grille des tuiles     + / - = taille des tuiles en veille
    r = retour forcé en veille     h = panneau     p = capture     q = quitter
"""

import argparse
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO

from detect_tuiles import (CAMERAS, HAUTEUR_BARRE, IMGSZ, LARGEUR_FENETRE, TAILLES_TUILE,
                           Lecteur, decouper, fusionner, texte, vers_source)

# ================================================================ RÉGLAGES DE LA STRATÉGIE

SEUIL_LOCK = 0.8        # en veille : confiance minimale pour compter une image
IMAGES_LOCK = 5         # images de suite avec le drone pour passer en poursuite
SEUIL_SUIVI = 0.4       # en poursuite : on sait où regarder, on accepte une détection moins sûre
DELAI_PERTE = 2.0       # secondes sans voir le drone avant de revenir en veille
FENETRE_SUIVI = 640     # taille de la fenêtre de poursuite, en pixels de l'image d'origine
MARGE_DRONE = 4         # la fenêtre fait au moins 4 fois la taille du drone (drone proche)
AGRANDISSEMENT = 1.3    # drone pas vu : la fenêtre grandit de 30 % à chaque image pour le retrouver
ECART_MAX = 0.15        # en veille : d'une image à l'autre, le drone bouge de moins de 15 %
                        # de la diagonale, sinon ce n'est pas le même objet

VERT, ROUGE = (0, 200, 0), (0, 0, 255)
FENETRE = "MultiVisio - veille / poursuite"


# ================================================================ ANALYSE

def boites_de(resultat, dx=0, dy=0):
    """Boîtes YOLO en tableau numpy (x1, y1, x2, y2, confiance, classe), décalées de (dx, dy)."""
    b = resultat.boxes.data.cpu().numpy()[:, :6].copy()
    b[:, [0, 2]] += dx
    b[:, [1, 3]] += dy
    return b


def analyser_veille(model, image, tuile):
    """Passe globale + toutes les tuiles, en pleine résolution. Renvoie les boîtes sûres et les tuiles."""
    h, w = image.shape[:2]
    morceaux = [boites_de(model(image, imgsz=IMGSZ, conf=SEUIL_LOCK, verbose=False)[0])]
    tuiles = decouper(w, h, tuile)
    if tuiles == [(0, 0, w, h)]:
        tuiles = []     # image déjà à la taille de YOLO : la passe globale suffit
    if tuiles:
        images = [np.ascontiguousarray(image[y1:y2, x1:x2]) for x1, y1, x2, y2 in tuiles]
        resultats = model(images, imgsz=IMGSZ, conf=SEUIL_LOCK, verbose=False)
        for (x1, y1, _, _), r in zip(tuiles, resultats):
            morceaux.append(boites_de(r, x1, y1))
    return fusionner(np.concatenate(morceaux)), tuiles


def fenetre_autour(cx, cy, cote, w, h):
    """Carré de 'cote' px centré sur (cx, cy), décalé pour rester dans l'image."""
    cw, ch = min(int(cote), w), min(int(cote), h)
    x1 = int(np.clip(cx - cw / 2, 0, w - cw))
    y1 = int(np.clip(cy - ch / 2, 0, h - ch))
    return x1, y1, x1 + cw, y1 + ch


def analyser_fenetre(model, image, zone):
    """Une seule passe de YOLO, sur la fenêtre de poursuite, en pleine résolution."""
    x1, y1, x2, y2 = zone
    r = model(np.ascontiguousarray(image[y1:y2, x1:x2]), imgsz=IMGSZ, conf=SEUIL_SUIVI, verbose=False)[0]
    return boites_de(r, x1, y1)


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


def choisir(boites, cible, t, ecart_max):
    """Parmi les boîtes, celle qui est notre drone : la plus proche de sa position prévue
    (ou la plus sûre si on n'a pas encore de cible). None si elle est trop loin."""
    if len(boites) == 0:
        return None
    if cible is None:
        return boites[boites[:, 4].argmax()]
    px, py = cible.prevoir(t)
    d = np.hypot((boites[:, 0] + boites[:, 2]) / 2 - px, (boites[:, 1] + boites[:, 3]) / 2 - py)
    i = d.argmin()
    return boites[i] if d[i] <= ecart_max else None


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


def boite_ecran(boite, k, mini=24):
    """Boîte à l'échelle de l'écran, agrandie à 'mini' px pour qu'un petit drone reste visible."""
    x1, y1, x2, y2 = boite[:4]
    cx, cy = (x1 + x2) / 2 * k, (y1 + y2) / 2 * k
    dx, dy = max((x2 - x1) * k, mini) / 2, max((y2 - y1) * k, mini) / 2
    return int(cx - dx), int(cy - dy), int(cx + dx), int(cy + dy)


# ================================================================ APPLICATION

class Appli:

    def __init__(self, cameras, modele):
        self.cameras = cameras
        self.model = YOLO(modele, task="detect")
        self.i_cam = None
        self.lecteur = None
        self.grille = True
        self.i_taille = TAILLES_TUILE.index(640)
        self.panneau = True
        self.boutons = []
        self.clic = None

    # ------------------------------------------------------------ états

    def passer_en_veille(self):
        self.mode = "veille"
        self.cible = None           # en veille : le candidat en cours de confirmation
        self.confirmations = 0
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
        if action.startswith("cam"):
            self.choisir_camera(int(action[3:]))
        elif action == "grille":
            self.grille = not self.grille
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

    # ------------------------------------------------------------ analyse

    def analyser(self):
        """Analyse la dernière image selon le mode. Renvoie False s'il n'y a pas de nouvelle image."""
        image, numero = self.lecteur.lire()
        if image is None or numero == self.dernier_numero:
            return False
        self.dernier_numero = numero
        t = time.perf_counter()
        h, w = image.shape[:2]

        if self.mode == "veille":
            boites, tuiles = analyser_veille(self.model, image, TAILLES_TUILE[self.i_taille])
            ecart = max(ECART_MAX * np.hypot(w, h), 3 * self.cible.taille if self.cible else 0)
            b = choisir(boites, self.cible, t, ecart)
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
            self.vue = (image, boites, tuiles, None)
            if self.confirmations >= IMAGES_LOCK:
                self.passer_en_poursuite(t)

        else:   # poursuite
            c = self.cible
            px, py = c.prevoir(t)
            cote = max(FENETRE_SUIVI, MARGE_DRONE * c.taille) * AGRANDISSEMENT ** min(c.ratees, 10)
            zone = fenetre_autour(px, py, cote, w, h)
            boites = analyser_fenetre(self.model, image, zone)
            b = choisir(boites, c, t, cote)     # n'importe où dans la fenêtre : on prend la plus proche
            if b is not None:
                c.placer(b, t)
                self.dernier_vu = t
            else:
                c.ratees += 1
            self.vue = (image, boites, [], zone)
            if t - self.dernier_vu > DELAI_PERTE:
                print(f"{datetime.now():%H:%M:%S}  Drone perdu depuis {DELAI_PERTE:g} s : retour en veille")
                self.passer_en_veille()

        self.temps_analyse.append((time.perf_counter() - t) * 1000)
        self.temps_ia.append(time.perf_counter())
        return True

    # ------------------------------------------------------------ dessin

    def dessiner_barre(self):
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
            ("G  Grille", "grille", bleu if self.grille else gris),
            ("-", "moins", gris),
            (f"tuiles {TAILLES_TUILE[self.i_taille]} px", None, (40, 40, 40)),
            ("+", "plus", gris),
            None,
            ("R  Veille", "veille", gris),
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
                      "Sinon, essaie un autre numero : --action4 2 (ou --webcam 1)",
                      "Clique de nouveau sur le bouton pour reessayer."]
        elif etat == "erreur":
            lignes = [f"{cam['nom']} injoignable : {source}",
                      "Le PC et l'ESP32 sont-ils sur le meme Wi-Fi ?",
                      "L'IP s'affiche dans le moniteur serie Arduino au demarrage.",
                      "Lancer avec : python detect_poursuite.py --esp32 ADRESSE_IP"]
        else:
            lignes = ["Analyse de la premiere image..."]
        for i, l in enumerate(lignes):
            texte(ecran, l, 40, ecran.shape[0] // 2 - 30 + i * 32, 0.7,
                  ROUGE if etat == "erreur" else (255, 255, 255), 2)
        return ecran

    def dessiner(self):
        if self.vue is None:
            return np.vstack([self.dessiner_barre(), self.ecran_attente()])

        image, boites, tuiles, zone = self.vue
        h, w = image.shape[:2]
        k = LARGEUR_FENETRE / w
        ecran = cv2.resize(image, (LARGEUR_FENETRE, round(h * k)),
                           interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        veille = self.mode == "veille"
        couleur = VERT if veille else ROUGE

        if veille:
            if self.grille:
                for x1, y1, x2, y2 in tuiles:
                    cv2.rectangle(ecran, (int(x1 * k), int(y1 * k)), (int(x2 * k) - 1, int(y2 * k) - 1),
                                  (120, 120, 120), 1)
            # Toutes les détections sûres, et le candidat en cours de confirmation
            for b in boites:
                x1, y1, x2, y2 = boite_ecran(b, k, 16)
                cv2.rectangle(ecran, (x1, y1), (x2, y2), VERT, 1)
            if self.cible is not None and self.confirmations > 0:
                x1, y1, x2, y2 = boite_ecran(self.cible.boite, k)
                dessiner_viseur(ecran, x1, y1, x2, y2, VERT)
                texte(ecran, f"{self.confirmations}/{IMAGES_LOCK}  {self.cible.conf:.2f}",
                      x1, max(y1 - 8, 14), 0.6, VERT, 2)
        else:
            c = self.cible
            zx1, zy1, zx2, zy2 = zone
            cv2.rectangle(ecran, (int(zx1 * k), int(zy1 * k)), (int(zx2 * k) - 1, int(zy2 * k) - 1), ROUGE, 1)
            pts = np.array([(int(x * k), int(y * k)) for x, y in c.trace], np.int32)
            cv2.polylines(ecran, [pts], False, ROUGE, 2)
            x1, y1, x2, y2 = boite_ecran(c.boite, k)
            dessiner_viseur(ecran, x1, y1, x2, y2, ROUGE)
            etiquette = f"LOCK {c.conf:.2f}" if c.ratees == 0 else "LOCK - recherche..."
            texte(ecran, etiquette, x1, max(y1 - 8, 14), 0.6, ROUGE, 2)

        # Cadre et badge de couleur : vert = veille, rouge = poursuite
        cv2.rectangle(ecran, (0, 0), (ecran.shape[1] - 1, ecran.shape[0] - 1), couleur, 6)
        if veille:
            badge = f"VEILLE   {self.confirmations}/{IMAGES_LOCK}" if self.confirmations else "VEILLE"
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
            self.dessiner_panneau(ecran, w, h, tuiles, zone)
        return np.vstack([self.dessiner_barre(), ecran])

    def dessiner_panneau(self, ecran, w, h, tuiles, zone):
        analyse = sum(self.temps_analyse) / len(self.temps_analyse) if self.temps_analyse else 0
        t = self.temps_ia
        fps_ia = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0
        lignes = [
            f"-- CAMERA : {self.cameras[self.i_cam]['nom']}",
            f"Resolution : {w}x{h}   FPS camera : {self.lecteur.fps():.1f}",
        ]
        if self.mode == "veille":
            sans = min(IMGSZ / w, IMGSZ / h)
            avec = (min(IMGSZ / (tuiles[0][2] - tuiles[0][0]), IMGSZ / (tuiles[0][3] - tuiles[0][1]))
                    if tuiles else sans)
            lignes += [
                "-- VEILLE",
                (f"{len(tuiles)} tuiles de {TAILLES_TUILE[self.i_taille]} px + 1 passe globale"
                 if tuiles else "Image entiere (deja a la taille de YOLO)"),
                f"Drone de 20 px vu par YOLO : {20 * avec:.0f} px",
                f"Lock : {self.confirmations}/{IMAGES_LOCK} images a {SEUIL_LOCK} ou plus",
            ]
        else:
            c = self.cible
            perdu = time.perf_counter() - self.dernier_vu if c.ratees else 0
            lignes += [
                "-- POURSUITE",
                f"Fenetre : {zone[2] - zone[0]}x{zone[3] - zone[1]} px (pleine resolution)",
                f"Drone : {c.taille:.0f} px   vitesse : {np.hypot(c.vx, c.vy):.0f} px/s",
                f"Suivi depuis : {time.perf_counter() - self.debut_poursuite:.1f} s",
                (f"Perdu depuis : {perdu:.1f} s / {DELAI_PERTE:g} s" if c.ratees
                 else f"Seuil de suivi : {SEUIL_SUIVI}"),
            ]
        lignes += ["-- IA", f"Analyse : {analyse:.0f} ms par image   FPS IA : {fps_ia:.1f}"]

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
        self.choisir_camera(i_depart)

        touches = {ord("1"): "cam0", ord("&"): "cam0",
                   ord("2"): "cam1", 233: "cam1",           # 233 = é
                   ord("3"): "cam2", ord('"'): "cam2",
                   ord("g"): "grille", ord("r"): "veille",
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
                nom = f"capture_poursuite_{datetime.now():%Y%m%d_%H%M%S}.jpg"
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
