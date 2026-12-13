#!/usr/bin/env python3
"""
Diagnostic de réception d'un flux MJPEG d'ESP32-CAM (sans IA, sans traitement).

Mesure : fps réel, régularité des images (jitter), "sauts" (trous), débit,
taille des images, images corrompues, reconnexions.

Usage :
    pip install requests            (opencv-python en option pour --decode)
    python esp32_diag.py http://192.168.137.50:81/stream
    python esp32_diag.py http://192.168.137.50:81/stream --duration 120 --decode --mp4

Chaque lancement enregistre dans le dossier "captures/" :
    capture_AAAAMMJJ_HHMMSS.mjpeg  -> vidéo complète (JPEG bruts reçus, sans aucune perte)
    capture_AAAAMMJJ_HHMMSS.csv    -> heure d'arrivée, intervalle et taille de chaque image
    capture_AAAAMMJJ_HHMMSS.mp4    -> (option --mp4) conversion en fin de test

Ctrl+C pour arrêter et afficher le résumé.
"""
import argparse
import csv
import os
import statistics
import time
from datetime import datetime

import requests

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None

SOI = b"\xff\xd8"  # début JPEG
EOI = b"\xff\xd9"  # fin JPEG


def pct(data, p):
    if not data:
        return 0.0
    d = sorted(data)
    return d[min(len(d) - 1, int(len(d) * p / 100))]


def mjpeg_to_mp4(src, dst, fps):
    """Convertit le fichier .mjpeg en .mp4 (après la capture, pour ne pas ralentir la réception)."""
    data = open(src, "rb").read()
    writer, pos = None, 0
    while True:
        s = data.find(SOI, pos)
        if s == -1:
            break
        e = data.find(EOI, s + 2)
        if e == -1:
            break
        pos = e + 2
        img = cv2.imdecode(np.frombuffer(data[s:e + 2], np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(img)
    if writer:
        writer.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", help="ex: http://192.168.137.50:81/stream")
    ap.add_argument("--duration", type=int, default=60, help="durée du test (s)")
    ap.add_argument("--stall", type=int, default=200,
                    help="un trou > X ms est signalé comme saut (défaut 200)")
    ap.add_argument("--decode", action="store_true",
                    help="décode chaque JPEG pour détecter les images corrompues")
    ap.add_argument("--out", default="captures", help="dossier d'enregistrement (défaut: captures)")
    ap.add_argument("--no-record", action="store_true", help="ne pas enregistrer la vidéo")
    ap.add_argument("--mp4", action="store_true", help="convertit aussi en .mp4 à la fin")
    args = ap.parse_args()

    if args.decode and cv2 is None:
        print("opencv absent -> --decode ignoré (pip install opencv-python)")
        args.decode = False

    intervals, sizes = [], []
    stalls, corrupted, reconnects = 0, 0, 0
    total_bytes = 0
    frames = 0

    video_file, csv_file, writer, base = None, None, None, None
    if not args.no_record:
        os.makedirs(args.out, exist_ok=True)
        base = os.path.join(args.out, "capture_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        video_file = open(base + ".mjpeg", "wb")
        csv_file = open(base + ".csv", "w", newline="")
        writer = csv.writer(csv_file)
        writer.writerow(["t_s", "interval_ms", "size_bytes", "ok"])
        print(f"Enregistrement dans {base}.mjpeg")

    start = time.perf_counter()
    last_frame = None
    # accumulateurs par seconde
    sec_start = start
    sec_frames, sec_bytes, sec_maxgap, sec_corrupt = 0, 0, 0.0, 0

    print(f"Connexion à {args.url} pendant {args.duration}s (Ctrl+C pour arrêter)\n")

    try:
        while time.perf_counter() - start < args.duration:
            try:
                r = requests.get(args.url, stream=True, timeout=3)
                r.raise_for_status()
            except Exception as e:
                reconnects += 1
                print(f"[!] Connexion impossible/perdue ({e.__class__.__name__}), nouvelle tentative...")
                time.sleep(1)
                continue

            buf = bytearray()
            try:
                for chunk in r.iter_content(chunk_size=4096):
                    if not chunk:
                        continue
                    now = time.perf_counter()
                    buf += chunk
                    total_bytes += len(chunk)
                    sec_bytes += len(chunk)

                    while True:
                        s = buf.find(SOI)
                        if s == -1:
                            del buf[:-1]  # garde 1 octet au cas où le marqueur soit coupé
                            break
                        e = buf.find(EOI, s + 2)
                        if e == -1:
                            if s > 0:
                                del buf[:s]
                            break
                        jpg = bytes(buf[s:e + 2])
                        del buf[:e + 2]

                        # --- une image complète vient d'arriver ---
                        frames += 1
                        sec_frames += 1
                        if video_file:
                            video_file.write(jpg)
                        sizes.append(len(jpg))
                        ok = True
                        if args.decode:
                            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                            if img is None:
                                ok = False
                                corrupted += 1
                                sec_corrupt += 1

                        gap_ms = 0.0
                        if last_frame is not None:
                            gap_ms = (now - last_frame) * 1000
                            intervals.append(gap_ms)
                            sec_maxgap = max(sec_maxgap, gap_ms)
                            if gap_ms > args.stall:
                                stalls += 1
                                print(f"  [saut] {gap_ms:.0f} ms sans image à t={now - start:.1f}s")
                        last_frame = now

                        if writer:
                            writer.writerow([f"{now - start:.3f}", f"{gap_ms:.1f}", len(jpg), int(ok)])

                    # rapport chaque seconde
                    if now - sec_start >= 1.0:
                        dt = now - sec_start
                        avg_kb = (sum(sizes[-sec_frames:]) / sec_frames / 1024) if sec_frames else 0
                        print(f"t={now - start:5.0f}s | {sec_frames / dt:5.1f} fps | "
                              f"{avg_kb:5.1f} ko/img | {sec_bytes / dt / 1024:6.0f} ko/s | "
                              f"trou max {sec_maxgap:4.0f} ms | corrompues {sec_corrupt}")
                        sec_start = now
                        sec_frames, sec_bytes, sec_maxgap, sec_corrupt = 0, 0, 0.0, 0

                    if now - start >= args.duration:
                        break
            except Exception as e:
                reconnects += 1
                last_frame = None  # évite de compter la reconnexion comme un "trou"
                print(f"[!] Flux interrompu ({e.__class__.__name__}), reconnexion...")
                time.sleep(0.5)
            finally:
                r.close()
    except KeyboardInterrupt:
        print("\nArrêt demandé.")

    if video_file:
        video_file.close()
        csv_file.close()
        print(f"\nVidéo enregistrée : {base}.mjpeg ({frames} images)")
        if args.mp4:
            if cv2 is None:
                print("opencv absent -> conversion mp4 impossible (pip install opencv-python)")
            elif frames:
                fps = frames / max(time.perf_counter() - start, 1e-3)
                print(f"Conversion en mp4 à {fps:.1f} fps (fps moyen réel)...")
                mjpeg_to_mp4(base + ".mjpeg", base + ".mp4", fps)
                print(f"MP4 : {base}.mp4")

    # ---------------- RÉSUMÉ ----------------
    elapsed = time.perf_counter() - start
    print("\n" + "=" * 55)
    print("RÉSUMÉ")
    print("=" * 55)
    if not intervals:
        print("Pas assez d'images reçues. Vérifie l'URL / le Wi-Fi / l'alimentation de l'ESP32.")
        return

    med = statistics.median(intervals)
    jitter = statistics.pstdev(intervals)
    print(f"Durée               : {elapsed:.1f} s")
    print(f"Images reçues       : {frames}  ({frames / elapsed:.1f} fps moyens)")
    print(f"Intervalle (ms)     : min {min(intervals):.0f} | médian {med:.0f} | "
          f"p95 {pct(intervals, 95):.0f} | p99 {pct(intervals, 99):.0f} | max {max(intervals):.0f}")
    print(f"Jitter (écart-type) : {jitter:.1f} ms")
    print(f"Sauts > {args.stall} ms    : {stalls}")
    print(f"Reconnexions        : {reconnects}")
    if args.decode:
        print(f"Images corrompues   : {corrupted}")
    print(f"Taille image        : moy {statistics.mean(sizes) / 1024:.1f} ko | max {max(sizes) / 1024:.1f} ko")
    print(f"Débit moyen         : {total_bytes / elapsed / 1024:.0f} ko/s ({total_bytes * 8 / elapsed / 1e6:.2f} Mbit/s)")

    print("\nINTERPRÉTATION")
    if reconnects:
        print("- Reconnexions : le flux coupe réellement -> Wi-Fi faible, alim USB insuffisante, ou ESP32 qui plante.")
    if stalls and jitter > med * 0.5:
        print("- Beaucoup de trous irréguliers : problème côté réseau/ESP32 (signal, interférences, buffer saturé).")
    elif stalls:
        print("- Quelques trous isolés : normal sur du Wi-Fi, mais regarde si ça coïncide avec ton traitement IA.")
    if not stalls and not reconnects and jitter < med * 0.3:
        print("- Réception propre : le souci vient probablement de ton code de traitement/affichage (IA trop lente,")
        print("  lecture du flux bloquée par l'inférence -> frames qui s'accumulent ou sont perdues).")
    if med > 100:
        print(f"- Seulement ~{1000 / med:.0f} fps : résolution trop haute ? baisse-la (VGA/QVGA) ou la qualité JPEG.")
    if corrupted:
        print("- Images corrompues : signal Wi-Fi faible ou alimentation instable (brownout).")


if __name__ == "__main__":
    main()
