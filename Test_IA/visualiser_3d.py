"""Post-traitement : trace la trajectoire 3D du drone à partir du CSV de triangulation.

Usage :  python visualiser_3d.py enregistrement/20261208_125404_trajectoire.csv
Génère un fichier .html interactif (rotation à la souris, bouton Lecture, curseur temporel).
Nécessite :  pip install plotly
"""
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from triangulation import CAMS, ECART_MAX

LISSAGE = 5          # taille de la fenêtre de lissage (médiane glissante), 1 = pas de lissage
GAP_MAX = 1.0        # s : au-delà, on coupe la ligne (le drone n'était plus vu par les 3 caméras)


def mediane_glissante(a, k):
    if k <= 1 or len(a) < k:
        return a
    pad = k // 2
    ap = np.pad(a, (pad, pad), mode="edge")
    return np.array([np.median(ap[i:i + k]) for i in range(len(a))])


def main(chemin):
    data = np.genfromtxt(chemin, delimiter=",", names=True)
    data = np.atleast_1d(data)
    t = data["t"] - data["t"][0]
    x, y, z = (mediane_glissante(data[c], LISSAGE) for c in ("x", "y", "z"))
    n = len(t)

    # Ligne coupée quand il y a un trou dans la détection
    xl, yl, zl = [], [], []
    for i in range(n):
        if i > 0 and t[i] - t[i - 1] > GAP_MAX:
            xl.append(None); yl.append(None); zl.append(None)
        xl.append(x[i]); yl.append(y[i]); zl.append(z[i])

    fig = go.Figure()

    # Caméras + direction de visée
    for nom, c in CAMS.items():
        p, yaw = c["pos"], c["yaw"]
        fig.add_trace(go.Scatter3d(x=[p[0]], y=[p[1]], z=[p[2]], mode="markers+text", text=[nom],
                                   marker=dict(size=6, symbol="diamond", color="black"), name=nom))
        fig.add_trace(go.Scatter3d(x=[p[0], p[0] + 5 * np.cos(yaw)], y=[p[1], p[1] + 5 * np.sin(yaw)], z=[p[2], p[2]],
                                   mode="lines", line=dict(color="gray", dash="dot"), showlegend=False))

    # Sol : projection de la trajectoire (ombre)
    fig.add_trace(go.Scatter3d(x=xl, y=yl, z=[0] * len(xl), mode="lines",
                               line=dict(color="lightgray", width=3), name="ombre au sol"))
    # Trajectoire complète, colorée par le temps
    fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines+markers",
                               marker=dict(size=3, color=t, colorscale="Viridis", colorbar=dict(title="t (s)")),
                               line=dict(color="rgba(80,80,200,0.35)", width=3), name="trajectoire"))
    # Drone (marqueur animé)
    idx_drone = len(fig.data)
    fig.add_trace(go.Scatter3d(x=[x[0]], y=[y[0]], z=[z[0]], mode="markers",
                               marker=dict(size=9, color="red"), name="drone"))

    frames = [go.Frame(data=[go.Scatter3d(x=[x[i]], y=[y[i]], z=[z[i]])], traces=[idx_drone],
                       name=str(i)) for i in range(n)]
    fig.frames = frames

    duree_ms = int(1000 * (t[-1] / max(n - 1, 1))) if n > 1 else 50
    fig.update_layout(
        title=f"Trajectoire du drone ({n} points, {t[-1]:.1f} s)",
        scene=dict(xaxis_title="x est (m)", yaxis_title="y nord (m)", zaxis_title="altitude (m)",
                   aspectmode="data"),
        updatemenus=[dict(type="buttons", showactive=False, x=0.05, y=0,
                          buttons=[dict(label="Lecture", method="animate",
                                        args=[None, dict(frame=dict(duration=max(duree_ms, 30), redraw=True),
                                                         fromcurrent=True)]),
                                   dict(label="Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0), mode="immediate")])])],
        sliders=[dict(steps=[dict(method="animate", label=f"{t[i]:.1f}s",
                                  args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                             for i in range(n)], x=0.15, len=0.8)],
    )

    sortie = Path(chemin).with_suffix(".html")
    fig.write_html(sortie)
    print(f"Fichier créé : {sortie}")
    print(f"Écart max moyen entre rayons : {np.mean(data['ecart_max']):.2f} m (seuil de rejet {ECART_MAX} m)")
    print(f"Désaccord moyen rayons/taille : {np.mean(data['desaccord']):.2f} m")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage : python visualiser_3d.py chemin/vers/trajectoire.csv")
    main(sys.argv[1])
