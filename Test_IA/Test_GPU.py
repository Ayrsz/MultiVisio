import time, numpy as np, torch
from ultralytics import YOLO

# Test des capacités de traitement par lot du modèle yolo26n_dut sur GPU CUDA.

model = YOLO("yolo26n_dut.pt")
img = np.zeros((480, 640, 3), np.uint8)
kw = dict(imgsz=640, verbose=False, device="cuda")

for n in (1, 2, 3):
    model([img] * n, **kw)            # échauffement
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(50):
        model([img] * n, **kw)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t) / 50
    print(f"batch {n} : {dt*1000:.0f} ms/batch -> {n/dt:.0f} img/s")