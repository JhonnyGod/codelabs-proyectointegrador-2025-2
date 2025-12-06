from torchvision.models.detection import ssd300_vgg16, SSD300_VGG16_Weights
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import time
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

# Permitir carga del modelo YOLO
torch.serialization.add_safe_globals([DetectionModel])

# ============== SSD300-VGG16 ==============
print("=" * 60)
print("PROBANDO SSD300-VGG16")
print("=" * 60)

# Cargar modelo SSD
weights = SSD300_VGG16_Weights.DEFAULT
model_ssd = ssd300_vgg16(weights=weights).eval()
preprocess = weights.transforms()

# Imagen
img = Image.open("perros.png").convert("RGB")

# Preprocesar y predecir
x = preprocess(img).unsqueeze(0)

with torch.no_grad():
    t0_ssd = time.time()  
    out_ssd = model_ssd(x)[0]  
    t1_ssd = time.time()  

tiempo_ssd = t1_ssd - t0_ssd
print(f"⏱️  SSD300 tiempo: {tiempo_ssd:.4f} seg")

# Extraer predicciones
boxes_ssd, labels_ssd, scores_ssd = out_ssd["boxes"], out_ssd["labels"], out_ssd["scores"]
categories_ssd = weights.meta["categories"]

# Contar detecciones con confianza > 0.5
detecciones_ssd = sum(1 for sc in scores_ssd if sc > 0.5)
print(f"🎯 Detecciones SSD (conf > 0.5): {detecciones_ssd}")

# ============== YOLO-lite (YOLOv8n) ==============
print("\n" + "=" * 60)
print("PROBANDO YOLO-lite (YOLOv8n)")
print("=" * 60)

# Cargar modelo YOLO
model_yolo = YOLO("yolov8n.pt")

# Predecir
t0_yolo = time.time()
results_yolo = model_yolo("perros.png", verbose=False)
t1_yolo = time.time()

tiempo_yolo = t1_yolo - t0_yolo
print(f"  YOLO tiempo: {tiempo_yolo:.4f} seg")

# Contar detecciones
detecciones_yolo = len(results_yolo[0].boxes)
print(f" Detecciones YOLO: {detecciones_yolo}")

print("\n" + "=" * 60)
print("COMPARACIÓN FINAL")
print("=" * 60)
print(f"SSD300:     {tiempo_ssd:.4f} seg | {detecciones_ssd} objetos")
print(f"YOLO-lite:  {tiempo_yolo:.4f} seg | {detecciones_yolo} objetos")
print(f"\n ganador en velocidad: {'SSD300' if tiempo_ssd < tiempo_yolo else 'YOLO'}")
print(f" diferencia: {abs(tiempo_ssd - tiempo_yolo):.4f} seg")
print(f" + detecciones: {'SSD300' if detecciones_ssd > detecciones_yolo else 'YOLO'}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# --- SSD300 ---
ax1.imshow(img)
ax1.set_title(f"SSD300-VGG16\nTiempo: {tiempo_ssd:.4f}s | Detecciones: {detecciones_ssd}", 
              fontsize=14, fontweight='bold')
for box, lab, sc in zip(boxes_ssd, labels_ssd, scores_ssd):
    if sc > 0.5:
        x1, y1, x2, y2 = box.tolist()
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2,
                                 edgecolor="red", facecolor="none")
        ax1.add_patch(rect)
        ax1.text(x1, y1-5, f"{categories_ssd[int(lab)]}: {sc:.2f}",
                color="white", fontsize=10, fontweight='bold',
                bbox=dict(facecolor="red", alpha=0.7, edgecolor='white', linewidth=1))
ax1.axis("off")

# --- YOLO ---
img_yolo = results_yolo[0].plot()  # Imagen con anotaciones de YOLO
ax2.imshow(img_yolo[:, :, ::-1])  # BGR a RGB
ax2.set_title(f"YOLO-lite (YOLOv8n)\nTiempo: {tiempo_yolo:.4f}s | Detecciones: {detecciones_yolo}", 
              fontsize=14, fontweight='bold')
ax2.axis("off")

plt.tight_layout()
plt.savefig("comparacion_ssd_vs_yolo.png", dpi=300, bbox_inches='tight')
plt.show()

print("\n Imagen de comparación guardada: comparacion_ssd_vs_yolo.png")

# ============== DETALLES DE DETECCIONES ==============
print("\n" + "=" * 60)
print("OBJETOS DETECTADOS POR CADA MODELO")
print("=" * 60)

print("\n SSD300")
objetos_ssd = {}
for lab, sc in zip(labels_ssd, scores_ssd):
    if sc > 0.5:
        clase = categories_ssd[int(lab)]
        objetos_ssd[clase] = objetos_ssd.get(clase, 0) + 1

for obj, count in objetos_ssd.items():
    print(f"  • {obj}: {count}")

print("\n📋 YOLO ")
objetos_yolo = {}
for r in results_yolo:
    for box in r.boxes:
        clase = r.names[int(box.cls[0])]
        objetos_yolo[clase] = objetos_yolo.get(clase, 0) + 1

for obj, count in objetos_yolo.items():
    print(f"  • {obj}: {count}")