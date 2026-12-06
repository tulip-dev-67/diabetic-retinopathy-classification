import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import models, transforms
from sklearn.model_selection import train_test_split

DATA = Path("data/colored_images")
CLASSES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]

# rebuild the same image list and the same 80/20 split used in training
paths, labels = [], []
for label, c in enumerate(CLASSES):
    for f in sorted((DATA / c).iterdir()):
        if f.is_file():
            paths.append(f)
            labels.append(label)
y = np.array(labels)
_, test_idx = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)

# same feature extractor and preprocessing as extract_features.py
resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
resnet.fc = torch.nn.Identity()
resnet.eval()
normalize = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def preprocess(path):
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return img, normalize(img)

model = joblib.load("models/final_model.joblib")

n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
chosen = np.random.default_rng().choice(test_idx, size=n, replace=False)

fig, axes = plt.subplots(1, n, figsize=(3 * n, 3.8))
axes = np.atleast_1d(axes)
correct = 0
for ax, i in zip(axes, chosen):
    img, x = preprocess(paths[i])
    with torch.no_grad():
        feat = resnet(x.unsqueeze(0)).numpy()
    pred = int(model.predict(feat)[0])
    true = int(y[i])
    ok = pred == true
    correct += ok
    print(f"{paths[i].name}: true = {CLASSES[true]:<15} predicted = {CLASSES[pred]:<15} {'CORRECT' if ok else 'WRONG'}")
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(f"True: {CLASSES[true]}\nPred: {CLASSES[pred]}", fontsize=9,
                 color="green" if ok else "red")
plt.tight_layout()
plt.savefig("figures/demo.png", dpi=150)
print(f"{correct}/{n} correct. Saved figures/demo.png")