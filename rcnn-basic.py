import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

# load and train pretrained rcnn
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)

model.eval()

import os
import pandas as pd
from PIL import Image

import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader


# config info
annotations = "annotations.csv"
images = "images"
epochs = 10
batch_size = 2
lr = 0.005

# Class 0 is background in RCNN
classes = {
    0: "background",
    1: "TV",
    2: "remote control",
    3: "wine bottle",
}
num_classes = 4

# getting annotation data
df = pd.read_csv(annotations)

# getting filenames for ID
filenames = df["filename"].unique().tolist()

# normalizing and converting to tensor
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], # imagenet values bc VGG pretrained
                          std=[0.229, 0.224, 0.225])
])

# DataLoader, used Claude to help here because I was unsure how to handle all the annotation data in a way
# helpful to the model
def load_item(filename):
    img = transform(Image.open(os.path.join(images, filename)).convert("RGB"))
    rows = df[df["filename"] == filename]
    boxes = torch.tensor(rows[["xmin", "ymin", "xmax", "ymax"]].values, dtype=torch.float32)
    labels = torch.tensor([classes[c] for c in rows["class"]], dtype=torch.int64)
    return img, {"boxes": boxes, "labels": labels}

data       = [load_item(f) for f in filenames]
dataloader = DataLoader(data, batch_size = batch_size, shuffle=True,
                        collate_fn=lambda b: tuple(zip(*b)))

# VGG
backbone = models.vgg16(weights="IMAGENET1K_V1").features
backbone.out_channels = 512

model = FasterRCNN(
    backbone, # scans image and produces feature map
    num_classes = num_classes,
    rpn_anchor_generator = AnchorGenerator( # looks @ feature map and proposes regions which might contain an object
        sizes=((32, 64, 128, 256, 512),), # box size it tries
        aspect_ratios=((0.5, 1.0, 2.0),) # shapes it tries
    ),
    box_roi_pool=torchvision.ops.MultiScaleRoIAlign( # crops and resizes all regions
        featmap_names=["0"], output_size=7, sampling_ratio=2
    )
)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = model.to(device)
optimizer = torch.optim.SGD(model.parameters(), lr = lr)

# training

model.train()
for epoch in range(epochs):
    total_loss = 0
    for images, targets in dataloader:
        images  = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss = sum(model(images, targets).values())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}  Loss: {total_loss:.4f}")
