from detectron2.data import DatasetCatalog, MetadataCatalog
import cv2
import os
import random

print("Available datasets:")
print(DatasetCatalog.list())

dataset = DatasetCatalog.get("coco_2017_train")
metadata = MetadataCatalog.get("coco_2017_train")

print("Dataset length:", len(dataset))

sample = random.choice(dataset)
print("Sample keys:", sample.keys())
print("Image path:", sample["file_name"])

assert os.path.exists(sample["file_name"]), "Image file does not exist"

img = cv2.imread(sample["file_name"])
assert img is not None, "OpenCV failed to load image"

print("Image shape:", img.shape)
print("Annotations:", len(sample.get("annotations", [])))

print("COCO setup looks OK")
