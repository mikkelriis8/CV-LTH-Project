import _init_paths
from roi_data_layer.roidb import combined_roidb
import numpy as np

def calculate_class_frequencies(imdb_name="voc_2007_trainval"):
    print(f"Loading dataset: {imdb_name}...")
    imdb, roidb, ratio_list, ratio_index = combined_roidb(imdb_name)
    
    print(f"Successfully loaded {len(roidb)} images.")
    
    class_counts = {cls: 0 for cls in imdb.classes}
    
    for i in range(len(roidb)):
        gt_classes = roidb[i]['gt_classes']
        for cls_id in gt_classes:
            cls_name = imdb.classes[cls_id]
            class_counts[cls_name] += 1

    if '__background__' in class_counts:
        del class_counts['__background__']
        
    sorted_counts = dict(sorted(class_counts.items(), key=lambda item: item[1], reverse=True))

    total_boxes = sum(sorted_counts.values())
    mean_count = total_boxes / len(sorted_counts)
    rare_threshold = 0.5 * mean_count
    
    print("\n--- PASCAL VOC 2007 Class Frequencies ---")
    for cls, count in sorted_counts.items():
        tag = "(Rare)" if count < rare_threshold else "(Frequent)"
        print(f"{cls.ljust(15)}: {count} {tag}")
        
    print("\n--- Summary Statistics ---")
    print(f"Total foreground boxes: {total_boxes}")
    print(f"Mean boxes per class:   {mean_count:.1f}")
    print(f"Rare threshold:         {rare_threshold:.1f}")

if __name__ == '__main__':
    calculate_class_frequencies("voc_2007_trainval")
