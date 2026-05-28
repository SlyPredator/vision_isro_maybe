import cv2
import numpy as np
import os
import glob

class SeedTemplate:
    def __init__(self, name, image_bgr, image_gray, keypoints, descriptors, width, height):
        self.name = name
        self.image_bgr = image_bgr
        self.image_gray = image_gray
        self.keypoints = keypoints
        self.descriptors = descriptors
        self.width = width
        self.height = height

    @property
    def corners(self):
        return np.array(
            [[0, 0], [self.width - 1, 0], [self.width - 1, self.height - 1], [0, self.height - 1]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)


def load_seeds(seed_dir, orb):
    if not os.path.exists(seed_dir):
        raise Exception("bruh seed dir doesnt exist")

    seeds = []
    
    # just grab all images
    files = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
        files.extend(glob.glob(os.path.join(seed_dir, ext)))
        
    for f in sorted(files):
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kps, descs = orb.detectAndCompute(gray, None)
        if descs is None or len(kps) < 8:
            continue
        
        h, w = gray.shape[:2]
        
        name = os.path.basename(f).split('.')[0]
        
        seeds.append(
            SeedTemplate(
                name=name,
                image_bgr=img,
                image_gray=gray,
                keypoints=kps,
                descriptors=descs,
                width=w,
                height=h
            )
        )

    if len(seeds) == 0:
        print("no seeds found man")
        
    return seeds
