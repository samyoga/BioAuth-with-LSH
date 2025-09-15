import cv2
import numpy as np
import os
import json
import re
import hashlib
from pathlib import Path
from typing import Optional

class FeatureExtractor:
    def __init__(self, image_size=(50,50), block_size=11, constant=2):
        self.image_size = image_size
        self.block_size = block_size
        self.constant = constant

    def preprocess(self, image_path):
        #Read the image in grayscale
        images = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if images is None:
            print(f"[ERROR] Could not read image: {image_path}")
            return None

        #Ensure the image is of desired size
        if images.shape != self.image_size:
            print(f"[INFO] Image must be of size {self.image_size}")
            images = cv2.resize(images, self.image_size)
        
        #Apply adaptive thresholding
        binary_image = cv2.adaptiveThreshold(
            images,
            maxValue=255,
            adaptiveMethod=cv2.ADAPTIVE_THRESH_MEAN_C,
            thresholdType=cv2.THRESH_BINARY,
            blockSize=self.block_size,
            C=self.constant
        )

        # Convert binary images to 0 and 1
        binary_image = np.where(binary_image == 255,1,0)

        # Flatten the 2D image (50x50) to a 1D vector (2500 elements)
        input_vector = binary_image.flatten()

        return input_vector
    
    def extract_features(self, directory):
        """
        Extracts binary features from images of subjects, either for gallery or probe data.

        Args:
            directory (str): The director containing the images (GallerySet and ProbeSet).   
            num_subjects (int): The number of subjects in the dataset.
            image_pattern (list): A list of image file patterns for each subject. 
                                ['_img1.pgm'] for gallery, ['_img2.pgm', '_img3.pgm'] for probe

        Returns:
            dict: A dictionary with key is the image index and the value is the binary image feature.
        """
        features = {}
        id_map = {}
        valid_ext = {".jpg", ".jpeg", ".png", ".pgm"}
        files = sorted(os.listdir(directory))
        counter = 1

        for file in files:
            ext = os.path.splitext(file)[-1].lower()
            if ext not in valid_ext:
                continue

            image_path = os.path.join(directory, file)
            vector = self.preprocess(image_path)

            if vector is not None:
                features[counter] = vector.tolist()
                id_map[file] = counter
                counter += 1
            else:
                print(f"[WARN] Skipped: preprocess returned None for {file}")

            

        print(f"[INFO] Extracted features from {len(features)} images.")
        # map_path = os.path.join("Files", "id_map.json")
        # os.makedirs("Files", exist_ok=True)  # create folder if missing
        # with open(map_path, "w") as f:
        #     json.dump(id_map, f, indent=2)


        # for i in range(1, num_subjects + 1):
        #     for pattern in image_pattern:
        #         # Construct the file path
        #         # image_path = f"{directory}/subject{i}{pattern}"
        #         image_path = f"{directory}/{i}{pattern}"

        #         #Preprocess and extract features
        #         try:
        #             vector = self.preprocess(image_path)
        #             if vector is not None:
        #                 features[counter] = vector.tolist()
        #             else:
        #                 print(f"[WARN] Skipped: preprocess returned None for {image_path}")
        #         except FileNotFoundError:
        #             print(f"file not found:{image_path}")
        #         except ValueError as e: 
        #             print(f"Error processing {image_path} as {e}")

        #         counter +=1
        
        return features
    
    # New helpers for grouped extraction/saving

    def _sanitize(self, name: str) -> str:
        """ Make safe for filenames (no spaces or odd chars) """
        name = name.strip()
        name = re.sub(r"\s+", "_", name)
        name = re.sub(r"[^A-Za-z0-9._-]", "", name)
        return name
    
    def _valid_image(self, path: Path) -> bool:
        return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".pgm"}
    
    # stable short hash (e.g., from a path string) to ensure uniqueness
    def _short_hash(self, text: str, n: int = 8) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]

    # readable slug that also appends a hash if needed
    def _slug_celeb(self, celeb_name: str, unique_key: str) -> str:
        """
        celeb_name: raw folder name (may be random or non-ASCII)
        unique_key: something guaranteed-unique per celeb context (e.g., relative path)
        """
        base = self._sanitize(celeb_name)
        if not base:
            base = "unnamed"
        return f"{base}-{self._short_hash(unique_key)}"
    
    def extract_and_save_grouped(
            self, 
            root: str = "Dataset/Curated_MTF/Curated_MTF_dataset", 
            out_features_dir: str = "Files/features", 
            mode: str = "category",
            max_per_celeb: int | None = None,  # optional cap per celeb (handling extreme imbalance) 
    ):
        """ Walk the dataset tree and save feature JSONs named from folder structure. 
        Expected relative path after 'root': split/ethnicity/gender/age/celebrity/filename
        """
        root_p = Path(root)
        feat_dir = Path(out_features_dir)               
        feat_dir.mkdir(parents=True, exist_ok=True)

        # 1) Collect groups -> list of image paths
        groups = {}
        for img_path in root_p.rglob("*"):
            if not img_path.is_file() or not self._valid_image(img_path):
                continue

            try:
                parts = img_path.relative_to(root_p).parts
            except ValueError:
                # Skip files not under root
                continue
            if len(parts) < 6:
                # Need split/ethnicity/gender/age/celebrity/file
                continue
            split, ethnicity, gender, age, celebrity = parts[:5]
            # Build base name parts
            base_parts = [
                self._sanitize(split),
                self._sanitize(ethnicity),
                self._sanitize(gender),
                self._sanitize(age),
            ]
            if mode == "celebrity":
                # base_parts.append(self._sanitize(celebrity))
                # use slug with hash of full context to avoid collisions
                # unique_key includes split/ethnicity/gender/age/celebrity so that
                # same celeb name in different buckets doesn't collide.
                unique_key = "/".join(parts[:5])  # split/ethnicity/gender/age/celebrity
                celeb_slug = self._slug_celeb(celebrity, unique_key)
                base_parts.append(celeb_slug)
            json_name = "_".join(base_parts) + ".json"
            groups.setdefault(json_name, []).append(str(img_path))

        if not groups:
            print(f"[WARN] No images found under {root}")
            return

        # 2) For each group, extract features and save Files/features/<name>.json
        saved = []
        for json_name, image_paths in groups.items():
            # optionally cap per-celeb count if "celebrity" mode and user wants balancing
            if mode == "celebrity" and max_per_celeb is not None and len(image_paths) > max_per_celeb:
                image_paths = sorted(image_paths)[:max_per_celeb]
            features = {}
            id_map = {}
            counter = 1
            for img in sorted(image_paths):
                vec = self.preprocess(img)
                if vec is None:
                    print(f"[WARN] Skipped unreadable image: {img}")
                    continue
                features[counter] = vec.tolist()
                # avoid collisions like multiple "0.jpg" by using a unique relative key
                # Example key: "train/Asian_indian/male/old/Celeb/0.jpg"
                rel_key = str(Path(img).relative_to(root_p)).replace("\\", "/")
                id_map[rel_key] = counter
                counter += 1

            if not features:
                print(f"[INFO] No valid images in group {json_name}, skipping save.")
                continue

            out_json = feat_dir / json_name
            with open(out_json, "w") as f:
                json.dump(features, f)

            # map_json = feat_dir / (Path(json_name).stem + "_id_map.json")
            # with open(map_json, "w") as f:
            #     json.dump(id_map, f, indent=2)

            print(f"[INFO] Saved {out_json} with {len(features)} samples")
            # print(f"[INFO] Saved {map_json} (id to filename mapping)")
            saved.append(Path(json_name).name)

        return saved

