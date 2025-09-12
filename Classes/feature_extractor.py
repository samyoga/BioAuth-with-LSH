import cv2
import numpy as np
import os
import json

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
        map_path = os.path.join("Files", "id_map_female.json")
        os.makedirs("Files", exist_ok=True)  # create folder if missing
        with open(map_path, "w") as f:
            json.dump(id_map, f, indent=2)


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

