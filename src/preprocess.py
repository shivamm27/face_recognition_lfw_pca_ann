import numpy as np
from sklearn.datasets import fetch_lfw_people
from collections import Counter


def load_images_from_folder(data_path=None, img_size=(50, 37)):
    """
    Loads the LFW (Labeled Faces in the Wild) dataset and returns faces, labels, and class names.
    Optionally filters to keep only the top 15 people with the most images.
    """

    print("📂 Loading LFW dataset...")
    # Load dataset directly from sklearn
    lfw = fetch_lfw_people(color=False, resize=1.0, funneled=True, min_faces_per_person=20)

    X = lfw.data  # flattened face data (n_samples, n_features)
    y = lfw.target  # numeric labels
    persons = np.array(lfw.target_names)  # list of people names

    print(f"✅ Raw dataset loaded: {X.shape[0]} images, {len(persons)} classes")

    # ------------------------------
    # Step 2: Filter top 15 persons
    # ------------------------------
    count = Counter(y)
    top_classes = [cls for cls, _ in count.most_common(15)]
    mask = np.isin(y, top_classes)
    X, y = X[mask], y[mask]

    print(f"✅ Filtered dataset: {X.shape[0]} images, {len(top_classes)} most common classes")

    # ------------------------------
    # Step 3: Normalize pixel values
    # ------------------------------
    X = X / 255.0  # scale pixels between 0 and 1

    # ------------------------------
    # Step 4: Return processed data
    # ------------------------------
    return X, y, persons[top_classes]
