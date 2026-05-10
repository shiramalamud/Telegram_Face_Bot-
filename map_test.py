
from collections import defaultdict
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import face_recognition
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

CELEBS_DIR = "celebs"

known_faces_test = {
    # "Alice": [encoding1, encoding2, ...],
    # "Bob": [encoding3, ...],
}

def load_celeb_faces_for_test():
    celeb_faces = {}

    if not os.path.exists(CELEBS_DIR):
        print(f"folder celebs does not exist: {CELEBS_DIR}")
        return celeb_faces

    for celeb_name in os.listdir(CELEBS_DIR):
        celeb_path = os.path.join(CELEBS_DIR, celeb_name)

        if not os.path.isdir(celeb_path):
            continue

        celeb_faces[celeb_name] = []
        image_paths = glob.glob(os.path.join(celeb_path, "*"))

        for image_path in image_paths:
            try:
                image = face_recognition.load_image_file(image_path)
                face_locations = face_recognition.face_locations(image)

                if len(face_locations) != 1:
                    continue

                encodings = face_recognition.face_encodings(image, face_locations)
                if encodings:
                    celeb_faces[celeb_name].append({
                        "encoding": encodings[0],
                        "image_path": image_path,
                        "face_location": face_locations[0]

                    })

            except Exception as e:
                print(f"Error loading {image_path}: {e}")

        if not celeb_faces[celeb_name]:
            del celeb_faces[celeb_name]

    print(f"Loaded {len(celeb_faces)} celebrities.")
    return celeb_faces

def crop_face_thumbnail(image_path, face_location, padding=10):
    image = plt.imread(image_path)

    top, right, bottom, left = face_location

    top = max(0, top - padding)
    bottom = min(image.shape[0], bottom + padding)
    left = max(0, left - padding)
    right = min(image.shape[1], right + padding)

    face_crop = image[top:bottom, left:right]
    return face_crop

def generate_face_map(known_faces, celeb_faces):

    all_encodings = []   
    all_labels = []      
    all_types = []  
    all_image_paths = []   
    all_face_locations = []

    # known faces
    for name, encodings_list in known_faces.items():
        for enc in encodings_list:
            all_encodings.append(enc)
            all_labels.append(name)
            all_types.append("known")

    # celebrity faces
    for celeb_name, face_list in celeb_faces.items():
        display_name = celeb_name.replace("_", " ")
        for face in face_list:
            all_encodings.append(face["encoding"])
            all_labels.append(display_name)
            all_types.append("celeb")
            all_image_paths.append(face["image_path"])
            all_face_locations.append(face["face_location"])

    label_counts = {}
    numbered_labels = []

    for label in all_labels:
        if label not in label_counts:
            label_counts[label] = 1
        else:
            label_counts[label] += 1

        numbered_labels.append(f"{label}{label_counts[label]}")

    if len(all_encodings) < 2:
        print("Not enough faces to create a map. Please add more known faces or ensure celeb faces are loaded.")
        return None

    encodings_array = np.array(all_encodings)  # shape: (N, 128)

    # t-SNE 
    n_samples = len(all_encodings)
    perplexity = min(30, n_samples - 1)  

    print(f"runs t-SNE on {n_samples} faces with perplexity={perplexity}...")

    tsne = TSNE(
        n_components=2,      
        perplexity=perplexity,
        random_state=42,     
        max_iter=1000
    )

    coords_2d = tsne.fit_transform(encodings_array)  # shape: (N, 2)
    spread_factor = 2.2
    coords_2d = coords_2d * spread_factor

    label_to_indices = defaultdict(list)

    for i, label in enumerate(all_labels):
        label_to_indices[label].append(i)

    for label, indices in label_to_indices.items():
        n = len(indices)

        if n == 1:
            continue

        radius = 4.0

        for j, idx in enumerate(indices):
            angle = 2 * np.pi * j / n
            coords_2d[idx, 0] += radius * np.cos(angle)
            coords_2d[idx, 1] += radius * np.sin(angle)


    fig, ax = plt.subplots(figsize=(12, 9))
    fig.patch.set_facecolor("#1a1a2e")  
    ax.set_facecolor("#16213e")

    for i, (x, y) in enumerate(coords_2d):
        image_path = all_image_paths[i]

        try:
            face_crop = crop_face_thumbnail(image_path, all_face_locations[i], padding=20)
            imagebox = OffsetImage(face_crop, zoom=0.12)
            imagebox.image.axes = ax
            ab = AnnotationBbox(
                imagebox,
                (x, y),
                frameon=True,
                pad=0.0,
                bboxprops=dict(edgecolor='lightgray', linewidth=0.06)
            )

            ax.add_artist(ab)
            ax.text(
                x,
                y - 1.2,
                numbered_labels[i],
                color="black",
                fontsize=4.5,
                ha="center",
            va="top",
            bbox=dict(
            boxstyle="round,pad=0.2",
            facecolor="white",
            edgecolor="gray",
            linewidth=0.4
            ),
            zorder=10
            )

        except Exception as e:
            print(f"Error loading image {image_path}: {e}")

    x_min, x_max = coords_2d[:, 0].min(), coords_2d[:, 0].max()
    y_min, y_max = coords_2d[:, 1].min(), coords_2d[:, 1].max()

    padding_x = (x_max - x_min) * 0.1
    padding_y = (y_max - y_min) * 0.1

    ax.set_xlim(x_min - padding_x, x_max + padding_x)
    ax.set_ylim(y_min - padding_y, y_max + padding_y)

    ax.set_title("Face Map - Similar faces appear closer together",
                 color="white", fontsize=14, fontweight="bold", pad=15)
    ax.tick_params(colors="gray")
    ax.spines[:].set_color("#333366")

    plt.tight_layout()
    return fig


#setup test data and run the map generation
if __name__ == "__main__":
    celeb_faces = load_celeb_faces_for_test()
    fig = generate_face_map(known_faces_test, celeb_faces)

    if fig:
        plt.show()
    else:
        print("Not enough faces to create a map. Please add more known faces or ensure celeb faces are loaded.")
