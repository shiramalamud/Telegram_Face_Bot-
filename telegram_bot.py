import os
import io
import glob
from turtle import update
from urllib import response
from dotenv import load_dotenv
import face_recognition
from PIL import Image, ImageDraw, ImageFont
from telegram import Update, ReplyKeyboardMarkup
from telegram.ext import (
    ApplicationBuilder,
    ContextTypes,
    CommandHandler,
    MessageHandler,
    filters,
)
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import uuid
import cv2

load_dotenv()
TOKEN = os.getenv("TELEGRAM_TOKEN")

known_faces = {}
RECOGNITION_THRESHOLD = 0.6

celeb_faces = {}
CELEBS_DIR = "celebs"
celeb_example_images = {}

UPLOADS_DIR = "uploads"
os.makedirs(UPLOADS_DIR, exist_ok=True)

def get_main_menu_keyboard():
    keyboard = [
        ["Add face", "Recognize faces"],
        ["Reset faces", "Similar celebs"],
        ["Map faces"],
        ["Special Features"]
    ]
    return ReplyKeyboardMarkup(
        keyboard,
        resize_keyboard=True,
        one_time_keyboard=False,
        is_persistent=True
    )

def get_special_features_keyboard():
    keyboard = [
        ["DNA Match", "Beauty Filter"],
        ["Cartoon Filter"],
        ["Back"]
    ]
    return ReplyKeyboardMarkup(
        keyboard,
        resize_keyboard=True,
        one_time_keyboard=False,
        is_persistent=True
    )

def get_era_keyboard():
    keyboard = [
        ["1920s", "1990s"],
        ["Future"],
        ["Back"]
    ]
    return ReplyKeyboardMarkup(
        keyboard,
        resize_keyboard=True,
        one_time_keyboard=False,
        is_persistent=True
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data["mode"] = "menu"
    context.user_data.pop("pending_faces", None)

    await update.message.reply_text(
        "Hi! Please choose one of the options below:",
        reply_markup=get_main_menu_keyboard()
    )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()

    # ===== buttons always work first =====

    if text == "Back":
        await update.message.reply_text(
            "Back to main menu:",
            reply_markup=get_main_menu_keyboard()
        )
        return

    if text == "Add face":
        context.user_data.clear()
        context.user_data["mode"] = "add_face"
        context.user_data["pending_faces"] = []

        await update.message.reply_text(
            "Upload one or more images of the same person. When you finish, type the name.",
            reply_markup=get_main_menu_keyboard()
        )
        return

    if text == "Recognize faces":
        context.user_data.clear()
        context.user_data["mode"] = "recognize"

        await update.message.reply_text(
            "Upload an image with at least one face and I will recognize who is in this image.",
            reply_markup=get_main_menu_keyboard()
        )
        return

    if text == "Reset faces":
        known_faces.clear()
        context.user_data.clear()
        context.user_data["mode"] = "menu"

        await update.message.reply_text(
            "All known faces have been deleted.",
            reply_markup=get_main_menu_keyboard()
        )
        return
    
    if text == "Similar celebs":
        context.user_data.clear()
        context.user_data["mode"] = "similar_celebs"

        await update.message.reply_text(
        "Upload an image with a single face and I will find which celeb is most similar.",
        reply_markup=get_main_menu_keyboard()
        )
        return
    
    if text == "Special Features":
        await update.message.reply_text(
            "Choose a special feature:",
            reply_markup=get_special_features_keyboard()
        )
        return

    if text == "Map faces":
        await handle_map(update, context)
        return
    
    if text == "DNA Match":
        context.user_data["mode"] = "dna_match"
        await update.message.reply_text(
            "Send me a photo to analyze your DNA 🧬",
            reply_markup=get_main_menu_keyboard()
        )
        return

    if text == "Beauty Filter":
        context.user_data["mode"] = "beauty_filter"
        await update.message.reply_text(
            "Send me a photo and I will apply a beauty filter ✨",
            reply_markup=get_main_menu_keyboard()
        )
        return
    
    if text == "Cartoon Filter":
        context.user_data["mode"] = "cartoon_filter"
        await update.message.reply_text(
            "Send me a photo and I will turn it into a cartoon.",
            reply_markup=get_main_menu_keyboard()
        )
        return
    
    # ===== regular text logic =====
    mode = context.user_data.get("mode", "menu")


    if mode == "add_face":
        pending_faces = context.user_data.get("pending_faces", [])

        if not pending_faces:
            await update.message.reply_text(
                "Please upload at least one image first.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        name = text

        if name not in known_faces:
            known_faces[name] = []

        known_faces[name].extend(pending_faces)
        saved_count = len(pending_faces)
        total_count = len(known_faces[name])


        context.user_data.clear()
        context.user_data["mode"] = "menu"

        await update.message.reply_text(
            f"Great. I will now remember this face. Saved {saved_count} image(s) for {name}. "
            f"I now have {total_count} image(s) for this person.\n"
            f"You can now choose any button.",
            reply_markup=get_main_menu_keyboard()
        )
        return

    await update.message.reply_text(
        "Please choose a button.",
        reply_markup=get_main_menu_keyboard()
    )

async def handle_map(update, context):
    context.user_data["mode"] = "menu"

    await update.message.reply_text(
        "Generating face map...",
        reply_markup=get_main_menu_keyboard()
    )

    global known_faces
    fig = generate_face_map(known_faces, celeb_faces)

    if fig is None:
        await update.message.reply_text("Not enough faces to create map.")
        await update.message.reply_text(
            "You can now choose any button.",
            reply_markup=get_main_menu_keyboard()
        )
        return

    file_path = f"face_map_{update.effective_user.id}.png"
    fig.savefig(file_path)
    plt.close(fig)

    with open(file_path, "rb") as photo_file:
        await update.message.reply_photo(
            photo=photo_file,
            caption="Here is your face map.\nYou can now choose any button.",
            reply_markup=get_main_menu_keyboard()

        )


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    mode = context.user_data.get("mode", "menu")

    if not update.message.photo:
        await update.message.reply_text(
            "Please send a valid image.",
            reply_markup=get_main_menu_keyboard()
        )
        return

    photo = update.message.photo[-1]
    file = await photo.get_file()
    image_bytes = await file.download_as_bytearray()
    image = face_recognition.load_image_file(io.BytesIO(image_bytes))

    if mode == "add_face":
        face_locations = face_recognition.face_locations(image)

        if len(face_locations) == 0:
            await update.message.reply_text(
                "No face found in this image. Please send an image with exactly one face.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        if len(face_locations) > 1:
            await update.message.reply_text(
                "Multiple faces found in this image. Please send an image with only ONE face.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        face_encodings = face_recognition.face_encodings(image, face_locations)

        if not face_encodings:
            await update.message.reply_text(
                "Could not extract face encoding from this image. Please try another one.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        if "pending_faces" not in context.user_data:
            context.user_data["pending_faces"] = []

        photo_file_name = f"{update.effective_user.id}_{uuid.uuid4().hex}.jpg"          
        saved_image_path = os.path.join(UPLOADS_DIR, photo_file_name)

        with open(saved_image_path, "wb") as f:
            f.write(image_bytes)

        context.user_data["pending_faces"].append({
            "encoding": face_encodings[0],
            "image_path": saved_image_path,
            "face_location": face_locations[0]
        })

        count = len(context.user_data["pending_faces"])

        await update.message.reply_text(
            f"Image {count} received. Send another image of the same person or type the name now.",
            reply_markup=get_main_menu_keyboard()
        )
        return

    if mode == "recognize":
        face_locations = face_recognition.face_locations(image)

        if len(face_locations) == 0:
            await update.message.reply_text(
                "I don't recognize anyone in this image.\nSend another image or choose a button.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        face_encodings = face_recognition.face_encodings(image, face_locations)

        if not face_encodings:
            await update.message.reply_text(
                "I don't recognize anyone in this image.\nSend another image or choose a button.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        pil_image = Image.fromarray(image)
        draw = ImageDraw.Draw(pil_image)

        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except Exception:
            font = ImageFont.load_default()

        recognized_names = []

        for face_location, face_encoding in zip(face_locations, face_encodings):
            best_match_name = None
            best_match_distance = float("inf")

            for name, face_entries in known_faces.items():
                if not face_entries:
                    continue

                known_encodings = [entry["encoding"] for entry in face_entries]
                distances = face_recognition.face_distance(known_encodings, face_encoding)
                min_distance_for_name = min(distances)

                if min_distance_for_name < best_match_distance:
                    best_match_distance = min_distance_for_name
                    best_match_name = name

            top, right, bottom, left = face_location

            draw.rectangle(
                [(left, top), (right, bottom)],
                outline="blue",
                width=3
            )

            if best_match_name is not None and best_match_distance < RECOGNITION_THRESHOLD:
                confidence = (1 - best_match_distance) * 100
                label = f"{best_match_name} ({confidence:.1f}%)"
                recognized_names.append(best_match_name)
            else:
                label = "Unknown"

            text_x = left
            text_y = max(top - 25, 0)

            if hasattr(draw, "textbbox"):
                bbox = draw.textbbox((text_x, text_y), label, font=font)
                draw.rectangle(bbox, fill="blue")
            else:
                text_width, text_height = draw.textsize(label, font=font)
                draw.rectangle(
                    [(text_x, text_y), (text_x + text_width, text_y + text_height)],
                    fill="blue"
                )

            draw.text((text_x, text_y), label, fill="white", font=font)

        output_buffer = io.BytesIO()
        pil_image.save(output_buffer, format="PNG")
        output_buffer.seek(0)

        num_faces = len(face_locations)

        if recognized_names:
            unique_names = list(dict.fromkeys(recognized_names))
            names_str = ", ".join(unique_names)
            response_text = f"I found {num_faces} face{'s' if num_faces != 1 else ''} in this image and the people are {names_str}."
        else:
            response_text = "I don't recognize anyone in this image."

        await update.message.reply_photo(
            photo=output_buffer,
            caption=response_text + "\nSend another image or choose a button.",
            reply_markup=get_main_menu_keyboard()
        )
        return

    if mode == "similar_celebs":
        face_locations = face_recognition.face_locations(image)
        CELEB_MATCH_THRESHOLD = 0.65

        if len(face_locations) == 0:
            await update.message.reply_text(
                "No face found in this image. Please send an image with exactly one face.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        if len(face_locations) > 1:
            await update.message.reply_text(
                "Multiple faces found in this image. Please send an image with only ONE face.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        face_encodings = face_recognition.face_encodings(image, face_locations)

        if not face_encodings:
            await update.message.reply_text(
                "Could not extract face encoding.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        input_encoding = face_encodings[0]

        best_match_name = None
        best_match_distance = float("inf")

        for celeb_name, face_entries in celeb_faces.items():
            if not face_entries:
                continue

            celeb_encodings = [entry["encoding"] for entry in face_entries]
            distances = face_recognition.face_distance(celeb_encodings, input_encoding)
            min_distance = min(distances)

            if min_distance < best_match_distance:
                best_match_distance = min_distance
                best_match_name = celeb_name

        if best_match_name is None or best_match_distance > CELEB_MATCH_THRESHOLD:
            await update.message.reply_text(
                "Could not find a similar celeb.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        display_name = best_match_name.replace("_", " ")
        example_image_path = celeb_faces[best_match_name][0]["image_path"]
        confidence = (1 - best_match_distance) * 100

        if example_image_path and os.path.exists(example_image_path):
            with open(example_image_path, "rb") as celeb_photo:
                await update.message.reply_photo(
                photo=celeb_photo,
                caption=f"This person looks most similar to {display_name} ({confidence:.1f}%)",
                reply_markup=get_main_menu_keyboard()
            )
            return
        else:
            await update.message.reply_text(
                f"The celeb that this person is most similar to is {display_name} ({confidence:.1f}%)",
                reply_markup=get_main_menu_keyboard()
            )
            return

    if mode == "dna_match":
        face_locations = face_recognition.face_locations(image)
        CELEB_MATCH_THRESHOLD = 0.65

        if len(face_locations) == 0:
            await update.message.reply_text(
                "No face found in this image. Please send an image with exactly one face.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        if len(face_locations) > 1:
            await update.message.reply_text(
                "Multiple faces found in this image. Please send an image with only ONE face.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        face_encodings = face_recognition.face_encodings(image, face_locations)

        if not face_encodings:
            await update.message.reply_text(
                "Could not extract face encoding.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        input_encoding = face_encodings[0]
        matches = []

        for celeb_name, face_entries in celeb_faces.items():
            if not face_entries:
                continue

            celeb_encodings = [entry["encoding"] for entry in face_entries]
            distances = face_recognition.face_distance(celeb_encodings, input_encoding)
            min_distance = min(distances)

            similarity = 1 - min_distance

            if similarity > 0:
                matches.append((celeb_name, similarity))

        if not matches:
            await update.message.reply_text(
                "Could not find any DNA matches.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        matches.sort(key=lambda x: x[1], reverse=True)
        top_matches = matches[:3]

        total_similarity = sum(similarity for _, similarity in top_matches)

        if total_similarity == 0:
            await update.message.reply_text(
                "Could not calculate DNA match percentages.",
                reply_markup=get_main_menu_keyboard()
            )
            return

        response = "🧬 DNA Match Result:\n\n"

        for celeb_name, similarity in top_matches:
            percentage = (similarity / total_similarity) * 100
            display_name = celeb_name.replace("_", " ")
            response += f"{display_name}: {percentage:.1f}%\n"

        await update.message.reply_text(
            response,
            reply_markup=get_main_menu_keyboard()
        )
        return

    if mode == "beauty_filter":
        from PIL import ImageEnhance, ImageFilter

        pil_image = Image.fromarray(image).convert("RGB")

        # soft skin smoothing:
        # blur a little, then blend with original for a natural result
        blurred_image = pil_image.filter(ImageFilter.GaussianBlur(radius=1.6))
        pil_image = Image.blend(pil_image, blurred_image, 0.22)

        # slightly brighter
        enhancer = ImageEnhance.Brightness(pil_image)
        pil_image = enhancer.enhance(1.05)

        # slightly LOWER contrast for a softer look
        enhancer = ImageEnhance.Contrast(pil_image)
        pil_image = enhancer.enhance(0.96)

        # almost no color boost, to avoid brown/orange tones
        enhancer = ImageEnhance.Color(pil_image)
        pil_image = enhancer.enhance(1.01)

        # very soft sharpness, just to keep the image clean
        enhancer = ImageEnhance.Sharpness(pil_image)
        pil_image = enhancer.enhance(1.02)

        output_buffer = io.BytesIO()
        pil_image.save(output_buffer, format="PNG")
        output_buffer.seek(0)

        await update.message.reply_photo(
            photo=output_buffer,
            caption="✨ Beauty Filter complete!",
            reply_markup=get_main_menu_keyboard()
        )
        return
    
    if mode == "cartoon_filter":
        # convert RGB image from face_recognition to BGR for OpenCV
        cv_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # create edges mask
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)

        edges = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            9,
            9
        )

        # smooth colors while keeping shapes
        color = cv2.bilateralFilter(cv_image, 9, 250, 250)

        # combine smooth color image with edges
        cartoon = cv2.bitwise_and(color, color, mask=edges)

        # convert back to RGB for PIL / Telegram
        cartoon_rgb = cv2.cvtColor(cartoon, cv2.COLOR_BGR2RGB)
        cartoon_pil = Image.fromarray(cartoon_rgb)

        output_buffer = io.BytesIO()
        cartoon_pil.save(output_buffer, format="PNG")
        output_buffer.seek(0)

        await update.message.reply_photo(
            photo=output_buffer,
            caption="Cartoon filter applied.",
            reply_markup=get_main_menu_keyboard()
        )
        return


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data["mode"] = "menu"
    context.user_data.pop("pending_faces", None)
    await update.message.reply_text(
        "Operation cancelled.",
        reply_markup=get_main_menu_keyboard()
    )

def load_celeb_faces():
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
    all_image_paths = []   
    all_face_locations = []

    # known faces
    for name, face_list in known_faces.items():
        for face in face_list:
            all_encodings.append(face["encoding"])
            all_labels.append(name)
            all_image_paths.append(face["image_path"])
            all_face_locations.append(face["face_location"])
   
    # celebrity faces
    for celeb_name, face_list in celeb_faces.items():
        display_name = celeb_name.replace("_", " ")
        for face in face_list:
            all_encodings.append(face["encoding"])
            all_labels.append(display_name)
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


def main():
    global celeb_faces
    celeb_faces = load_celeb_faces()
    app = ApplicationBuilder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("cancel", cancel))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    print("Bot is starting... Press Ctrl+C to stop.")
    app.run_polling()

if __name__ == "__main__":
    main()