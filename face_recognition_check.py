import face_recognition_models
import face_recognition

# 1. Load the images from your folder
img1 = face_recognition.load_image_file("image1.png")
img2 = face_recognition.load_image_file("image2.png")
img3 = face_recognition.load_image_file("image3.png")

# 2. Get the face encodings (the "digital signatures")
# We take the first face found in each image [0]
encoding1 = face_recognition.face_encodings(img1)[0]
encoding2 = face_recognition.face_encodings(img2)[0]
encoding3 = face_recognition.face_encodings(img3)[0]

# 3. Calculate the distance (lower distance = more similar)
dist_1_to_2 = face_recognition.face_distance([encoding1], encoding2)[0]
dist_1_to_3 = face_recognition.face_distance([encoding1], encoding3)[0]

print(f"Distance between 1 and 2: {dist_1_to_2:.4f}")
print(f"Distance between 1 and 3: {dist_1_to_3:.4f}")

# 4. Compare which one is more similar
if dist_1_to_2 < dist_1_to_3:
    print("Result: image1 face is more similar to image2 face")
else:
    print("Result: image1 face is more similar to image3 face")

