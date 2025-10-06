import face_recognition
import cv2
import os

# --- Step 1: Load known image safely ---
image_path = "abi.jpeg"
if not os.path.exists(image_path):
    raise FileNotFoundError(f"Image not found: {image_path}")

known_image = face_recognition.load_image_file(image_path)
known_encodings = face_recognition.face_encodings(known_image)

if len(known_encodings) == 0:
    raise ValueError("No faces found in the known image! Try a clearer, front-facing photo.")
known_encoding = known_encodings[0]
print("✅ Known face encoding created successfully.")

# --- Step 2: Start webcam capture ---
video = cv2.VideoCapture(0)
if not video.isOpened():
    raise RuntimeError("❌ Could not open webcam. Check camera permissions or index (try 1 or 2).")

print("🎥 Starting video stream (press 'q' to quit)...")

while True:
    ret, frame = video.read()
    if not ret:
        print("⚠️ Frame not captured, check webcam.")
        break

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --- Step 3: Detect and compare faces ---
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        match = face_recognition.compare_faces([known_encoding], face_encoding, tolerance=0.5)
        name = "Unknown"

        if match[0]:
            name = "Student"
            print("✅ Attendance Marked!")

        # Draw rectangle around face
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0) if name != "Unknown" else (0, 0, 255), 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow('Face Recognition Attendance', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
