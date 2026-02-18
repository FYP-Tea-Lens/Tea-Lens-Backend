from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import uvicorn
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
from io import BytesIO
from datetime import datetime
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
import tempfile
import textwrap

# ---------------- FASTAPI APP ----------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- ML MODEL ----------------
MODEL_PATH = "TeaLens_InceptionV3_Final.h5"
model = tf.keras.models.load_model(MODEL_PATH)

labels = [
    "Algal Leaf",
    "Anthracnose",
    "Bird Eye Spot",
    "Brown Blight",
    "Gray Blight",
    "Healthy",
    "Red Leaf Spot",
    "White Spot"
]

# ---------------- PREPROCESS ----------------
def preprocess(image_bytes):
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img = img.resize((299, 299))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img


# ---------------- DISEASE PERCENTAGE FUNCTION ----------------
def calculate_disease_percentage(image_bytes):
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.resize(img, (299, 299))

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 1️⃣ Detect green leaf area
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([90, 255, 255])
    leaf_mask = cv2.inRange(hsv, lower_green, upper_green)

    total_leaf_pixels = np.sum(leaf_mask > 0)

    # 2️⃣ Detect diseased areas (brown/dark spots)
    lower_brown = np.array([5, 50, 50])
    upper_brown = np.array([20, 255, 255])
    disease_mask = cv2.inRange(hsv, lower_brown, upper_brown)

    disease_pixels = np.sum(disease_mask > 0)

    if total_leaf_pixels == 0:
        return 0

    percentage = (disease_pixels / total_leaf_pixels) * 100
    return round(percentage, 2)


# ---------------- PREDICT API ----------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img_bytes = await file.read()

    # Validate image
    try:
        img = Image.open(BytesIO(img_bytes)).convert("RGB")
    except:
        return {"error": "Invalid image: Unable to read file."}

    x = np.array(img)

    # CHECK 1: Too dark
    if x.mean() < 10:
        return {"error": "Invalid image: Image is too dark or blank."}

    # CHECK 2: Leaf validation
    try:
        img_cv = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        img_cv = cv2.resize(img_cv, (299, 299))
        hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)

        lower_green = np.array([25, 40, 40])
        upper_green = np.array([90, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)

        green_ratio = np.sum(mask > 0) / (299 * 299)

        if green_ratio < 0.05:
            return {"error": "Invalid image: This does not look like a leaf."}
    except:
        pass

    # MODEL Prediction
    img_array = preprocess(img_bytes)
    preds = model.predict(img_array)[0]
    best_idx = int(np.argmax(preds))
    confidence = float(preds[best_idx] * 100)

    if confidence < 40:
        return {"error": "Unknown image: Confidence too low to detect tea leaf disease."}

    # Calculate disease percentage
    disease_percentage = calculate_disease_percentage(img_bytes)

    return {
        "disease": labels[best_idx],
        "confidence": round(confidence, 2),
        "affected_area_percentage": disease_percentage
    }


# ---------------- PDF REPORT API ----------------
def draw_wrapped_text(c, text, x, y, max_width=80, line_height=14):
    lines = textwrap.wrap(text, width=max_width)
    for line in lines:
        c.drawString(x, y, line)
        y -= line_height
    return y


@app.post("/download-report")
async def download_report(
    disease: str = Form(...),
    confidence: str = Form(...),
    fertilizer: str = Form(...),
    prevention: str = Form(...),
    remedy: str = Form(...),
    affected_area: str = Form(...),
    image: UploadFile = File(...)
):
    img_bytes = await image.read()
    img_reader = ImageReader(BytesIO(img_bytes))

    temp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    c = canvas.Canvas(temp_pdf.name, pagesize=letter)
    width, height = letter

    c.setLineWidth(2)
    c.rect(20, 20, width - 40, height - 40)

    c.setFont("Helvetica-Bold", 22)
    c.drawCentredString(width / 2, height - 50, "TeaLens Disease Analysis Report")

    c.drawImage(img_reader, width/2-125, height - 330, width=200, height=200)

    y = height - 360

    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, y, "Diagnosis Summary:")
    c.setFont("Helvetica", 12)
    y -= 20
    y = draw_wrapped_text(c, f"Disease Identified: {disease}", 60, y)
    y = draw_wrapped_text(c, f"Confidence Level: {confidence}%", 60, y)
    y = draw_wrapped_text(c, f"Affected Area: {affected_area}%", 60, y)

    y -= 25
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, y, "Treatment Recommendation:")
    y -= 20
    c.setFont("Helvetica", 12)
    y = draw_wrapped_text(c, remedy, 60, y)

    y -= 25
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, y, "Fertilizer Recommendation:")
    y -= 20
    c.setFont("Helvetica", 12)
    y = draw_wrapped_text(c, fertilizer, 60, y)

    y -= 25
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, y, "Prevention Tips:")
    y -= 20
    c.setFont("Helvetica", 12)
    y = draw_wrapped_text(c, prevention, 60, y)

    c.setFont("Helvetica-Oblique", 10)
    timestamp = datetime.now().strftime("Generated on %Y-%m-%d | %H:%M:%S")
    c.drawString(40, 30, timestamp)

    c.save()

    return FileResponse(
        temp_pdf.name,
        media_type="application/pdf",
        filename="TeaLens_Report.pdf"
    )


# ---------------- RUN SERVER ----------------
if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)

