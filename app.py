from flask import Flask, render_template, request, url_for
import os
import cv2
import numpy as np
import joblib
from skimage.feature import hog, graycomatrix, graycoprops

# Initialize Flask
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Load model + scaler
model = joblib.load("tomato_leaf_rf_model.pkl")
scaler = joblib.load("feature_scaler.pkl")
categories = ["Early_blight", "Late_blight", "Leaf_Mold", "healthy"]

# -------- Feature Extraction --------
def extract_features(image):
    image = cv2.resize(image, (256, 256))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Color histogram
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()

    # HOG features
    hog_feats, _ = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), block_norm="L2-Hys", visualize=True)

    # GLCM texture features
    glcm = graycomatrix(gray, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                        symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast').mean()
    dissimilarity = graycoprops(glcm, 'dissimilarity').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    energy = graycoprops(glcm, 'energy').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    texture_feats = [contrast, dissimilarity, homogeneity, energy, correlation]

    return np.hstack([hist, hog_feats, texture_feats])

# -------- Routes --------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        file = request.files.get('image')
        if not file or file.filename == '':
            return render_template('predict.html', error="No file uploaded")

        # Create upload folder if not exists
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

        # Save uploaded image
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        # Read + preprocess
        img = cv2.imread(filepath)
        if img is None:
            return render_template('predict.html', error="Invalid image file")

        # Extract features & predict
        features = extract_features(img).reshape(1, -1)
        features_scaled = scaler.transform(features)
        pred = model.predict(features_scaled)[0]
        pred_proba = model.predict_proba(features_scaled)[0]
        confidence = round(np.max(pred_proba) * 100, 2)

        # ✅ Pass RELATIVE image path (for browser display)
        image_url = f'uploads/{file.filename}'

        return render_template(
            'predict.html',
            image_url=image_url,
            prediction=categories[pred],
            confidence=confidence
        )

    return render_template('predict.html')

# -------- Run Server --------
if __name__ == "__main__":
    app.run(debug=True)
