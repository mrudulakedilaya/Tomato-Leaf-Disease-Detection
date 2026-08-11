# Tomato Leaf Disease Detection using Machine Learning

## About the Project

This project is a Machine Learning based tomato leaf disease detection system. The aim of the project is to identify the disease present in a tomato leaf image using image processing and Machine Learning techniques.

Instead of using a CNN or deep learning model, this project uses traditional feature extraction techniques and a Random Forest classifier.

The system classifies tomato leaves into four categories:

- Early Blight
- Late Blight
- Leaf Mold
- Healthy

The dataset is not included in this GitHub repository because of its large size.

## Model and Feature Scaler

The trained Random Forest model is saved as:

`tomato_leaf_rf_model.pkl`

The model file is not included in this GitHub repository because of its file size.

The feature scaler used before prediction is included in the repository:

`feature_scaler.pkl`

## How the Project Works

The project takes a tomato leaf image as input and extracts useful information from the image.

The main steps are:

1. Load the tomato leaf image.
2. Extract image features.
3. Combine the extracted features.
4. Scale the features using StandardScaler.
5. Train the Machine Learning model.
6. Predict the disease from a new image.

## Feature Extraction

Three types of features are used in this project.

### HOG - Histogram of Oriented Gradients

HOG is used to capture the shape and edge information present in the leaf image.

### GLCM - Gray Level Co-occurrence Matrix

GLCM is used to extract texture information from the leaf image.

The project extracts texture properties such as:

- Contrast
- Dissimilarity
- Homogeneity
- Energy
- Correlation

### Color Histogram

A color histogram is used to capture the distribution of colors present in the image.

The features extracted using HOG, GLCM and Color Histogram are combined and used for classification.

## Machine Learning Algorithms

I tested the following Machine Learning algorithms for classifying tomato leaf diseases:

- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- 2KNN Classifier

After comparing the performance of these algorithms, Random Forest gave the best result for this dataset. Therefore, Random Forest was selected as the final classification algorithm for the project.

## Result

**Best Model:** Random Forest

**Accuracy:** 92.5%

The validation set contained 400 images, with 100 images from each of the four classes.

### Classification Results

| Class        | Precision | Recall | F1-Score |
| ------------ | --------: | -----: | -------: |
| Early Blight |      0.88 |   0.89 |     0.89 |
| Late Blight  |      0.89 |   0.86 |     0.87 |
| Leaf Mold    |      0.94 |   0.95 |     0.95 |
| Healthy      |      0.99 |   1.00 |     1.00 |

## Technologies Used

- Python
- Flask
- OpenCV
- NumPy
- Scikit-learn
- Scikit-image
- Joblib
- Matplotlib
- VS Code

## Web Application

A Flask web application was developed for the project.

The user can upload a tomato leaf image through the web interface. The application processes the image, extracts the required features and uses the trained Random Forest model to predict the disease.

The application also displays the confidence of the prediction.

## Project Structure

```text
Tomato-Leaf-Disease-Detection/
│
├── app.py
├── exp4.ipynb
├── feature_scaler.pkl
├── requirements.txt
├── README.md
│
├── static/
│   └── style.css
│
└── templates/
    ├── about.html
    ├── index.html
    └── predict.html