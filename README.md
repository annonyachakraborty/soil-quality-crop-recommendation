# Soil & Crop Analytics

A machine learning-based crop recommendation system with basic soil condition assessment.

## Project Overview

This academic project analyzes soil nutrients and environmental conditions to recommend crops using a Random Forest Classifier.

This updated academic project features an interactive dashboard and machine learning-based crop recommendation.

## Key Features

- Interactive agricultural analytics dashboard
- Seven soil and environmental input parameters
- Machine learning-based crop recommendation
- Crop prediction probability visualization
- Basic pH-based soil assessment
- Low-confidence prediction warning
- Out-of-range input validation

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib

## Dataset

| Parameter | Value |
|---|---|
| Total samples | 2,200 |
| Input features | 7 |
| Crop classes | 22 |
| Missing values | 0 |
| Duplicate rows | 0 |

[Dataset Source](https://github.com/PAIshanMadusha/crop-recommendation-model/blob/main/dataset/Crop_recommendation.csv)

## Model Performance

| Metric | Result |
|---|---|
| Algorithm | Random Forest Classifier |
| Decision trees | 100 |
| Training samples | 1,760 |
| Testing samples | 440 |
| Test accuracy | 99.55% |
| Correct predictions | 438 |
| Incorrect predictions | 2 |

## Application Screenshots

### Dashboard Overview

![Dashboard Overview](screenshots/dashboard-overview.png)

### Model Statistics

![Dashboard](screenshots/dashboard.png)

### Input Parameters

![Input Form](screenshots/input-form.png)

### Crop Prediction Result

![Prediction Result](screenshots/prediction-result.png)

### Invalid Input Testing

![Invalid Input](screenshots/invalid-input.png)

### Input Validation

![Input Validation](screenshots/input-validation.png)

## Installation and Usage

Create a Python virtual environment:

    python -m venv .venv

Install required libraries:

    .venv\Scripts\python.exe -m pip install -r requirements.txt

Download the dataset from the linked source and save it as:

    dataset/Crop_recommendation.csv

Train the model:

    .venv\Scripts\python.exe train_model.py

Run the application:

    .venv\Scripts\python.exe -m streamlit run app.py

Open http://localhost:8501 in your browser.

## Limitations

- Test accuracy does not guarantee real-world crop suitability.
- Soil assessment is based on pH only.
- Comprehensive soil quality classification is not implemented.
- The low-confidence threshold is experimental.
- Model probabilities are not calibrated guarantees.
- This project is intended for educational purposes.

## Future Improvements

- Comprehensive soil quality classification
- Real-world agricultural data validation
- Improved confidence estimation
- Regional crop recommendations

## Project Team

Originally developed as an academic group project by:

- Ananya Chakraborty
- Afnan Tabassum
- Samiya Islam

**Department:** Information and Communication Engineering

**University:** Daffodil International University
