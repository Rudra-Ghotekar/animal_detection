# Animal Detection & Classification System

A Machine Learning-based web application that predicts animal categories from uploaded images using Python and Flask.

## Overview

This project allows users to upload an animal image and get its predicted category along with the model's confidence score through a simple web interface.

## Features

- Upload animal images for classification
- Predict animal categories using Machine Learning
- Display prediction results and confidence score
- Flask-based web interface
- Responsive and user-friendly UI
- Unsplash API integration for animal-related images

## Tech Stack

- Python
- Machine Learning
- Flask
- HTML
- CSS
- Kaggle Dataset
- Unsplash API

## Workflow

1. Upload an animal image.
2. Process the image for prediction.
3. The ML model classifies the image.
4. Display the predicted category and confidence score.

## Project Structure

```text
animal_detection/
├── app.py
├── model/
├── dataset/
├── static/
│   ├── css/
│   ├── images/
│   └── uploads/
├── templates/
│   └── index.html
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Rudra-Ghotekar/animal_detection.git
cd animal_detection
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python app.py
```

Open `http://127.0.0.1:5000/` in your browser.

## Application Screenshots

### Homepage

![Homepage](screenshots/WildLens-Homepage.png)

### Prediction Result

![Prediction Result](screenshots/WildLens-Output.webp)

## Future Improvements

- Add more animal categories
- Improve model accuracy
- Enhance image preprocessing
- Deploy the application online

## Author

**Rudra Ghotekar**

- [GitHub](https://github.com/Rudra-Ghotekar)
- [LinkedIn](https://in.linkedin.com/in/rudra-ghotekar-4169693b6)
