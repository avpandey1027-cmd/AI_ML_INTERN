
# AI-Powered Sentiment Analysis

A full-stack machine learning application for analyzing customer reviews and classifying them into three sentiment categories: **Positive, Negative, and Neutral**.

The application uses Natural Language Processing (NLP), TF-IDF feature extraction, and Logistic Regression for sentiment classification. The backend is developed using Python and Flask, while the frontend is built using HTML, CSS, and Vanilla JavaScript.

This project was developed as part of the Month 2 AI/ML Internship at 3Skill Intern Growth.

![Python](https://img.shields.io/badge/Python-3.14-blue)
![Flask](https://img.shields.io/badge/Flask-Backend-black)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange)
![Frontend](https://img.shields.io/badge/Frontend-Vercel-black)
![Backend](https://img.shields.io/badge/Backend-Render-purple)
![Status](https://img.shields.io/badge/Status-Deployed-green)

---

## Live Demo

| Component | Live URL |
|---|---|
| Frontend Application | [Open Live Website](https://ai-powered-sentiment-analysis-two.vercel.app/) |
| Backend REST API | [Open Backend API](https://ai-powered-sentiment-analysis-mb0f.onrender.com/) |
| API Health Check | [Check API Health](https://ai-powered-sentiment-analysis-mb0f.onrender.com/api/health) |

The frontend is deployed on Vercel, and the Flask backend with the trained machine learning model is deployed on Render.

**Note:** Depending on the Render service plan, the backend may take longer to respond after a period of inactivity due to cold-start behavior.

---

## 1. Project Overview

Customer reviews contain valuable information about customer satisfaction, product quality, and service performance. Manually analyzing a large number of reviews can be time-consuming.

This project automates sentiment analysis using machine learning and provides an interactive web application where users can enter customer reviews and receive sentiment predictions along with confidence scores and class probabilities.

### Project Objectives

- Perform text preprocessing and dataset cleaning.
- Identify and remove duplicate reviews.
- Prevent identical review overlap between training and testing datasets.
- Extract meaningful text features using TF-IDF.
- Train and compare multiple machine learning classifiers.
- Optimize model performance using hyperparameter tuning.
- Evaluate the model using internal and external test datasets.
- Develop a REST API for real-time sentiment prediction.
- Build a responsive and user-friendly web interface.
- Deploy the frontend and backend on cloud platforms.

---

## 2. Features

- Real-time customer review sentiment prediction.
- Three-class sentiment classification:
  - Positive
  - Negative
  - Neutral
- Prediction confidence score.
- Probability distribution for all sentiment classes.
- Responsive web interface.
- Shared text preprocessing across training, evaluation, and API prediction.
- Duplicate review detection and removal.
- Conflicting sentiment label detection.
- Stratified train-test splitting.
- Three-fold cross-validation.
- Machine learning model comparison.
- GridSearchCV hyperparameter tuning.
- Internal and external model evaluation.
- Automated evaluation report generation.
- Dataset distribution visualization.
- Internal and external confusion matrices.
- REST API input validation and error handling.
- Cloud-based frontend and backend deployment.

---

## 3. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.14 |
| Machine Learning | scikit-learn |
| Natural Language Processing | TF-IDF, Word N-grams |
| Data Processing | Pandas |
| Visualization | Matplotlib, Seaborn |
| Backend | Flask |
| REST API | Flask REST Endpoints |
| Cross-Origin Requests | Flask-CORS |
| Model Serialization | Joblib |
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Production Server | Gunicorn |
| Version Control | Git, GitHub |
| Backend Deployment | Render |
| Frontend Deployment | Vercel |
| Development Environment | Visual Studio Code |
| Notebook Environment | Jupyter Notebook |

---

## 4. System Architecture

```mermaid
flowchart TD
    A[Customer Review Dataset] --> B[Shared Text Preprocessing]
    B --> C[Dataset Cleaning and Duplicate Removal]
    C --> D[Stratified Train-Test Split]
    D --> E[TF-IDF Feature Extraction]
    E --> F[Machine Learning Model Comparison]
    F --> G[Hyperparameter Tuning]
    G --> H[Final Logistic Regression Model]
    H --> I[Serialized Joblib Pipeline]
    I --> J[Flask REST API on Render]
    K[External Test Dataset] --> L[Shared Text Preprocessing]
    L --> M[External Model Evaluation]
    I --> M
    N[Frontend on Vercel] --> J
    J --> O[Shared Text Preprocessing]
    O --> P[Sentiment Prediction]
    I --> P
    P --> N
```

### Application Workflow

1. The user enters a customer review through the web interface.
2. The frontend sends an HTTP POST request to the Flask backend.
3. The backend validates and preprocesses the review.
4. The TF-IDF vectorizer converts the cleaned text into numerical features.
5. The trained Logistic Regression model predicts the sentiment.
6. The backend returns the predicted sentiment, confidence score, and class probabilities.
7. The frontend displays the prediction results.

---

## 5. Project Structure

This project is maintained inside the AI_ML_Intern GitHub repository.

```text
AI_ML_Intern/
│
├── .gitignore
│
└── AI-PoweredSentimentAnalysis/
    │
    ├── backend/
    │   ├── app.py
    │   ├── train.py
    │   ├── evaluate_external.py
    │   ├── preprocessing.py
    │   └── requirements.txt
    │
    ├── data/
    │   ├── reviews.csv
    │   └── external_test.csv
    │
    ├── frontend/
    │   ├── index.html
    │   ├── styles.css
    │   ├── script.js
    │   └── config.js
    │
    ├── models/
    │   └── sentiment_pipeline.joblib
    │
    ├── notebooks/
    │   └── sentiment_analysis.ipynb
    │
    ├── reports/
    │   ├── evaluation_report.md
    │   ├── metrics.json
    │   ├── confusion_matrix.png
    │   ├── dataset_distribution.png
    │   ├── external_evaluation.json
    │   ├── external_predictions.csv
    │   ├── external_confusion_matrix.png
    │   └── external_evaluation_report.md
    │
    ├── requirements.txt
    ├── render.yaml
    ├── vercel.json
    └── README.md
```

### Important Files

| File | Description |
|---|---|
| `backend/app.py` | Flask REST API for sentiment prediction |
| `backend/train.py` | Dataset preparation, model training, tuning, and evaluation |
| `backend/evaluate_external.py` | External dataset evaluation |
| `backend/preprocessing.py` | Shared text preprocessing function |
| `data/reviews.csv` | Original customer review dataset |
| `data/external_test.csv` | Separate AI-generated evaluation samples |
| `models/sentiment_pipeline.joblib` | Serialized TF-IDF and Logistic Regression pipeline |
| `frontend/index.html` | Web application structure |
| `frontend/styles.css` | Responsive frontend styling |
| `frontend/script.js` | Frontend functionality and API integration |
| `frontend/config.js` | Backend API configuration |
| `render.yaml` | Render deployment configuration |
| `vercel.json` | Vercel deployment configuration |

---

## 6. Dataset Information

The original dataset contains 10,000 customer review records with three sentiment categories.

### Dataset Columns

| Column | Description |
|---|---|
| review_id | Unique identifier for each review record |
| review_text | Customer review text |
| sentiment | Target sentiment label |
| category | Product or service category |
| source | Source of the review |

### Original Dataset Distribution

| Sentiment | Number of Reviews |
|---|---:|
| Positive | 3,334 |
| Negative | 3,333 |
| Neutral | 3,333 |
| **Total** | **10,000** |

### Dataset Cleaning Results

| Description | Count |
|---|---:|
| Original dataset records | 10,000 |
| Original unique review texts | 300 |
| Repeated review entries | 9,700 |
| Missing rows removed | 0 |
| Empty rows removed | 0 |
| Invalid rows removed | 0 |
| Conflicting review texts | 0 |
| Conflicting rows removed | 0 |
| Duplicate rows removed | 9,700 |
| Final cleaned dataset | 300 |

Although the original dataset contains 10,000 records, only 300 unique review texts are available.

Duplicate reviews were removed after text preprocessing and before splitting the dataset into training and testing sets.

The original dataset remains unchanged on disk. Cleaning is performed programmatically during model training.

### Cleaned Dataset Distribution

| Sentiment | Unique Reviews |
|---|---:|
| Positive | 100 |
| Negative | 100 |
| Neutral | 100 |
| **Total** | **300** |

### Dataset Distribution Visualization

![Cleaned Dataset Distribution](reports/dataset_distribution.png)

---

## 7. Data Preprocessing

The project uses a shared preprocessing function defined in:

```text
backend/preprocessing.py
```

The same `clean_text()` function is used by:

- Model training
- External model evaluation
- Flask API predictions

### Text Preprocessing Steps

1. Convert review text to lowercase.
2. Remove URLs.
3. Remove unnecessary special characters.
4. Preserve English letters, numbers, apostrophes, and selected punctuation.
5. Remove extra whitespace.
6. Return normalized review text.

### Dataset Cleaning Steps

1. Remove missing review texts and sentiment labels.
2. Apply shared text preprocessing.
3. Remove empty cleaned reviews.
4. Normalize sentiment labels.
5. Remove unsupported sentiment labels.
6. Identify conflicting sentiment labels.
7. Remove conflicting reviews.
8. Remove duplicate normalized review texts.
9. Validate all three sentiment classes.

### Preprocessing Example

**Original review:**

```text
THIS Product is AMAZING!!! https://example.com
```

**Cleaned review:**

```text
this product is amazing!!!
```

Shared preprocessing ensures that training, external evaluation, and live API predictions follow the same text normalization logic.

---

## 8. Feature Extraction

The project uses Term Frequency-Inverse Document Frequency (TF-IDF) to convert text reviews into numerical feature vectors.

TF-IDF assigns importance to words based on their frequency within a document and their occurrence across the training corpus.

### TF-IDF Configuration

| Parameter | Value |
|---|---|
| N-gram range | (1, 2) |
| Minimum document frequency | 2 |
| Maximum features | 50,000 |

The use of unigrams and bigrams allows the model to learn individual words and short word combinations.

Examples:

- good
- excellent
- not good
- poor quality
- highly recommended

The TF-IDF vectorizer is fitted on training data through a scikit-learn pipeline, preventing vocabulary information from the held-out test set from being used during model fitting.

---

## 9. Machine Learning Models

The following machine learning algorithms were trained and compared.

### Logistic Regression

A supervised classification algorithm that estimates class probabilities and predicts sentiment categories.

Advantages:

- Efficient for text classification.
- Supports multiclass classification.
- Provides class probability estimates.
- Suitable for sparse TF-IDF features.

### Linear Support Vector Machine

A classification algorithm that identifies decision boundaries between sentiment classes.

Advantages:

- Effective for high-dimensional text features.
- Suitable for sparse datasets.
- Strong classification performance.

### Multinomial Naive Bayes

A probabilistic classification algorithm commonly used for text classification tasks.

Advantages:

- Computationally efficient.
- Suitable for non-negative text features.
- Provides a useful baseline for text classification.

---

## 10. Train-Test Split

The cleaned dataset was divided using stratified sampling.

| Parameter | Value |
|---|---|
| Total unique reviews | 300 |
| Training ratio | 80% |
| Testing ratio | 20% |
| Training samples | 240 |
| Testing samples | 60 |
| Random state | 42 |
| Stratified sampling | Yes |
| Exact review overlap | 0 |

Duplicate reviews were removed before splitting the dataset.

An additional overlap check was performed to ensure that no identical normalized review appeared in both training and testing datasets.

---

## 11. Model Comparison

The candidate models were evaluated using three-fold cross-validation with macro F1 scoring.

| Model | CV Macro F1 | Test Accuracy | Test Macro F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.9750 | 1.0000 | 1.0000 |
| Linear SVM | 0.9791 | 1.0000 | 1.0000 |
| Multinomial Naive Bayes | 0.9751 | 1.0000 | 1.0000 |

Logistic Regression was selected for the final pipeline because it provides class probability estimates suitable for the application's confidence and probability visualization features.

Although Linear SVM achieved a slightly higher initial cross-validation score, Logistic Regression was selected based on its probability estimation capability and comparable classification performance.

---

## 12. Hyperparameter Tuning

GridSearchCV was used to optimize the Logistic Regression classifier.

### Parameter Grid

```python
parameter_grid = {
    "classifier__C": [0.5, 1.0, 2.0]
}
```

### Tuning Configuration

| Parameter | Value |
|---|---|
| Cross-validation folds | 3 |
| Scoring metric | Macro F1 |
| Maximum iterations | 1200 |
| Class weight | Balanced |
| Random state | 42 |

### Best Parameters

```python
{
    "classifier__C": 0.5
}
```

### Best Cross-Validation Score

```text
0.9792
```

The final model consists of:

```text
TF-IDF Vectorizer + Tuned Logistic Regression
```

---

## 13. Internal Model Evaluation

The final model was evaluated on the held-out test dataset containing 60 unique reviews.

### Internal Evaluation Results

| Metric | Score |
|---|---:|
| Accuracy | 100.00% |
| Weighted Precision | 100.00% |
| Weighted Recall | 100.00% |
| Weighted F1 Score | 100.00% |
| Macro F1 Score | 100.00% |
| Best CV Macro F1 | 97.92% |
| Correct predictions | 60 |
| Incorrect predictions | 0 |

### Classification Report

| Sentiment | Precision | Recall | F1 Score | Support |
|---|---:|---:|---:|---:|
| Negative | 1.00 | 1.00 | 1.00 | 20 |
| Neutral | 1.00 | 1.00 | 1.00 | 20 |
| Positive | 1.00 | 1.00 | 1.00 | 20 |

### Internal Confusion Matrix

| Actual / Predicted | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 20 | 0 | 0 |
| Neutral | 0 | 20 | 0 |
| Positive | 0 | 0 | 20 |

![Internal Confusion Matrix](reports/confusion_matrix.png)

### Important Evaluation Note

The internal evaluation produced 100% accuracy on the supplied dataset.

However, the original dataset contains highly repetitive review texts and may contain regular or templated language patterns.

Although exact duplicate reviews were removed and no identical review overlap was found, these results do not establish perfect real-world sentiment classification performance.

A separate external evaluation was conducted to assess the model on additional review examples.

---

## 14. External Model Evaluation

A separate dataset containing 60 AI-generated customer review samples was used for preliminary out-of-dataset evaluation.

These reviews were not used for model training or hyperparameter tuning.

### External Dataset Information

| Description | Value |
|---|---|
| Dataset source | AI-generated sample reviews |
| Total external reviews | 60 |
| Positive reviews | 20 |
| Negative reviews | 20 |
| Neutral reviews | 20 |
| Duplicate external reviews | 0 |
| Exact overlap with original dataset | 0 |
| Used for model training | No |

### External Evaluation Results

| Metric | Score |
|---|---:|
| Accuracy | 70.00% |
| Weighted Precision | 71.08% |
| Weighted Recall | 70.00% |
| Weighted F1 Score | 68.05% |
| Macro F1 Score | 68.05% |
| Correct predictions | 42 |
| Incorrect predictions | 18 |

### External Classification Report

| Sentiment | Precision | Recall | F1 Score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.73 | 0.40 | 0.52 | 20 |
| Neutral | 0.66 | 0.95 | 0.78 | 20 |
| Positive | 0.75 | 0.75 | 0.75 | 20 |

### External Confusion Matrix

| Actual / Predicted | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 8 | 8 | 4 |
| Neutral | 0 | 19 | 1 |
| Positive | 3 | 2 | 15 |

![External Confusion Matrix](reports/external_confusion_matrix.png)

### Internal vs External Performance

| Metric | Internal Testing | External Testing |
|---|---:|---:|
| Test samples | 60 | 60 |
| Accuracy | 100.00% | 70.00% |
| Weighted Precision | 100.00% | 71.08% |
| Weighted Recall | 100.00% | 70.00% |
| Weighted F1 Score | 100.00% | 68.05% |
| Macro F1 Score | 100.00% | 68.05% |
| Correct predictions | 60 | 42 |
| Incorrect predictions | 0 | 18 |
| Exact review overlap | 0 | 0 |

### External Evaluation Interpretation

The difference between internal and external evaluation results indicates that the model performs better on review patterns represented in the original dataset.

Negative sentiment classification requires particular improvement because its external recall is only 40%.

The limited number of unique training reviews may restrict the model's ability to classify unfamiliar vocabulary, complex expressions, and diverse sentiment patterns.

The external dataset consists of AI-generated examples rather than independently collected real customer reviews. Therefore, the external accuracy of 70% should be interpreted as a preliminary evaluation result rather than a verified real-world accuracy estimate.

---

## 15. Model Serialization

The trained machine learning pipeline is serialized using Joblib.

```text
models/sentiment_pipeline.joblib
```

The saved pipeline contains:

- Fitted TF-IDF vectorizer.
- Trained Logistic Regression classifier.

The shared text preprocessing function is applied before passing reviews into the serialized pipeline.

The Flask API loads the saved pipeline instead of retraining the model for every prediction request.

This allows the trained model to be reused for local and cloud-based predictions without repeating the training process.

---

## 16. REST API Documentation

The backend provides REST endpoints using Flask.

### Base URLs

**Local Development:**

```text
http://127.0.0.1:5000
```

**Production:**

```text
https://ai-powered-sentiment-analysis-mb0f.onrender.com
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API service information |
| GET | `/api/health` | Service and model health status |
| POST | `/api/predict` | Customer review sentiment prediction |

### GET /api/health

Checks whether the backend service is running and the trained model can be loaded.

**Production endpoint:**

```text
https://ai-powered-sentiment-analysis-mb0f.onrender.com/api/health
```

**Example response:**

```json
{
    "status": "ok",
    "model_loaded": true
}
```

### POST /api/predict

Accepts customer review text and returns the predicted sentiment, confidence score, and class probabilities.

**Production endpoint:**

```text
https://ai-powered-sentiment-analysis-mb0f.onrender.com/api/predict
```

**Request headers:**

```text
Content-Type: application/json
```

**Request body:**

```json
{
    "review": "THIS Product is AMAZING!!! https://example.com"
}
```

**Actual locally tested response:**

```json
{
    "confidence": 0.4171,
    "probabilities": {
        "Negative": 0.2339,
        "Neutral": 0.349,
        "Positive": 0.4171
    },
    "review": "THIS Product is AMAZING!!! https://example.com",
    "sentiment": "Positive"
}
```

The predicted sentiment corresponds to the class with the highest estimated probability.

The confidence score represents the model's highest predicted class probability. It does not guarantee that the prediction is correct.

### Input Validation

The prediction endpoint validates:

- Valid JSON object.
- Review field data type.
- Empty or whitespace-only reviews.
- Maximum review length of 5,000 characters.
- Reviews containing no valid alphanumeric text after preprocessing.
- Model availability.

### HTTP Status Codes

| Status Code | Description |
|---|---|
| 200 | Successful request |
| 400 | Invalid request or review |
| 500 | Internal prediction error |
| 503 | Model or service unavailable |

### Invalid Review Example

**Request:**

```json
{
    "review": "https://example.com"
}
```

**Response:**

```json
{
    "error": "Please enter a review containing valid text."
}
```

**HTTP Status:** `400 Bad Request`

---

## 17. API Preprocessing Consistency Testing

The API was tested using both raw and normalized versions of the same review.

### Raw Review

```text
THIS Product is AMAZING!!! https://example.com
```

### Cleaned Review

```text
this product is amazing!!!
```

### Test Results

| Output | Raw Review | Cleaned Review |
|---|---:|---:|
| Sentiment | Positive | Positive |
| Confidence | 0.4171 | 0.4171 |
| Negative probability | 0.2339 | 0.2339 |
| Neutral probability | 0.3490 | 0.3490 |
| Positive probability | 0.4171 | 0.4171 |

Both requests returned identical sentiment predictions and probabilities.

This verifies preprocessing consistency for the tested review.

### Local API Testing Status

| Test | Status |
|---|---|
| Health endpoint | Passed |
| Model loading | Passed |
| Raw review prediction | Passed |
| Cleaned review prediction | Passed |
| Prediction consistency | Passed |
| URL-only review validation | Passed |

### Live Application Testing

The deployed application was manually tested using customer review inputs.

The frontend successfully returned sentiment predictions from the backend. However, some negative and mixed-sentiment reviews were incorrectly classified.

### Observed Misclassification Example

| Description | Result |
|---|---|
| Input review | The dilevery was good but product was very harmful |
| Expected overall sentiment | Negative |
| Predicted sentiment | Positive |

This observation is consistent with the external evaluation results, particularly the low recall for negative sentiment.

The current model is retained as the internship project implementation, and these limitations are documented for future improvement.

---

## 18. Frontend Application

The frontend is developed using HTML, CSS, and Vanilla JavaScript.

It communicates with the Flask backend through REST API requests.

### Frontend Features

- Customer review input.
- Real-time sentiment prediction.
- Sentiment result display.
- Confidence score visualization.
- Class probability visualization.
- Example review inputs.
- Loading and error handling.
- Responsive layout.

### Live Frontend

[Open AI-Powered Sentiment Analysis](https://ai-powered-sentiment-analysis-two.vercel.app/)

Local frontend and backend integration testing has been completed.

The deployed frontend communicates with the Flask backend hosted on Render.

---

## 19. Local Installation and Setup

### Prerequisites

- Python 3.14
- Git
- Visual Studio Code
- A modern web browser

The project was developed and tested locally using Python 3.14.0.

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate to the project directory:

```bash
cd AI_ML_Intern/AI-PoweredSentimentAnalysis
```

If the project already exists locally, open the AI-PoweredSentimentAnalysis folder in Visual Studio Code.

### Step 2: Create a Virtual Environment

Using Windows PowerShell:

```powershell
py -3.14 -m venv .venv
```

Alternatively, using uv:

```powershell
uv venv --python 3.14 .venv
```

Use either method, not both.

### Step 3: Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

Then activate the virtual environment again.

For macOS or Linux:

```bash
source .venv/bin/activate
```

### Step 4: Verify Python Version

```bash
python --version
```

Expected local development version:

```text
Python 3.14.0
```

### Step 5: Install Dependencies

Using pip:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Alternatively, using uv:

```bash
uv pip install -r requirements.txt
```

### Step 6: Train the Machine Learning Model

Run the following command from the project root:

```bash
python backend/train.py
```

The training script generates or updates:

```text
models/sentiment_pipeline.joblib
reports/metrics.json
reports/evaluation_report.md
reports/confusion_matrix.png
reports/dataset_distribution.png
```

If a compatible trained model already exists, retraining is not required for every API startup.

### Step 7: Run External Evaluation

```bash
python backend/evaluate_external.py
```

The external evaluation script generates or updates:

```text
reports/external_evaluation.json
reports/external_predictions.csv
reports/external_confusion_matrix.png
reports/external_evaluation_report.md
```

### Step 8: Start the Flask Backend

```bash
python backend/app.py
```

The backend runs at:

```text
http://127.0.0.1:5000
```

Health check:

```text
http://127.0.0.1:5000/api/health
```

Keep the backend terminal running.

### Step 9: Configure the Frontend

Open:

```text
frontend/config.js
```

For local development, set the local backend URL:

```javascript
window.APP_CONFIG = {
    API_BASE_URL: "http://127.0.0.1:5000"
};
```

For production deployment, use:

```javascript
window.APP_CONFIG = {
    API_BASE_URL: "https://ai-powered-sentiment-analysis-mb0f.onrender.com"
};
```

Do not commit the localhost configuration when updating the production deployment.

### Step 10: Start the Frontend

Open a new terminal from the project root and activate the virtual environment if required.

```powershell
cd frontend
```

```powershell
python -m http.server 5500
```

Open the following URL in a browser:

```text
http://localhost:5500
```

Alternatively, the frontend can be started using the VS Code Live Server extension.

---

## 20. Testing the REST API

### Local Health Check

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/health"
```

### Production Health Check

```powershell
Invoke-RestMethod -Uri "https://ai-powered-sentiment-analysis-mb0f.onrender.com/api/health"
```

### Local Sentiment Prediction

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/predict" -Method Post -ContentType "application/json" -Body '{"review":"I love this product."}' | ConvertTo-Json -Depth 5
```

### Production Sentiment Prediction

```powershell
Invoke-RestMethod -Uri "https://ai-powered-sentiment-analysis-mb0f.onrender.com/api/predict" -Method Post -ContentType "application/json" -Body '{"review":"I love this product."}' | ConvertTo-Json -Depth 5
```

### Preprocessing Consistency Test

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/predict" -Method Post -ContentType "application/json" -Body '{"review":"THIS Product is AMAZING!!! https://example.com"}' | ConvertTo-Json -Depth 5
```

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/predict" -Method Post -ContentType "application/json" -Body '{"review":"this product is amazing!!!"}' | ConvertTo-Json -Depth 5
```

### Invalid Review Test

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/predict" -Method Post -ContentType "application/json" -Body '{"review":"https://example.com"}'
```

The invalid review test is expected to return HTTP 400.

---

## 21. Cloud Deployment

The application uses separate frontend and backend deployments.

| Component | Deployment Platform |
|---|---|
| Flask REST API | Render |
| Machine Learning Model | Render |
| HTML/CSS/JavaScript Frontend | Vercel |
| Source Code | GitHub |

### Deployment Architecture

```mermaid
flowchart LR
    A[User Browser] --> B[Vercel Frontend]
    B -->|HTTPS REST API| C[Render Flask Backend]
    C --> D[Shared Text Preprocessing]
    D --> E[TF-IDF and Logistic Regression]
    E --> C
    C -->|JSON Response| B
```

### Backend Deployment on Render

The Flask backend and trained machine learning model are hosted on Render.

**Live Backend:**

[https://ai-powered-sentiment-analysis-mb0f.onrender.com](https://ai-powered-sentiment-analysis-mb0f.onrender.com/)

### Render Deployment Configuration

| Setting | Value |
|---|---|
| Service Type | Web Service |
| Runtime | Python |
| Repository | AI_ML_Intern |
| Branch | main |
| Root Directory | AI-PoweredSentimentAnalysis |
| Health Check Path | /api/health |

**Build command:**

```bash
pip install -r backend/requirements.txt
```

**Start command:**

```bash
gunicorn backend.app:app --bind 0.0.0.0:$PORT
```

**Recommended Python version environment variable:**

```text
PYTHON_VERSION=3.14.0
```

The selected Render runtime must support the project's Python and dependency versions.

The deployed scikit-learn version should match the version used to serialize the trained model.

Ensure that the following model artifact is available in the deployed repository:

```text
models/sentiment_pipeline.joblib
```

### Production Health Check

[Check Backend Health](https://ai-powered-sentiment-analysis-mb0f.onrender.com/api/health)

Expected response:

```json
{
    "status": "ok",
    "model_loaded": true
}
```

### Frontend Deployment on Vercel

The static frontend is hosted on Vercel.

**Live Frontend:**

[https://ai-powered-sentiment-analysis-two.vercel.app/](https://ai-powered-sentiment-analysis-two.vercel.app/)

### Vercel Deployment Configuration

| Setting | Value |
|---|---|
| Repository | AI_ML_Intern |
| Branch | main |
| Framework Preset | Other |
| Root Directory | AI-PoweredSentimentAnalysis/frontend |
| Build Command | Not required |
| Output Directory | . |
| Install Command | Not required for static frontend |

### Production API Configuration

File:

```text
frontend/config.js
```

```javascript
window.APP_CONFIG = {
    API_BASE_URL: "https://ai-powered-sentiment-analysis-mb0f.onrender.com"
};
```

### Production CORS Configuration

The recommended production CORS environment variable for the Render backend is:

```text
CORS_ORIGINS=https://ai-powered-sentiment-analysis-two.vercel.app
```

The configured frontend origin should not contain a trailing slash.

This configuration restricts browser cross-origin API access to the specified frontend origin.

CORS is not a substitute for API authentication or rate limiting.

### Deployment Status

| Component | Status |
|---|---|
| Local backend development | Completed |
| Local frontend development | Completed |
| Local API testing | Completed |
| Local frontend integration | Completed |
| GitHub repository upload | Completed |
| Render backend deployment | Completed |
| Vercel frontend deployment | Completed |
| Live sentiment prediction | Manually tested |
| Production CORS restriction | Verification pending |
| Production load testing | Not performed |
| Production monitoring | Not implemented |

The application is deployed and available for demonstration. Prediction accuracy remains subject to the documented model limitations.

---

## 22. Generated Reports and Visualizations

The project automatically generates evaluation reports, metrics, prediction records, and visualizations.

| Report | Description |
|---|---|
| [Evaluation Report](reports/evaluation_report.md) | Internal evaluation and model comparison |
| [Metrics JSON](reports/metrics.json) | Internal evaluation metrics |
| [Confusion Matrix](reports/confusion_matrix.png) | Internal prediction visualization |
| [Dataset Distribution](reports/dataset_distribution.png) | Cleaned dataset class distribution |
| [External Evaluation Report](reports/external_evaluation_report.md) | External model evaluation |
| [External Metrics](reports/external_evaluation.json) | External evaluation metrics |
| [External Predictions](reports/external_predictions.csv) | Actual and predicted sentiment labels |
| [External Confusion Matrix](reports/external_confusion_matrix.png) | External prediction visualization |

Reports can be regenerated by running:

```bash
python backend/train.py
```

```bash
python backend/evaluate_external.py
```

---

## 23. Project Limitations

- The original dataset contains 10,000 records but only 300 unique review texts.
- The final model is trained on 240 unique reviews.
- Limited vocabulary may affect predictions on unfamiliar reviews.
- Internal accuracy may be influenced by regular or templated review patterns.
- Removing exact duplicates does not eliminate all semantic similarities.
- External evaluation uses AI-generated samples rather than independently collected real customer reviews.
- Negative sentiment classification requires further improvement.
- External negative sentiment recall is only 40%.
- The model may incorrectly classify negative reviews as Positive or Neutral.
- Mixed-sentiment reviews containing contrasting expressions such as "but" and "however" may be incorrectly classified.
- The model may struggle with sarcasm, irony, spelling mistakes, ambiguous expressions, and complex sentences.
- TF-IDF does not provide deep contextual language understanding.
- The current preprocessing approach is primarily designed for English text.
- Predicted confidence scores are not guarantees of prediction correctness.
- The API does not currently include authentication or rate limiting.
- Cloud-hosted backend instances may experience cold-start delays.
- Production load capacity and long-term reliability have not been evaluated.

The project is intended for educational purposes and demonstrates an end-to-end machine learning and full-stack development workflow.

It should not be treated as a fully validated commercial sentiment analysis system.

---

## 24. Future Improvements

- Collect a larger and more diverse customer review dataset.
- Improve vocabulary coverage.
- Evaluate the model using independently collected real customer reviews.
- Improve negative sentiment recall.
- Include more mixed-sentiment and negation-based training examples.
- Explore character-level TF-IDF features.
- Improve handling of spelling mistakes.
- Explore advanced NLP preprocessing techniques.
- Compare transformer-based models such as BERT and DistilBERT.
- Implement multilingual sentiment classification.
- Explore probability calibration.
- Add low-confidence prediction indicators.
- Implement batch sentiment analysis.
- Add CSV file upload functionality.
- Develop sentiment analytics dashboards.
- Implement API authentication and rate limiting.
- Add automated unit and integration tests.
- Implement automated CI/CD testing pipelines.
- Add production monitoring and logging.

---

## 25. Troubleshooting

### Model File Not Found

Run:

```bash
python backend/train.py
```

Verify that the following file exists:

```text
models/sentiment_pipeline.joblib
```

### API Returns HTTP 503

- Verify that the model artifact exists.
- Check the installed scikit-learn version.
- Check backend or Render logs.
- Verify the model file path.

### Frontend Cannot Connect to Backend

- Ensure that the Flask server is running.
- Verify the backend URL in `frontend/config.js`.
- Check the browser developer console.
- Verify CORS configuration.
- Test the `/api/health` endpoint.
- Check the Render service deployment status.

### Module Not Found Error

Activate the virtual environment and install dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
```

```bash
python -m pip install -r requirements.txt
```

Alternatively:

```bash
uv pip install -r requirements.txt
```

### Flask Development Server Warning

The Flask development server is intended for local development and testing.

Gunicorn is used for production deployment on Render.

### Render Cold Start

Depending on the selected Render service plan, an idle backend instance may sleep.

The first request after inactivity may take longer to complete.

Wait for the backend to become available and retry the prediction request.

### Model Version Compatibility

If the serialized model cannot be loaded, verify that the installed scikit-learn version matches the version used during model training.

Retrain the model in a compatible environment if necessary.

### Incorrect Sentiment Prediction

An incorrect prediction does not necessarily indicate an API or frontend error.

The model may misclassify unfamiliar, ambiguous, negative, or mixed-sentiment reviews due to limited training data and vocabulary coverage.

Refer to the external evaluation report and documented project limitations for further details.

### Production Frontend Using Localhost

Verify that `frontend/config.js` contains the production backend URL:

```javascript
window.APP_CONFIG = {
    API_BASE_URL: "https://ai-powered-sentiment-analysis-mb0f.onrender.com"
};
```

Commit and push the corrected configuration if necessary.

---

## 26. Project Brief Alignment

The supplied Month 2 internship project brief specifies a Streamlit interface.

This implementation uses an alternative full-stack architecture consisting of:

- Flask REST API
- HTML
- CSS
- Vanilla JavaScript

The machine learning workflow, preprocessing, model comparison, hyperparameter tuning, evaluation metrics, and visualizations are retained.

The alternative architecture separates the machine learning backend from the frontend and enables independent cloud deployment of both components.

If Streamlit is a mandatory submission requirement, approval should be obtained from the internship evaluator before submitting this alternative frontend implementation.

---

## 27. Project Demonstration Checklist

- Explain the sentiment classification problem.
- Describe the original dataset and its columns.
- Explain duplicate review detection and removal.
- Show the cleaned dataset distribution.
- Explain shared text preprocessing.
- Explain TF-IDF feature extraction.
- Describe the three machine learning algorithms.
- Explain stratified train-test splitting.
- Explain cross-validation and GridSearchCV.
- Present internal evaluation results.
- Present external evaluation results.
- Explain the difference between internal and external accuracy.
- Demonstrate the Flask REST API.
- Demonstrate frontend sentiment prediction.
- Explain prediction confidence and probabilities.
- Demonstrate the live Vercel application.
- Explain the Render backend deployment.
- Discuss observed prediction errors.
- Discuss dataset limitations and future improvements.

### Project Links

| Resource | Link |
|---|---|
| Live Application | [Vercel Frontend](https://ai-powered-sentiment-analysis-two.vercel.app/) |
| Backend API | [Render Backend](https://ai-powered-sentiment-analysis-mb0f.onrender.com/) |
| Backend Health | [API Health Check](https://ai-powered-sentiment-analysis-mb0f.onrender.com/api/health) |
| Internal Evaluation | [Evaluation Report](reports/evaluation_report.md) |
| External Evaluation | [External Evaluation Report](reports/external_evaluation_report.md) |

---

## 28. Conclusion

The AI-Powered Sentiment Analysis project demonstrates an end-to-end machine learning workflow, including dataset preparation, natural language processing, feature extraction, model training, hyperparameter tuning, evaluation, model serialization, REST API development, frontend integration, and cloud deployment.

The final TF-IDF and Logistic Regression pipeline achieved:

- 100% accuracy on the internal held-out test dataset.
- 70% accuracy on a separate AI-generated external test dataset.
- 97.92% best cross-validation macro F1 score.
- 68.05% external macro F1 score.

Shared preprocessing was implemented to maintain consistent text normalization across training, external evaluation, and live API predictions.

The Flask backend and trained machine learning model were deployed on Render, while the frontend application was deployed on Vercel.

The deployed application demonstrates real-time sentiment prediction through a web-based interface.

The difference between internal and external evaluation results highlights the importance of diverse training data, independent evaluation, contextual language understanding, and continuous model improvement.

Overall, this project demonstrates the practical integration of machine learning, natural language processing, REST API development, frontend development, and cloud deployment.

---

## 29. Author

**Abhinav Pandey**

- Education: B.Tech in Computer Science and Engineering
- Role: AI/ML Intern
- Organization: 3Skill Intern Growth
- Project: AI-Powered Sentiment Analysis
- Internship Project: Month 2

---

Developed as part of an AI/ML internship project to demonstrate practical machine learning, natural language processing, REST API development, full-stack application integration, and cloud deployment.
