
# AI-Powered Sentiment Analysis

A full-stack machine learning application for analyzing customer reviews and classifying them into three sentiment categories: **Positive, Negative, and Neutral**.

The application uses Natural Language Processing (NLP), TF-IDF feature extraction, and Logistic Regression for sentiment classification. The backend is developed using Python and Flask, while the frontend is built using HTML, CSS, and Vanilla JavaScript.

This project was developed as part of the Month 2 AI/ML Internship at 3Skill Intern Growth.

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
- Prepare the application for cloud deployment.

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
- Cloud deployment configuration.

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
| Frontend | HTML5, CSS3, JavaScript |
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
    I --> J[Flask REST API]
    K[External Test Dataset] --> L[Shared Text Preprocessing]
    L --> M[External Model Evaluation]
    I --> M
    N[HTML CSS JavaScript Frontend] --> J
    J --> O[Shared Text Preprocessing]
    O --> P[Sentiment Prediction]
    I --> P
    P --> N
```

---

## 5. Project Structure

```text
AI-PoweredSentimentAnalysis/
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
├── .gitignore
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

The original dataset contains 10,000 customer reviews with three sentiment categories.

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

Shared preprocessing ensures that training and live API predictions follow the same text normalization logic.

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

The following machine learning algorithms were trained and compared:

### Logistic Regression

A supervised classification algorithm that estimates class probabilities and predicts sentiment categories.

### Linear Support Vector Machine

A classification algorithm that identifies decision boundaries between sentiment classes.

### Multinomial Naive Bayes

A probabilistic classification algorithm commonly used for text classification tasks.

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

The limited number of unique training reviews may restrict the model's ability to understand unfamiliar vocabulary, complex expressions, and diverse sentiment patterns.

The external dataset consists of AI-generated examples rather than independently collected real customer reviews. Therefore, the external accuracy of 70% should be interpreted as a preliminary evaluation result rather than a verified real-world accuracy estimate.

---

## 15. Model Serialization

The trained machine learning pipeline is serialized using Joblib.

```text
models/sentiment_pipeline.joblib
```

The saved pipeline contains:

- Fitted TF-IDF vectorizer
- Trained Logistic Regression classifier

The shared text preprocessing function is applied before passing reviews into the serialized pipeline.

The Flask API loads the saved pipeline instead of retraining the model for every prediction request.

This reduces API startup and prediction overhead.

---

## 16. REST API Documentation

The backend provides REST endpoints using Flask.

### Base URL

```text
http://127.0.0.1:5000
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API service information |
| GET | `/api/health` | Service and model health status |
| POST | `/api/predict` | Customer review sentiment prediction |

### GET /api/health

Checks whether the backend service is running and the trained model can be loaded.

**Example response:**

```json
{
    "status": "ok",
    "model_loaded": true
}
```

### POST /api/predict

Accepts customer review text and returns the predicted sentiment, confidence score, and class probabilities.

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

**Actual tested response:**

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

### API Testing Status

| Test | Status |
|---|---|
| Health endpoint | Passed |
| Model loading | Passed |
| Raw review prediction | Passed |
| Cleaned review prediction | Passed |
| Prediction consistency | Passed |
| URL-only review validation | Passed |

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

Local frontend and backend integration testing has been completed.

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

```bash
cd AI-PoweredSentimentAnalysis
```

If the project already exists locally, open the project folder in Visual Studio Code.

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

```bash
python -m pip install --upgrade pip
```

```bash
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

Set the local backend URL:

```javascript
window.APP_CONFIG = {
    API_BASE_URL: "http://127.0.0.1:5000"
};
```

### Step 10: Start the Frontend

Open a new terminal from the project root.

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

### Health Check

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/health"
```

### Sentiment Prediction

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/predict" -Method Post -ContentType "application/json" -Body '{"review":"I love this product."}' | ConvertTo-Json -Depth 5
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

The application is designed for separate frontend and backend deployment.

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

1. Push the project to a GitHub repository.
2. Sign in to Render.
3. Create a new Web Service or use the included Blueprint.
4. Connect the GitHub repository.
5. Select the Python runtime.
6. Keep the service root directory at the repository root.
7. Configure the following build and start commands.

**Build command:**

```bash
pip install -r backend/requirements.txt
```

**Start command:**

```bash
gunicorn backend.app:app --bind 0.0.0.0:$PORT
```

**Health check path:**

```text
/api/health
```

**Python version environment variable:**

```text
PYTHON_VERSION=3.14.0
```

Confirm that the selected Render runtime supports this Python version and the project's dependency versions before deployment.

The deployed scikit-learn version should match the version used to serialize the trained model.

Ensure that the following model artifact is available in the deployed repository:

```text
models/sentiment_pipeline.joblib
```

After deployment, verify the backend using:

```text
https://YOUR-RENDER-SERVICE.onrender.com/api/health
```

Expected response:

```json
{
    "status": "ok",
    "model_loaded": true
}
```

### Frontend Deployment on Vercel

1. Copy the deployed Render backend URL.
2. Open `frontend/config.js`.
3. Replace the local backend URL with the deployed Render URL.

```javascript
window.APP_CONFIG = {
    API_BASE_URL: "https://YOUR-RENDER-SERVICE.onrender.com"
};
```

4. Commit and push the updated configuration to GitHub.
5. Sign in to Vercel.
6. Import the GitHub repository.
7. Configure the frontend project.

| Setting | Value |
|---|---|
| Framework Preset | Other |
| Root Directory | frontend |
| Build Command | Not required |
| Output Directory | . |
| Install Command | Not required for static frontend |

8. Deploy the frontend.
9. Open the deployed website.
10. Verify sentiment prediction and API integration.

### Production CORS Configuration

After deploying the frontend, configure the following environment variable in Render:

```text
CORS_ORIGINS=https://YOUR-VERCEL-PROJECT.vercel.app
```

Replace the placeholder with the actual deployed frontend origin.

This restricts browser cross-origin API access to the configured frontend origin. CORS is not a substitute for API authentication or rate limiting.

### Deployment Status

- Local backend: Tested
- Local frontend: Tested
- Local API integration: Tested
- Render deployment: Pending verification
- Vercel deployment: Pending verification

Production deployment URLs will be added after successful deployment and testing.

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
- The model may struggle with sarcasm, irony, ambiguous expressions, and complex sentences.
- The current preprocessing approach is primarily designed for English text.
- Predicted confidence scores are not guarantees of prediction correctness.
- The API does not currently include authentication or rate limiting.
- Production deployment performance has not yet been verified.

---

## 24. Future Improvements

- Collect a larger and more diverse customer review dataset.
- Improve vocabulary coverage.
- Evaluate the model using independently collected real customer reviews.
- Improve negative sentiment recall.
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
- Implement CI/CD pipelines.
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

### Module Not Found Error

Activate the virtual environment and install dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
```

```bash
python -m pip install -r requirements.txt
```

### Flask Development Server Warning

The Flask development server is intended for local development and testing.

Use Gunicorn for production deployment on Render.

### Render Cold Start

Depending on the selected Render service plan, an idle backend instance may sleep.

The first request after inactivity may take longer to complete.

### Model Version Compatibility

If the serialized model cannot be loaded, verify that the installed scikit-learn version matches the version used during model training.

Retrain the model in a compatible environment if necessary.

---

## 26. Project Brief Alignment

The supplied Month 2 internship project brief specifies a Streamlit interface.

This implementation uses an alternative full-stack architecture consisting of:

- Flask REST API
- HTML
- CSS
- Vanilla JavaScript

The machine learning workflow, preprocessing, model comparison, hyperparameter tuning, evaluation metrics, and visualizations are retained.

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
- Discuss dataset limitations and future improvements.

---

## 28. Conclusion

The AI-Powered Sentiment Analysis project demonstrates an end-to-end machine learning workflow, including dataset preparation, natural language processing, feature extraction, model training, hyperparameter tuning, evaluation, model serialization, REST API development, and frontend integration.

The final TF-IDF and Logistic Regression pipeline achieved 100% accuracy on the internal held-out test dataset and 70% accuracy on a separate AI-generated external test dataset.

Shared preprocessing was implemented to maintain consistent text normalization across training, external evaluation, and live API predictions.

The results demonstrate the feasibility of automated customer review sentiment classification while highlighting the importance of diverse training data and independent real-world evaluation.

---

## 29. Author

**Abhinav Pandey**

- B.Tech in Computer Science and Engineering
- AI/ML Intern
- Organization: 3Skill Intern Growth
- Project: AI-Powered Sentiment Analysis
- Internship Project: Month 2

---

Developed as part of an AI/ML internship project to demonstrate practical machine learning, natural language processing, REST API development, and full-stack application integration.
