const reviewInput = document.querySelector('#review-input');
const analyzeButton = document.querySelector('#analyze-btn');
const errorMessage = document.querySelector('#error-message');
const charCount = document.querySelector('#char-count');
const API_BASE_URL = (window.APP_CONFIG?.API_BASE_URL || '').replace(/\/$/, '');

const sentimentDetails = {
  Positive: { description: 'This review expresses a positive customer experience.', symbol: '✦', className: 'sentiment-positive' },
  Negative: { description: 'This review expresses dissatisfaction or a negative experience.', symbol: '↘', className: 'sentiment-negative' },
  Neutral: { description: 'This review appears factual or emotionally neutral.', symbol: '◌', className: 'sentiment-neutral' }
};

reviewInput.addEventListener('input', () => {
  charCount.textContent = `${reviewInput.value.length.toLocaleString()} / 5,000`;
});

document.querySelector('#clear-btn').addEventListener('click', () => {
  reviewInput.value = '';
  charCount.textContent = '0 / 5,000';
  errorMessage.hidden = true;
  reviewInput.focus();
});

document.querySelectorAll('.example-chip').forEach((button) => {
  button.addEventListener('click', () => {
    reviewInput.value = button.dataset.example;
    charCount.textContent = `${reviewInput.value.length} / 5,000`;
    errorMessage.hidden = true;
    reviewInput.focus();
  });
});

function renderResult(data) {
  const details = sentimentDetails[data.sentiment] || sentimentDetails.Neutral;
  const resultPanel = document.querySelector('.result-panel');
  resultPanel.classList.remove('sentiment-positive', 'sentiment-negative', 'sentiment-neutral');
  resultPanel.classList.add(details.className);
  document.querySelector('#empty-state').hidden = true;
  document.querySelector('#result-content').hidden = false;
  document.querySelector('#sentiment-label').textContent = data.sentiment;
  document.querySelector('#sentiment-symbol').textContent = details.symbol;
  document.querySelector('#result-description').textContent = details.description;
  const confidence = Math.round(data.confidence * 100);
  document.querySelector('#confidence-value').textContent = `${confidence}%`;
  document.querySelector('#confidence-bar').style.width = `${confidence}%`;
  const list = document.querySelector('#probability-list');
  list.replaceChildren();
  Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]).forEach(([label, value]) => {
    const percent = Math.round(value * 100);
    const item = document.createElement('div');
    item.className = 'probability-item';
    const name = document.createElement('span'); name.textContent = label;
    const track = document.createElement('div'); track.className = 'probability-track';
    const fill = document.createElement('span'); fill.style.width = `${percent}%`; track.append(fill);
    const score = document.createElement('strong'); score.textContent = `${percent}%`;
    item.append(name, track, score); list.append(item);
  });
}

async function analyzeReview() {
  const review = reviewInput.value.trim();
  errorMessage.hidden = true;
  if (!review) {
    errorMessage.textContent = 'Please enter a review before analyzing.';
    errorMessage.hidden = false;
    reviewInput.focus();
    return;
  }
  if (!API_BASE_URL || API_BASE_URL.includes('YOUR-RENDER-SERVICE')) {
    errorMessage.textContent = 'Connect the frontend to your deployed Render API by updating frontend/config.js.';
    errorMessage.hidden = false;
    return;
  }
  analyzeButton.disabled = true;
  analyzeButton.querySelector('span:first-child').textContent = 'Analyzing review…';
  try {
    const response = await fetch(`${API_BASE_URL}/api/predict`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ review })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Unable to analyze this review.');
    renderResult(data);
  } catch (error) {
    errorMessage.textContent = error.message.includes('Failed to fetch')
      ? 'Could not reach the API. Check the Render service URL and service status.' : error.message;
    errorMessage.hidden = false;
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.querySelector('span:first-child').textContent = 'Analyze sentiment';
  }
}

analyzeButton.addEventListener('click', analyzeReview);
reviewInput.addEventListener('keydown', (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') analyzeReview();
});

async function checkApiStatus() {
  const status = document.querySelector('#service-status');
  try {
    if (!API_BASE_URL || API_BASE_URL.includes('YOUR-RENDER-SERVICE')) throw new Error('Not configured');
    const response = await fetch(`${API_BASE_URL}/api/health`);
    if (!response.ok) throw new Error('Unavailable');
    status.textContent = 'Connected and ready';
    document.querySelector('.status-dot').style.background = '#4c9a6b';
  } catch {
    status.textContent = 'Configure API URL';
  }
}
checkApiStatus();
