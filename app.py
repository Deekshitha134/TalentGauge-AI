from flask import Flask, render_template, request
import pickle
import re
import os
import PyPDF2
from nltk.corpus import stopwords

app = Flask(__name__)

# Upload folder
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load model and vectorizer
model = pickle.load(open('models/resume_model.pkl', 'rb'))
tfidf = pickle.load(open('models/tfidf_vectorizer.pkl', 'rb'))

# Stopwords
stop_words = set(stopwords.words('english'))
skills_dict = {

    'python developer': [
        'python',
        'flask',
        'django',
        'api',
        'sql',
        'git',
        'oop'
    ],

    'data science': [
        'python',
        'machine learning',
        'pandas',
        'numpy',
        'tensorflow',
        'sql',
        'statistics',
        'power bi'
    ],

    'web developer': [
        'html',
        'css',
        'javascript',
        'react',
        'node',
        'mongodb',
        'bootstrap'
    ],
    'information-technology': [
    'python',
    'sql',
    'flask',
    'machine learning',
    'git',
    'html',
    'css',
    'javascript'
]
    
    
}
# Clean text function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

# PDF text extraction
def extract_text_from_pdf(pdf_path):
    text = ""

    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)

        for page in reader.pages:
            extracted = page.extract_text()

            if extracted:
                text += extracted

    return text
def calculate_resume_score(resume_text, predicted_category):

    score = 0

    resume_text = resume_text.lower()

    category = predicted_category.lower()

    # Check if category exists
    if category in skills_dict:

        required_skills = skills_dict[category]

        matched_skills = 0

        for skill in required_skills:

            if skill in resume_text:
                matched_skills += 1

        # Skill score
        skill_score = (matched_skills / len(required_skills)) * 80

        score += skill_score

    # Resume length score
    word_count = len(resume_text.split())

    if word_count > 150:
        score += 20

    return round(score)
def get_missing_skills(resume_text, predicted_category):

    resume_text = resume_text.lower()

    category = predicted_category.lower()

    missing_skills = []

    if category in skills_dict:

        required_skills = skills_dict[category]

        for skill in required_skills:

            if skill not in resume_text:
                missing_skills.append(skill)

    return missing_skills
# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():

    if 'resume_file' not in request.files:
        return "No file uploaded"

    file = request.files['resume_file']

    if file.filename == '':
        return "No selected file"

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)

    file.save(filepath)

    # Extract text
    resume_text = extract_text_from_pdf(filepath)

    # Clean text
    cleaned = clean_text(resume_text)

    # Convert to vector
    vector = tfidf.transform([cleaned])

    # Predict
    prediction = model.predict(vector)
    predicted_category = prediction[0]

    resume_score = calculate_resume_score(
    resume_text,
    predicted_category
    )
    missing_skills = get_missing_skills(
    resume_text,
    predicted_category
)

    
    return render_template(
    'index.html',
    prediction_text=f"Predicted Category: {predicted_category}",
    score=resume_score,
    missing_skills=missing_skills
)

# Run app
if __name__ == '__main__':
    app.run(debug=True)
