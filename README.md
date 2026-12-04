# Fake-Job-Description-Detector
An intelligent Fake Job Description Detector built using Python and Machine Learning to identify fraudulent job postings. The system analyzes job descriptions and classifies them as **Real or Fake**, helping job seekers avoid online recruitment scams and make safer career decisions.

# JobShield AI
### Fake Job Description Detector | NLP + Machine Learning | Streamlit

JobShield AI is a student project that helps screen job postings for potentially suspicious recruitment patterns. It combines text preprocessing, word/character TF-IDF features, a trained classification pipeline, and explainable phrase indicators.

> **Important:** This tool is a screening aid, not a guarantee or a substitute for independently verifying an employer, recruiter, website, or job offer.

---

## 1. Project structure

Keep the following structure. The training notebook expects the dataset at the exact path shown.

```text
Fake_Job_Description_Detector/
├── dataset/
│   └── fake_job_postings.csv       # Add your labeled dataset here
├── notebook/
│   └── Fake_Job_Detection.ipynb    # Data checks, NLP, model training/evaluation
├── model/
│   ├── fake_job_model.pkl          # Created by the notebook after training
│   └── jobshield_history.sqlite3   # Created by the app when history is used
├── app.py                           # Streamlit application
├── requirements.txt                 # Python dependencies
├── README.md                         # This guide
└── SOURCE_REVIEW.md                  # Source and test notes
```

The `model/` folder may initially contain only `.gitkeep`. The trained model and local history database are generated when you run the project.

## 2. What the project does

- Cleans job-description text: HTML/script/style removal, lowercase normalization, whitespace cleanup, and URL/email token preservation.
- Combines selected job-posting fields during training.
- Uses word-level and character-level TF-IDF representations.
- Compares Logistic Regression, Multinomial Naive Bayes, and Linear SVM in the notebook.
- Evaluates models with held-out metrics, including Macro F1 and a confusion matrix.
- Saves the selected fitted pipeline and label metadata for the app.
- Checks suspicious language patterns such as upfront fees, requests for sensitive information, unrealistic earnings, urgency, and unverified communication channels.
- Supports pasted text, sample postings, document extraction, batch CSV/XLSX screening, local history, and report exports, depending on the page and input format.

## 3. Requirements

- Windows, macOS, or Linux
- Python 3.10 or a compatible version supported by the packages in `requirements.txt`
- Internet connection for the initial package installation and Google Fonts (fonts fall back to local system fonts if unavailable)
- A labeled dataset for model training
- **Optional for image OCR:** Tesseract OCR installed separately on your computer. The Python package alone does not install the OCR engine.

## 4. Prepare the dataset

1. Obtain a properly labeled fake-job-postings dataset and review its license/source.
2. Rename the CSV to exactly:

   `fake_job_postings.csv`

3. Place it inside the project's `dataset` folder.
4. Confirm that it contains these columns:

   - `title`
   - `company_profile`
   - `description`
   - `requirements`
   - `benefits`
   - `fraudulent` — binary target

5. Confirm the dataset documentation's label meaning. The notebook expects `0 = Genuine/non-fraudulent` and `1 = Fraudulent`; **verify this mapping against your dataset before training**.

The notebook intentionally stops if the target or required columns are missing, or if it does not find both binary classes. It does not train from an unlabeled sample-submission file.

## 5. Install and train the model

### Step 1 — Open the project folder

Extract the project ZIP. Open the extracted `Fake_Job_Description_Detector` folder in VS Code.

### Step 2 — Create a virtual environment (recommended)

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt instead:

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

### Step 3 — Install dependencies

Run the following from the project root (the folder containing `app.py` and `requirements.txt`):

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 4 — Train the model in the notebook

1. Start Jupyter from the project root:

   ```bash
   jupyter notebook
   ```

   Or open VS Code and select the project's `.venv` Python interpreter.

2. Open `notebook/Fake_Job_Detection.ipynb`.
3. If using the Jupyter terminal, set the working directory to the `notebook` folder before running cells, because the notebook uses `../dataset/fake_job_postings.csv` and `../model/fake_job_model.pkl`.
4. Run the notebook cells from top to bottom.
5. Review the dataset validation, model comparison, classification report, and confusion matrix.
6. The notebook writes the trained artifact to:

   `model/fake_job_model.pkl`

Do not skip the dataset validation or evaluation cells.

## 6. Start the Streamlit application

After the model file has been created, open a terminal in the **project root** and run:

```bash
python -m streamlit run app.py
```


Streamlit will print a local URL, usually:

`http://localhost:8501`

Open that URL in your browser. Keep the terminal running while you use the app.

## 7. How to use the pages

- **Dashboard:** Overview of the project and model path.
- **Text Analysis:** Paste a complete job description or load a sample, then analyze it.
- **Document Analysis:** Upload a supported file, review extracted text, and run the screening.
- **Batch Analysis:** Upload a CSV or Excel file and select the column containing job-posting text.
- **History:** Review locally saved screening results. History is stored in `model/jobshield_history.sqlite3`.
- **Reports:** Review or export available analysis records.
- **Project Information:** Read the project overview and limitations.

For a document, always inspect the extracted text first. Scanned PDFs may need OCR before their text can be extracted; image uploads use Tesseract OCR.

## 8. Supported document formats

| Format | Extraction method |
|---|---|
| TXT, MD, CSV, TSV, HTML, HTM, JSON, XML | UTF-8 text decoding |
| PDF | PyMuPDF |
| DOCX | python-docx |
| PPTX | python-pptx |
| PNG, JPG/JPEG, TIF/TIFF, BMP | Tesseract OCR |

Maximum upload size in the application: **15 MB**.

## 9. Troubleshooting

### `Model missing: ... fake_job_model.pkl`

The model has not been trained yet. Add the labeled dataset and run the training notebook completely.

### Dataset not found

Check the filename and location:

`dataset/fake_job_postings.csv`

### Required target/text column missing

Check the dataset headers. The notebook requires the five text columns and `fraudulent` target listed above.

### Streamlit command not found

Install requirements in the active virtual environment, then use:

```bash
python -m streamlit run app.py
```

### PDF/DOCX/PPTX extraction error

Confirm that the corresponding dependency installed successfully. Reinstall requirements if necessary.

### Image OCR returns empty text

Install the Tesseract OCR engine for your operating system and ensure its executable is available on PATH. OCR quality depends on image resolution and clarity.

### Fonts or animations look different

The app uses CSS and Google Fonts with system fallbacks. If Google Fonts cannot load, the app still uses fallback fonts. Browser settings, Streamlit updates, and reduced-motion accessibility preferences may affect animation appearance.

## 10. Privacy, safety, and limitations

- Text inference and history are stored locally by this app; the local SQLite history contains submitted text and results.
- Do not upload confidential, personal, or sensitive information unless you are permitted to process it.
- A model prediction is not proof that a job is genuine or fraudulent.
- Phrase indicators are explainable rules, not verified evidence.
- Confidence is a model output and should not be interpreted as a real-world certainty.
- Model quality depends on the dataset, label quality, class balance, and evaluation design.
- Independently verify company registration, official domains, recruiter identity, written offer details, and any request for payment or sensitive information.

## 11. Terminal commands — quick run (Windows)

Run these commands **from the project root**, in order. Dataset preparation and notebook training must be completed before starting the app.

```powershell
# 1. Create virtual environment
python -m venv .venv

# 2. Activate it (PowerShell)
.\.venv\Scripts\Activate.ps1

# 3. Install project packages
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4. Start Jupyter to train the model
jupyter notebook

# 5. After running all notebook cells and saving the model,
#    stop Jupyter if you want, then start the app from project root:
python -m streamlit run app.py
```

**Before step 4:** place `fake_job_postings.csv` in `dataset/` and verify its target labels.  
**Before step 5:** confirm `model/fake_job_model.pkl` exists.
