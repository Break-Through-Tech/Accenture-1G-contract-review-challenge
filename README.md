
# ContractAI: AI-Powered Contract Review and Risk Assessment

**Accenture × Break Through Tech AI Studio | Fall 2026**

An end-to-end machine learning solution designed to support commercial contract review through automated clause classification, explainable risk assessment, and an interactive application.

---

### 👥 **Team Members**

| Name | GitHub Handle | Contribution |
|---|---|---|
| Sylvia Lamia | [@sylvialamia05-ux](https://github.com/sylvialamia05-ux) | Data preprocessing, ModernBERT model training and fine-tuning, comparative training experiments, classification threshold optimization, model selection and evaluation, explainable risk assessment framework, model integration, frontend design and development, backend development, and end-to-end development of the ContractAI Streamlit application, including interactive dashboards and downloadable reports. |
| Rashi Patel | [@rashi-codes-123](https://github.com/rashi-codes-123) | Exploratory data analysis, data preprocessing, contract chunking, chunking methodology optimization, tokenization, baseline evaluation, performance analysis, and bert-base-uncased training experimentation. |
| Safi | [@thmfirst50-jpg](https://github.com/thmfirst50-jpg) | Baseline model development using TF-IDF and logistic regression, model training, and baseline performance evaluation. |
| Sowmika | [@sowmika07237](https://github.com/sowmika07237) | Exploratory data analysis, final presentation development, and visualization of project findings. |

---

## 🎯 **Project Highlights**

- Developed a multi-label natural language processing (NLP) system to identify 41 categories of contractual clauses.
- Explored and processed 510 real commercial contracts from the Contract Understanding Atticus Dataset (CUAD).
- Experimented with multiple contract chunking strategies, increasing strict training annotation coverage from 69.02% to 100% through annotation-aware preprocessing.
- Established a traditional machine learning baseline using TF-IDF and logistic regression.
- Fine-tuned ModernBERT and achieved a validation Micro F1 score of **80.99%** and Macro F1 score of **63.17%**.
- Improved validation Macro F1 from 0.428 in the initial pilot run to 0.632 in the selected model configuration.
- Developed an explainable, rule-based risk assessment framework incorporating clause severity, potentially missing clauses, restrictive language, and ambiguity.
- Generated preliminary risk assessments for all 510 CUAD contracts using existing annotations and contractual text.
- Built ContractAI, an interactive application integrating the trained ModernBERT model with the risk assessment framework.
- Implemented PDF and text file uploads, direct text input, visual risk summaries, detailed risk explanations, and downloadable JSON reports.
- Incorporated responsible AI principles by emphasizing transparency, explainability, model limitations, and human oversight.

---

## 👩🏽‍💻 **Setup and Installation**

### Prerequisites

Before running the project, ensure that you have:

- Python 3
- Git
- Jupyter Notebook or Google Colab
- Access to the CUAD dataset
- Access to the trained ModernBERT model files

### 1. Clone the Repository

The integrated ContractAI application is currently available on the `sylvia` branch.

```bash
git clone -b sylvia https://github.com/Break-Through-Tech/Accenture-1G-contract-review-challenge.git
```

Navigate to the project directory:

```bash
cd Accenture-1G-contract-review-challenge
```

### 2. Set Up the Environment

Create a Python virtual environment:

```bash
python3 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

For Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

Install the project's dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Install additional dependencies required by the integrated application:

```bash
python3 -m pip install streamlit pypdf pandas torch transformers
```

### 4. Download the Dataset

The project uses the Contract Understanding Atticus Dataset (CUAD).

The dataset is available through the Atticus Project:

https://www.atticusprojectai.org/cuad

Download the dataset and place the CUAD JSON file in the project's `data/` directory.

```text
data/CUADv1.json
```

The notebooks and scripts provide the workflow for data exploration, preprocessing, contract splitting, chunking, tokenization, and model development.

### 5. Set Up the Trained Model

Due to the size of the trained ModernBERT model, its weights are stored separately from the GitHub repository.

Download the selected three-epoch model from the team's shared model storage and place the extracted files in:

```text
models/full_3_epochs/
```

The directory should contain the trained model weights, model configuration, and tokenizer files.

Access to these model files is required to run ContractAI.

### 6. Run the Project Notebooks

The project's notebooks document the machine learning development process, including:

- Exploratory data analysis
- Dataset splitting
- Contract chunking
- Tokenization and data preparation
- Baseline model development
- ModernBERT training and evaluation
- Risk classification
- Integrated contract review

Open the notebooks using Jupyter Notebook or Google Colab and follow the corresponding preprocessing and training instructions.

Some notebooks may require adjustments to local file paths or access to shared model files.

### 7. Launch ContractAI

From the project's root directory, run:

```bash
python3 -m streamlit run frontend/app.py
```

The application will open in your browser, typically at:

```text
http://localhost:8501
```

Users can then upload a contract or paste contractual text directly into the application to generate a clause classification and risk assessment report.

### Repository Structure

```text
Accenture-1G-contract-review-challenge/
│
├── data/                 # Dataset and processed data
├── docs/                 # Technical documentation
├── frontend/
│   ├── app.py            # Streamlit user interface
│   └── backend.py        # Model inference and risk assessment
├── notebooks/            # ML development and experiments
├── results/              # Generated risk assessment results
├── scripts/              # Data processing scripts
├── models/               # Trained model files (download separately)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🏗️ **Project Overview**

### Background

This project was developed during the Fall 2026 Break Through Tech AI Studio program in collaboration with Accenture.

Commercial contracts often contain lengthy and complex legal provisions that require significant time and attention to review. Important clauses may be distributed throughout a document, making it difficult for reviewers to efficiently identify contractual obligations, restrictions, and potential risks.

Traditional keyword-based approaches can be limited because contractual provisions may express similar legal concepts using different terminology and sentence structures.

Our challenge was to explore how machine learning and natural language processing could support a more efficient and explainable contract review process.

### Project Objective

Our primary objective was to develop a system capable of:

- Automatically identifying relevant contractual clause categories.
- Processing long and complex commercial agreements.
- Recognizing contextual relationships within legal language.
- Identifying potentially restrictive or ambiguous provisions.
- Assigning explainable contract review priorities.
- Presenting model predictions through an accessible user interface.

Rather than replacing legal professionals, our solution is designed to support human decision-making and help reviewers focus their attention on provisions that may require further examination.

### Our Solution: ContractAI

ContractAI integrates a fine-tuned transformer model, a rule-based risk assessment framework, and an interactive Streamlit application.

The system follows three primary stages:

1. **Detect:** Identify relevant contractual clause categories using ModernBERT.
2. **Prioritize:** Apply explainable risk indicators to determine contract review priority.
3. **Present:** Display predictions, risk scores, and contributing factors through an interactive application.

### Application Workflow

```mermaid
flowchart TD
    A[Upload Contract or Paste Text] --> B[Text Extraction and Preprocessing]
    B --> C[Tokenization and Overlapping Windows]
    C --> D[Fine-Tuned ModernBERT]
    D --> E[Multi-Label Clause Classification]
    E --> F[Rule-Based Risk Assessment]
    B --> F
    F --> G[Overall Review Priority]
    G --> H[Interactive Dashboard and Detailed Results]
    H --> I[Downloadable JSON Report]
```

The application allows users to analyze complete commercial agreements or individual contractual passages without requiring knowledge of machine learning or programming.

---

## 📊 **Data Exploration**

### Dataset Overview

We used the Contract Understanding Atticus Dataset (CUAD), a publicly available, expert-annotated legal NLP dataset designed to support automated commercial contract review.

CUAD contains real commercial contracts publicly filed with the U.S. Securities and Exchange Commission (SEC).

| Dataset Characteristic | Value |
|---|---:|
| Commercial contracts | 510 |
| Clause categories | 41 |
| Question-answer entries | 20,910 |
| Entries with annotated answers | 6,702 |
| Entries without annotated answers | 14,208 |
| Average contract length | Approximately 8,000 words |

The dataset includes categories such as:

- Non-Compete
- Exclusivity
- Uncapped Liability
- Cap on Liability
- Governing Law
- Termination for Convenience
- Insurance
- Intellectual Property Ownership Assignment
- Agreement Date
- Effective Date
- Expiration Date

### Exploratory Data Analysis

Our exploratory data analysis identified several challenges that influenced our preprocessing and model development decisions.

#### Class Imbalance

Clause categories were not equally represented across the dataset.

For example, Source Code Escrow appeared in only 13 of the 510 contracts, while Uncapped Liability appeared in 111 contracts.

This imbalance made it more difficult for the model to learn patterns associated with rare categories.

#### Long Contract Lengths

Commercial contracts contained approximately 8,000 words on average, exceeding the input limits commonly used by traditional transformer models.

This required us to develop strategies for dividing contracts into smaller passages while preserving important contextual information.

#### Negative Labels

A substantial portion of the dataset consisted of clause categories without annotated answers.

This created an imbalanced classification environment in which a model could achieve relatively high accuracy by frequently predicting that a clause category was absent.

#### Complex Legal Language

Contractual provisions can express similar obligations or restrictions through different wording.

This motivated our transition from traditional word-based features to contextual transformer-based language representations.

### Dataset Splitting

To reduce information leakage, contracts were divided into training, validation, and testing sets at the contract level before downstream preprocessing.

| Dataset Split | Contracts | Percentage |
|---|---:|---:|
| Training | 326 | 64% |
| Validation | 82 | 16% |
| Testing | 102 | 20% |
| **Total** | **510** | **100%** |

Each contract remained within a single dataset split, preventing overlapping passages from the same contract from appearing across different sets.

```mermaid
pie showData
    title Contract-Level Dataset Distribution
    "Training" : 326
    "Validation" : 82
    "Testing" : 102
```

### Contract Chunking

Because commercial contracts exceeded standard model input limits, we experimented with multiple chunking strategies.

Our objective was to divide documents into manageable passages while minimizing the number of contractual clauses interrupted by chunk boundaries.

| Chunking Version | Method | Strict Training Coverage |
|---|---|---:|
| V1 | Fixed windows | 69.02% |
| V2 | Increased overlap | 75.59% |
| V3 | Annotation-aware boundaries | 100.00% |

The first approach used fixed boundaries, which occasionally divided annotated clauses across multiple chunks.

Increasing the overlap improved annotation coverage by preserving additional surrounding text.

The annotation-aware approach adjusted boundaries to keep known annotated answers intact, achieving 100% strict training coverage.

```mermaid
xychart-beta
    title "Historical Strict Training Annotation Coverage"
    x-axis ["Fixed Windows", "More Overlap", "Annotation-Aware"]
    y-axis "Coverage (%)" 0 --> 100
    bar [69.02, 75.59, 100]
```

**Important limitation:** These percentages represent historical training annotation coverage, not model accuracy. The first two approaches also included additional answer windows. Annotation-aware chunking relied on known answers and therefore cannot be directly applied to unseen contracts without annotations.

### Tokenization

We explored tokenization strategies to determine how contractual passages could fit within transformer input limits.

Initial tokenization experiments revealed that 1,103 chunks exceeded the traditional BERT limit of 512 tokens.

For ModernBERT, we adopted overlapping token windows:

| Tokenization Parameter | Value |
|---|---:|
| Traditional BERT input limit | 512 tokens |
| Chunks exceeding the BERT limit | 1,103 |
| ModernBERT window length | 1,024 tokens |
| Window overlap | 256 tokens |

Overlapping windows helped preserve contextual information when clauses appeared near passage boundaries.

During training, uncertain labels associated with partially contained clauses were ignored to reduce ambiguity in the training targets.

### Data Preprocessing Summary

Our preprocessing workflow included:

1. Extracting contractual text and annotations from CUAD.
2. Exploring document lengths and clause-category distributions.
3. Creating contract-level training, validation, and testing splits.
4. Experimenting with contract chunking strategies.
5. Preserving relationships between contractual passages and annotations.
6. Tokenizing text into overlapping model input windows.
7. Preparing multi-label classification targets.
8. Handling uncertain labels associated with partially contained clauses.

---

## 🧠 **Model Development**

### Baseline Model: TF-IDF and Logistic Regression

We established a traditional machine learning baseline using Term Frequency-Inverse Document Frequency (TF-IDF) and logistic regression.

TF-IDF transformed contractual text into numerical features based on word importance, while logistic regression generated clause-category predictions.

The baseline provided an initial understanding of how traditional word-based methods performed on the contractual classification task.

| Baseline Metric | Result |
|---|---:|
| Accuracy | 79.3% |
| Macro F1 | Approximately 0.24 |

Although the baseline achieved relatively high accuracy, its lower Macro F1 score indicated difficulties in identifying clause categories consistently, particularly those with fewer examples.

These results demonstrated that accuracy alone was insufficient for evaluating an imbalanced multi-label classification problem.

### Transformer Model: ModernBERT

Following our baseline experiments, we explored ModernBERT, a transformer-based language model capable of capturing contextual relationships within text.

ModernBERT was selected because contractual language often requires understanding the relationship between words, phrases, and surrounding provisions rather than relying solely on word frequency.

We fine-tuned ModernBERT for multi-label classification across all 41 CUAD clause categories.

### Training Experiments

Multiple training configurations were explored, beginning with a smaller pilot run and progressing to full training experiments.

| Training Experiment | Validation Macro F1 |
|---|---:|
| Pilot Run | 0.428 |
| Earlier Full Training Run | 0.506 |
| Selected Three-Epoch Run | 0.632 |

All three ModernBERT results were evaluated using the same 82 validation contracts.

The selected three-epoch configuration achieved the strongest documented validation Macro F1 score.

```mermaid
xychart-beta
    title "ModernBERT Validation Macro F1 Across Training Experiments"
    x-axis ["Pilot Run", "Earlier Full Run", "Selected Run"]
    y-axis "Macro F1" 0 --> 1
    bar [0.428, 0.506, 0.632]
```

Classification thresholds were tuned separately across experiments. Therefore, the performance improvements cannot be attributed solely to training duration.

### Selected Model Configuration

| Parameter | Value |
|---|---:|
| Model Architecture | ModernBERT |
| Classification Task | Multi-Label Classification |
| Number of Clause Categories | 41 |
| Training Epochs | 3 |
| Training Windows | 5,211 |
| Validation Contracts | 82 |
| Maximum Token Length | 1,024 |
| Window Overlap | 256 tokens |
| Classification Threshold | 0.45 |

The model produces a score for each clause category. A classification threshold is applied to determine which categories are predicted to be present.

### Explainable Risk Assessment Framework

Identifying contractual clause categories is only one part of the contract review process.

To make model predictions more actionable, we developed a separate rule-based risk assessment framework designed to help reviewers prioritize their attention.

The framework evaluates four factors:

| Risk Factor | Weight | Description |
|---|---:|---|
| Clause Severity | 35% | Evaluates the assigned severity of detected clause categories. |
| Potentially Missing Clauses | 25% | Identifies important clause categories that were not detected. |
| Restrictive Language | 25% | Identifies wording that may limit contractual rights or activities. |
| Ambiguity | 15% | Identifies potentially vague expressions that may require clarification. |

```mermaid
pie showData
    title Risk Assessment Factor Weights
    "Clause Severity" : 35
    "Potentially Missing Clauses" : 25
    "Restrictive Language" : 25
    "Ambiguity" : 15
```

### Risk Score Calculation

Each risk component is normalized before applying its assigned weight.

The overall contract risk score is calculated using the following formula:

```text
Risk Score = 100 × (
    0.35 × Clause Severity
  + 0.25 × Missing Clause Score
  + 0.25 × Restrictive Language Score
  + 0.15 × Ambiguity Score
)
```

### Clause Severity Classification

The 41 CUAD clause categories were assigned preliminary severity levels based on their potential relevance to contract review.

| Severity Level | Number of Categories |
|---|---:|
| High | 10 |
| Medium | 26 |
| Low | 5 |
| **Total** | **41** |

Examples of categories assigned high severity include:

- Uncapped Liability
- Cap on Liability
- Liquidated Damages
- Non-Compete
- Exclusivity
- Intellectual Property Ownership Assignment
- Change of Control
- Termination for Convenience
- Minimum Commitment
- Revenue/Profit Sharing

Administrative categories such as document name, agreement date, effective date, expiration date, and parties were assigned low severity.

The remaining categories were assigned medium severity.

These classifications represent preliminary review priorities rather than definitive legal judgments.

### Potentially Missing Clauses

The framework checks for five important clause categories:

- Cap on Liability
- Termination for Convenience
- Governing Law
- Agreement Date
- Expiration Date

Categories that are not detected contribute to the potentially missing clause score.

However, a missing prediction does not establish that a clause is absent, and not every category is necessarily appropriate for every contract.

### Restrictive Language and Ambiguity

The framework identifies potentially restrictive expressions, including:

- "Shall not"
- "Must not"
- "Prohibited"
- "Irrevocable"
- "Without prior written consent"
- "Sole discretion"

It also identifies potentially ambiguous expressions, including:

- "Reasonable efforts"
- "Best efforts"
- "As soon as practicable"
- "Where necessary"
- "As appropriate"

These expressions serve as review indicators rather than automatic determinations of contractual risk.

### Overall Review Priority

| Review Priority | Risk Score |
|---|---|
| Low | Below 40 |
| Medium | 40 to below 70 |
| High | 70–100 |

Preliminary risk assessments were generated for all 510 CUAD contracts using known dataset annotations and contractual text.

For the integrated application, predicted clause categories are used alongside the text-based risk indicators.

The risk assessment weights, severity assignments, and classification thresholds were manually designed for this research prototype and require further validation by legal professionals.

### Full-Stack Application Development

To make our machine learning solution accessible, we integrated the selected ModernBERT model and risk assessment framework into ContractAI.

The application was developed using Python and Streamlit.

#### Frontend Features

- Interactive dashboard displaying model validation metrics.
- PDF and text file uploads.
- Direct contractual text input.
- Overall contract risk scores.
- Low, medium, and high review-priority classifications.
- Detected clause-category tables.
- Individual model prediction scores.
- Visual clause risk distributions.
- Detailed explanations of contributing risk factors.
- Downloadable JSON analysis reports.
- Methodology page documenting the model and risk framework.

#### Backend Features

- Contract text extraction and preprocessing.
- Tokenization and overlapping window generation.
- Fine-tuned ModernBERT model inference.
- Multi-label clause classification.
- Classification threshold application.
- Rule-based risk calculations.
- Structured analysis output generation.
- Integration of model predictions with the frontend.

Users can upload a complete commercial agreement or directly paste contractual text from an online source, a client-provided document, or an individual provision requiring review.

---

## 📈 **Results & Key Findings**

### Selected ModernBERT Validation Performance

| Evaluation Metric | Result |
|---|---:|
| Micro F1 | **80.99%** |
| Macro F1 | **63.17%** |
| Micro Precision | **77.06%** |
| Micro Recall | **85.35%** |

```mermaid
xychart-beta
    title "Selected ModernBERT Validation Performance"
    x-axis ["Micro F1", "Macro F1", "Precision", "Recall"]
    y-axis "Score (%)" 0 --> 100
    bar [80.99, 63.17, 77.06, 85.35]
```

### Understanding the Results

Micro F1 measures performance across aggregated clause-category predictions, while Macro F1 gives equal importance to each individual category.

The difference between these metrics highlights the continued challenge of detecting less frequently represented clause categories.

The selected model achieved a Micro Recall of 85.35%, indicating that it identified a substantial proportion of positive clause-category labels in the validation set.

However, its Micro Precision of 77.06% also indicates that some predicted categories were false positives.

### Model Comparison Considerations

| Model | Evaluation Level | Reported Metric |
|---|---|---|
| TF-IDF + Logistic Regression | Chunk-Level | Approximately 0.24 Macro F1 |
| ModernBERT Pilot | Contract-Level | 0.428 Macro F1 |
| ModernBERT Earlier Full Run | Contract-Level | 0.506 Macro F1 |
| ModernBERT Selected Run | Contract-Level | 0.632 Macro F1 |

The baseline was evaluated at the chunk level, while ModernBERT was evaluated at the contract level.

Therefore, the baseline and ModernBERT results should not be interpreted as a directly standardized comparison.

The reported ModernBERT metrics represent validation performance rather than final held-out test performance.

### ContractAI Application Demonstration

To demonstrate the integrated application, we analyzed a real commercial supply agreement from LOHA Company Limited included in the CUAD dataset and publicly filed with the SEC in 2019.

The agreement contains provisions related to payment, shipping, insurance, product quality, and delivery obligations.

ContractAI generated the following results:

| Analysis Result | Value |
|---|---|
| Overall Risk Score | 57.45/100 |
| Review Priority | Medium |
| Detected Clause Categories | 8 |
| High-Risk Categories | 0 |
| Medium-Risk Categories | 3 |
| Low-Risk Categories | 5 |

```mermaid
pie showData
    title Detected Clause Risk Distribution
    "Low Risk" : 5
    "Medium Risk" : 3
```

### Detected Clause Categories

| Clause Category | Model Score | Assigned Risk Level |
|---|---:|---|
| Governing Law | 0.9937 | Medium |
| Parties | 0.9721 | Low |
| Document Name | 0.9432 | Low |
| Effective Date | 0.7101 | Low |
| Insurance | 0.7087 | Medium |
| Agreement Date | 0.6215 | Low |
| Warranty Duration | 0.5763 | Medium |
| Expiration Date | 0.4555 | Low |

A model score represents the strength of the model's prediction that a category is present. It is not a contractual risk score or a calibrated probability of legal risk.

### Detailed Risk Assessment

Although none of the detected categories were assigned a high-risk level, the contract received a medium overall review priority.

This occurred because the framework also considered potentially missing clauses, restrictive language, and ambiguity.

The model did not detect:

- Cap on Liability
- Termination for Convenience

The framework also identified restrictive expressions:

- "Shall not"
- "Prohibited"
- "Irrevocable"

Potentially ambiguous wording included:

- "Where necessary"

The following table illustrates how the individual factors contributed to the overall score.

| Risk Factor | Component Score | Weight | Contribution |
|---|---:|---:|---:|
| Clause Severity | 0.50 | 35% | 17.50 |
| Potentially Missing Clauses | 0.40 | 25% | 10.00 |
| Restrictive Language | 1.00 | 25% | 25.00 |
| Ambiguity | 0.33 | 15% | 4.95 |
| **Overall Risk Score** | | | **57.45** |

This example demonstrates the explainability of our approach. Rather than providing an unexplained numerical score, ContractAI allows users to examine the factors that contributed to their review priority.

The sample agreement was selected to demonstrate application functionality. Its membership in the held-out test dataset has not been confirmed.

### Key Findings

- Accuracy alone can be misleading when evaluating imbalanced multi-label classification tasks.
- Contract-level dataset splitting helps reduce information leakage between training and evaluation datasets.
- Overlapping token windows help preserve context when processing lengthy commercial agreements.
- Contextual transformer models provide a useful approach for interpreting complex contractual language.
- Rare clause categories remain challenging due to limited training examples.
- Model prediction scores and contractual risk levels represent different concepts.
- Explainable risk indicators provide reviewers with additional information beyond clause classification.
- An interactive application makes machine learning outputs more accessible to non-technical users.
- Human oversight remains essential when interpreting contractual provisions and potential risks.

### Responsible AI and Evaluation Considerations

Our evaluation identified differences in performance associated with clause-category representation.

Frequently occurring categories generally provide more training examples, while rare categories remain more difficult to detect consistently.

However, this analysis should not be interpreted as a comprehensive fairness audit.

The prototype emphasizes transparency by presenting model predictions, risk factors, methodology, and limitations directly to users.

ContractAI is designed to support human review rather than independently determine contractual validity, legal compliance, or financial risk.

---

## 🚀 **Next Steps**

While ContractAI demonstrates the potential of machine learning-assisted contract review, several opportunities remain for future development.

### Model Performance Improvements

- Evaluate the baseline and transformer models using the same contracts and evaluation granularity.
- Conduct comprehensive evaluation on the held-out test dataset.
- Improve detection of rare clause categories through targeted sampling, class weighting, and additional training examples.
- Further optimize classification thresholds to balance precision and recall.
- Investigate category-specific classification thresholds.
- Reduce false-positive predictions, particularly when analyzing shorter contractual passages.
- Explore additional legal-domain language models and datasets.

### Data Processing Improvements

- Develop annotation-independent chunking strategies for unseen contracts.
- Improve preservation of contextual relationships across long documents.
- Evaluate preprocessing approaches on additional commercial contract types.
- Improve text extraction from complex and scanned PDF documents.

### Risk Assessment Improvements

- Validate risk weights and review-priority thresholds with legal professionals.
- Evaluate preliminary risk classifications against expert-reviewed contracts.
- Incorporate contextual understanding into restrictive and ambiguous language detection.
- Improve the distinction between genuinely missing clauses and clauses that the model failed to detect.
- Adapt important-clause checklists to different contract types and business contexts.
- Explore more advanced approaches to contractual risk assessment.

### Application Improvements

- Highlight supporting contractual passages for predicted clause categories.
- Introduce side-by-side contract comparisons.
- Expand support for additional document formats.
- Improve report visualization and export capabilities.
- Conduct usability testing with potential end users.
- Explore secure application deployment and access controls.
- Implement additional privacy safeguards for confidential contractual information.

### Limitations

Our current prototype has several limitations:

- The model may generate false-positive or false-negative clause predictions.
- Rare clause categories remain difficult to identify consistently.
- Shorter text inputs may produce excessive category predictions.
- The risk framework relies partly on manually defined keyword indicators.
- Restrictive or ambiguous wording does not necessarily indicate an unfavorable contractual provision.
- A missing prediction does not establish that a clause is absent.
- Risk weights and classification thresholds have not yet been validated by legal professionals.
- Reported model performance is based on validation results rather than final held-out test results.

Future development should continue to prioritize reliability, transparency, explainability, privacy, and human oversight.

ContractAI is a research prototype intended to assist contractual review and does not provide legal advice.

---

## 📝 **License**

The project license is pending confirmation and approval from the Challenge Advisor.

The CUAD dataset, ModernBERT model, and third-party software dependencies are subject to their respective licensing terms.

---

## 📄 **References**

1. Hendrycks, D., et al. (2021). *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review.*

   https://arxiv.org/abs/2103.06268

2. Warner, B., et al. (2024). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference.*

   https://arxiv.org/abs/2412.13663

3. The Atticus Project. *Contract Understanding Atticus Dataset (CUAD).*

   https://www.atticusprojectai.org/cuad

4. Hugging Face. *ModernBERT Model Documentation.*

   https://huggingface.co/docs/transformers/model_doc/modernbert

5. Answer.AI. *ModernBERT Base Model.*

   https://huggingface.co/answerdotai/ModernBERT-base

6. Scikit-learn Documentation.

   https://scikit-learn.org/

7. PyTorch Documentation.

   https://pytorch.org/docs/stable/index.html

8. Streamlit Documentation.

   https://docs.streamlit.io/

---

## 🙏 **Acknowledgements**

We would like to thank Accenture and Break Through Tech for providing us with the opportunity to work on a real-world artificial intelligence challenge through the AI Studio program.

We are especially grateful to our Challenge Advisor, **Krol Mathias (Accenture)**, and our AI Studio Coach, **Harshini Donepudi**, for their guidance, feedback, and support throughout the semester.

We also thank the Atticus Project for making the CUAD dataset publicly available and the open-source machine learning community for providing the tools and resources that supported our development.

Throughout this project, we strengthened our skills in machine learning, natural language processing, data analysis, model evaluation, responsible AI, application development, and technical collaboration.

This experience allowed us to explore how artificial intelligence can address meaningful business challenges while emphasizing transparency, explainability, and human-centered decision-making.

---

**Developed as part of the Break Through Tech AI Studio Program in collaboration with Accenture | Fall 2026**

**Team 1G — Contract Review Challenge**
