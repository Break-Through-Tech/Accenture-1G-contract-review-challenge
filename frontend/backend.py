import torch
from pathlib import Path
from functools import lru_cache
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "full_3_epochs"

THRESHOLD = 0.45

# Load trained ModernBERT model
@lru_cache(maxsize=1)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        attn_implementation="eager"
    )

    model.eval()

    return tokenizer, model


# Clause risk categories
high_risk = [
    "Uncapped Liability",
    "Cap On Liability",
    "Liquidated Damages",
    "Non-Compete",
    "Exclusivity",
    "Ip Ownership Assignment",
    "Change Of Control",
    "Termination For Convenience",
    "Minimum Commitment",
    "Revenue/Profit Sharing"
]

low_risk = [
    "Agreement Date",
    "Effective Date",
    "Expiration Date",
    "Document Name",
    "Parties"
]


def classify_risk(category):
    if category in high_risk:
        return "High"
    elif category in low_risk:
        return "Low"
    else:
        return "Medium"


# Predict clause categories
def predict_clauses(text):
    tokenizer, model = load_model()

    inputs = tokenizer(
        text,
        truncation=True,
        max_length=1024,
        stride=256,
        return_overflowing_tokens=True,
        padding=True,
        return_tensors="pt"
    )

    inputs.pop("overflow_to_sample_mapping", None)

    scores = torch.zeros(model.config.num_labels)

    with torch.no_grad():
        for i in range(len(inputs["input_ids"])):
            window = {
                key: value[i:i + 1]
                for key, value in inputs.items()
            }

            outputs = model(**window)

            probabilities = torch.sigmoid(
                outputs.logits
            )[0]

            scores = torch.maximum(
                scores,
                probabilities.cpu()
            )

    results = []

    for i, score in enumerate(scores):
        if score.item() >= THRESHOLD:
            category = model.config.id2label[i]

            results.append({
                "Clause Category": category,
                "Model Score": round(score.item(), 4),
                "Risk Level": classify_risk(category)
            })

    results.sort(
        key=lambda item: item["Model Score"],
        reverse=True
    )

    return results


# Important clause checklist
important_clauses = [
    "Cap On Liability",
    "Termination For Convenience",
    "Governing Law",
    "Agreement Date",
    "Expiration Date"
]

restrictive_terms = [
    "shall not",
    "must not",
    "prohibited",
    "without prior written consent",
    "exclusive",
    "non-compete",
    "irrevocable",
    "unlimited liability",
    "sole discretion",
    "without limitation"
]

ambiguity_terms = [
    "reasonable efforts",
    "best efforts",
    "as soon as practicable",
    "from time to time",
    "as appropriate",
    "materially",
    "substantially",
    "where necessary",
    "as needed",
    "reasonable time"
]


# Integrated contract analysis
def analyze_contract(text):

    if not text.strip():
        raise ValueError("Contract text is empty.")

    predictions = predict_clauses(text)

    categories = [
        item["Clause Category"]
        for item in predictions
    ]

    severity_values = {
        "High": 1.0,
        "Medium": 0.5,
        "Low": 0.1
    }

    severity = max(
        [
            severity_values[item["Risk Level"]]
            for item in predictions
        ],
        default=None
    )

    missing_clauses = [
        clause for clause in important_clauses
        if clause not in categories
    ]

    missing = len(missing_clauses) / len(important_clauses)

    text_lower = text.lower()

    detected_restrictive = [
        term for term in restrictive_terms
        if term in text_lower
    ]

    detected_ambiguity = [
        term for term in ambiguity_terms
        if term in text_lower
    ]

    restrictive = round(
        min(len(detected_restrictive) / 3, 1.0), 2
    )

    ambiguity = round(
        min(len(detected_ambiguity) / 3, 1.0), 2
    )

    if severity is None:
        score = None
        risk_level = "Requires Review"
    else:
        score = round(
            (
                severity * 0.35
                + missing * 0.25
                + restrictive * 0.25
                + ambiguity * 0.15
            ) * 100,
            2
        )

        if score >= 70:
            risk_level = "High"
        elif score >= 40:
            risk_level = "Medium"
        else:
            risk_level = "Low"

    return {
        "risk_score": score,
        "risk_level": risk_level,
        "clause_severity": severity,
        "missing_score": missing,
        "restrictive_score": restrictive,
        "ambiguity_score": ambiguity,
        "missing_clauses": missing_clauses,
        "restrictive_terms": detected_restrictive,
        "ambiguity_terms": detected_ambiguity,
        "predictions": predictions,
        "total_categories": len(predictions),
        "high_risk_count": sum(
            item["Risk Level"] == "High"
            for item in predictions
        )
    }