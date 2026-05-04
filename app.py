from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle

app = Flask(__name__)
CORS(app)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return "Server is running"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    # =========================
    # INPUTS
    # =========================
    income = float(data.get('income', 0))
    electricity = float(data.get('electricity', 0))
    recharge = float(data.get('recharge', 0))
    loan = float(data.get('loan', 1))
    credit_history = int(data.get('credit_history', 0))

    # =========================
    # DERIVED METRICS
    # =========================

    # Loan to Income Ratio
    lti = loan / (income + 1)

    # Expense ratio (important fix)
    expense_ratio = (electricity + recharge) / (income + 1)

    # Repayment score
    repayment_score = 1 if credit_history == 1 else 0

    # Estimated income (controlled logic)
    estimated_income = income + (electricity + recharge) * 0.3

    # =========================
    # ML PREDICTION
    # =========================
    features = [[income, electricity, recharge, loan, credit_history]]
    prediction = model.predict(features)[0]

    # =========================
    # IMPROVED CREDIT SCORE
    # =========================

    # Expense score (FIXED → higher expenses reduce score)
    expense_score = max(0, 1 - expense_ratio)

    score = (
        (income * 0.3) +
        (repayment_score * 10000 * 0.3) +
        (expense_score * 10000 * 0.2)
    ) / (lti + 1)

    # Normalize
    score = score / 100

    # =========================
    # RISK BANDS
    # =========================
    if score > 70:
        risk = "Low Risk - High Need"
    elif score > 50:
        risk = "Low Risk - Low Need"
    elif score > 30:
        risk = "High Risk - High Need"
    else:
        risk = "High Risk - Low Need"

    # =========================
    # FINAL ELIGIBILITY (SMART LOGIC)
    # =========================
    eligible = 0

    # Rule 1: Strong case (ML + financial safe)
    if prediction == 1 and lti < 6 and score > 30:
        eligible = 1

    # Rule 2: No credit history but safe borrower (IMPORTANT FIX)
    elif credit_history == 0:
        if lti < 2 and income > 20000:
            eligible = 1

    # =========================
    # REASONING (VERY IMPORTANT FOR MARKS)
    # =========================
    reasons = []

    # Credit history reasoning
    if credit_history == 1:
        reasons.append("Good credit history improves repayment reliability")
    else:
        if lti < 2:
            reasons.append("No credit history, but low loan risk makes approval possible")
        else:
            reasons.append("No credit history increases uncertainty")

    # Loan reasoning
    if lti < 2:
        reasons.append("Loan amount is low compared to income (safe borrowing)")
    elif lti < 5:
        reasons.append("Moderate loan burden")
    else:
        reasons.append("High loan compared to income increases risk")

    # Expense reasoning
    if expense_ratio < 0.3:
        reasons.append("Expenses are well managed")
    elif expense_ratio < 0.6:
        reasons.append("Moderate spending behavior")
    else:
        reasons.append("High expenses reduce repayment capacity")

    # Final reasoning text
    analysis = ". ".join(reasons)

    # =========================
    # RESPONSE
    # =========================
    return jsonify({
        "eligible": int(eligible),
        "credit_score": round(score, 2),
        "risk_band": risk,
        "estimated_income": round(estimated_income, 2),
        "lti": round(lti, 2),
        "analysis": analysis
    })


# Run server
app.run(debug=True)