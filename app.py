"""Flask app serving logistic.pkl (scikit-learn LogisticRegression).

Run locally:  python app.py
On Render:    gunicorn app:app
"""
import os
import pickle

import numpy as np
from flask import Flask, jsonify, render_template_string, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "logistic.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# ---------------------------------------------------------------------------
# Form definition. Order MUST match the model's training columns.
# Adjust min / max / step / default / labels to match your real data.
# ---------------------------------------------------------------------------
FEATURES = [
    # (name, label, hint, min, max, step, default, group)
    ("scholarship", "Scholarship", "1 = has scholarship, 0 = none", 0, 1, 1, 0, "Background"),
    ("high_school_gpa", "High school GPA", "Scale 0 – 4", 0, 4, 0.01, 3.0, "Background"),
    ("admission_score", "Admission score", "Entrance / admission score", 0, 100, 0.1, 70, "Background"),
    ("attendance_pct", "Attendance %", "Overall class attendance", 0, 100, 0.1, 80, "Engagement"),
    ("study_hours_week", "Study hours / week", "Self-study hours", 0, 80, 0.5, 12, "Engagement"),
    ("part_time_job_hours", "Part-time job hours / week", "Paid work outside class", 0, 60, 0.5, 0, "Engagement"),
    ("lms_logins_week", "LMS logins / week", "Learning platform activity", 0, 100, 1, 10, "Engagement"),
    ("stress_index", "Stress index", "Scale 0 – 10", 0, 10, 0.1, 5, "Engagement"),
    ("sem1_gpa", "Semester 1 GPA", "Scale 0 – 4", 0, 4, 0.01, 2.5, "Academic record"),
    ("sem1_credits_passed_pct", "Sem 1 credits passed %", "Share of credits cleared", 0, 100, 1, 85, "Academic record"),
    ("sem2_gpa", "Semester 2 GPA", "Scale 0 – 4", 0, 4, 0.01, 2.5, "Academic record"),
    ("final_gpa", "Final GPA", "Scale 0 – 4", 0, 4, 0.01, 2.5, "Academic record"),
]

# Meaning of the model's output classes (edit to match your target variable).
POSITIVE_LABEL = "At risk"        # class 1
NEGATIVE_LABEL = "On track"       # class 0
APP_TITLE = "Student Outcome Predictor"

FEATURE_ORDER = [f[0] for f in FEATURES]

PAGE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#0b1020; --bg2:#121a33; --card:rgba(255,255,255,.06); --line:rgba(255,255,255,.12);
    --text:#eef1fb; --muted:#9aa5c7; --accent:#7c8cff; --accent2:#4fd1c5;
    --good:#3ddc97; --bad:#ff6b81; --radius:18px;
  }
  @media (prefers-color-scheme: light){
    :root{ --bg:#f3f5fb; --bg2:#e6ebf8; --card:#ffffff; --line:#dfe4f2; --text:#141a33; --muted:#5d6890; }
  }
  *{box-sizing:border-box}
  html{background:var(--bg)}
  body{
    margin:0; font-family:Inter,system-ui,sans-serif; color:var(--text); min-height:100vh;
    background:
      radial-gradient(900px 500px at 10% -10%, rgba(124,140,255,.28), transparent 60%),
      radial-gradient(800px 500px at 100% 0%, rgba(79,209,197,.18), transparent 55%),
      linear-gradient(180deg,var(--bg),var(--bg2));
    background-attachment:fixed;
  }
  .wrap{max-width:1080px; margin:0 auto; padding:40px 16px 56px}
  header{text-align:center; margin-bottom:34px}
  .badge{display:inline-block; font-size:12px; letter-spacing:.12em; text-transform:uppercase; color:var(--accent2);
    border:1px solid var(--line); padding:6px 12px; border-radius:999px; background:var(--card)}
  h1{font-family:"Space Grotesk",Inter,sans-serif; font-size:clamp(28px,5vw,46px); margin:16px 0 8px; letter-spacing:-.02em;
    background:linear-gradient(90deg,var(--text),var(--accent)); -webkit-background-clip:text; background-clip:text; color:transparent}
  header p{color:var(--muted); max-width:560px; margin:0 auto; line-height:1.6}
  .layout{display:grid; grid-template-columns:1.6fr 1fr; gap:22px; align-items:start}
  @media (max-width:880px){ .layout{grid-template-columns:1fr} }
  .card{background:var(--card); border:1px solid var(--line); border-radius:var(--radius); padding:24px;
    backdrop-filter:blur(10px); box-shadow:0 20px 50px -25px rgba(0,0,0,.45)}
  fieldset{border:0; padding:0; margin:0 0 22px}
  legend{font-family:"Space Grotesk",sans-serif; font-weight:700; font-size:15px; margin-bottom:14px; color:var(--accent);
    display:flex; align-items:center; gap:8px}
  legend::after{content:""; flex:1; height:1px; background:var(--line)}
  .grid{display:grid; grid-template-columns:repeat(2,1fr); gap:14px}
  @media (max-width:560px){ .grid{grid-template-columns:1fr} }
  label{display:block; font-size:13px; font-weight:600; margin-bottom:6px}
  label small{display:block; font-weight:400; color:var(--muted); margin-top:2px}
  input[type=number]{
    width:100%; padding:11px 13px; font:inherit; color:var(--text); background:rgba(127,127,160,.1);
    border:1px solid var(--line); border-radius:12px; outline:none; transition:.15s;
  }
  input[type=number]:focus{border-color:var(--accent); box-shadow:0 0 0 3px rgba(124,140,255,.25)}
  .actions{display:flex; gap:10px; margin-top:6px}
  button{font:inherit; font-weight:600; border:0; border-radius:12px; padding:13px 20px; cursor:pointer; transition:.15s}
  .primary{flex:1; color:#fff; background:linear-gradient(90deg,var(--accent),#5a6cff); box-shadow:0 10px 24px -10px var(--accent)}
  .primary:hover{transform:translateY(-1px)}
  .primary:disabled{opacity:.6; cursor:wait; transform:none}
  .ghost{background:transparent; color:var(--muted); border:1px solid var(--line)}
  .ghost:hover{color:var(--text)}
  .result{position:sticky; top:20px; text-align:center}
  .result h2{font-family:"Space Grotesk",sans-serif; font-size:16px; margin:0 0 18px; color:var(--muted); font-weight:500}
  .ring{--p:0; --c:var(--accent); width:190px; height:190px; margin:0 auto 18px; border-radius:50%;
    background:conic-gradient(var(--c) calc(var(--p)*1%), rgba(127,127,160,.18) 0);
    display:grid; place-items:center; transition:.6s}
  .ring > div{width:146px; height:146px; border-radius:50%; background:var(--bg2); display:grid; place-items:center}
  @media (prefers-color-scheme: light){ .ring > div{background:#fff} }
  .pct{font-family:"Space Grotesk",sans-serif; font-size:38px; font-weight:700}
  .pct small{display:block; font-size:11px; font-weight:500; color:var(--muted); letter-spacing:.08em; text-transform:uppercase}
  .verdict{display:inline-block; padding:8px 18px; border-radius:999px; font-weight:700; font-size:15px;
    background:rgba(127,127,160,.15); color:var(--muted)}
  .verdict.good{background:rgba(61,220,151,.15); color:var(--good)}
  .verdict.bad{background:rgba(255,107,129,.15); color:var(--bad)}
  .note{color:var(--muted); font-size:12.5px; line-height:1.55; margin-top:16px}
  .err{color:var(--bad); font-size:13px; margin-top:12px; min-height:1em}
  footer{text-align:center; color:var(--muted); font-size:12px; margin-top:30px}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <span class="badge">Logistic Regression · ML</span>
    <h1>{{ title }}</h1>
    <p>Enter the student's details below and get an instant prediction with a probability score.</p>
  </header>

  <div class="layout">
    <form id="form" class="card" autocomplete="off">
      {% for group, items in groups %}
      <fieldset>
        <legend>{{ group }}</legend>
        <div class="grid">
          {% for f in items %}
          <div>
            <label for="{{ f[0] }}">{{ f[1] }}<small>{{ f[2] }}</small></label>
            <input type="number" id="{{ f[0] }}" name="{{ f[0] }}" min="{{ f[3] }}" max="{{ f[4] }}"
                   step="{{ f[5] }}" value="{{ f[6] }}" required>
          </div>
          {% endfor %}
        </div>
      </fieldset>
      {% endfor %}
      <div class="actions">
        <button type="submit" class="primary" id="go">Predict</button>
        <button type="button" class="ghost" id="reset">Reset</button>
      </div>
      <div class="err" id="err"></div>
    </form>

    <aside class="card result">
      <h2>Prediction</h2>
      <div class="ring" id="ring"><div><div class="pct" id="pct">—<small>{{ pos }} probability</small></div></div></div>
      <span class="verdict" id="verdict">Awaiting input</span>
      <p class="note">Probability of the “{{ pos }}” class (class&nbsp;1). A score of 50% or more is labelled “{{ pos }}”.
      This is a statistical estimate, not a final decision.</p>
    </aside>
  </div>
  <footer>Built with Flask &amp; scikit-learn</footer>
</div>

<script>
const form = document.getElementById('form'), ring = document.getElementById('ring'),
      pct = document.getElementById('pct'), verdict = document.getElementById('verdict'),
      err = document.getElementById('err'), go = document.getElementById('go');
const defaults = {};
form.querySelectorAll('input').forEach(i => defaults[i.name] = i.value);

form.addEventListener('submit', async e => {
  e.preventDefault(); err.textContent = ''; go.disabled = true; go.textContent = 'Predicting…';
  const body = {}; form.querySelectorAll('input').forEach(i => body[i.name] = parseFloat(i.value));
  try {
    const r = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'Prediction failed');
    const p = d.probability * 100, bad = d.prediction === 1;
    ring.style.setProperty('--p', p.toFixed(1));
    ring.style.setProperty('--c', bad ? 'var(--bad)' : 'var(--good)');
    pct.firstChild.nodeValue = p < 0.1 ? '<0.1%' : p.toFixed(1) + '%';
    verdict.textContent = d.label; verdict.className = 'verdict ' + (bad ? 'bad' : 'good');
  } catch (ex) { err.textContent = ex.message; }
  go.disabled = false; go.textContent = 'Predict';
});

document.getElementById('reset').addEventListener('click', () => {
  form.querySelectorAll('input').forEach(i => i.value = defaults[i.name]);
  ring.style.setProperty('--p', 0); ring.style.setProperty('--c', 'var(--accent)');
  pct.firstChild.nodeValue = '—'; verdict.textContent = 'Awaiting input'; verdict.className = 'verdict'; err.textContent = '';
});
</script>
</body>
</html>
"""


def grouped_features():
    groups = {}
    for f in FEATURES:
        groups.setdefault(f[7], []).append(f)
    return list(groups.items())


app = Flask(__name__)


@app.route("/")
def index():
    return render_template_string(
        PAGE, title=APP_TITLE, groups=grouped_features(), pos=POSITIVE_LABEL
    )


@app.route("/health")
def health():
    return jsonify(status="ok")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form.to_dict()
    try:
        row = [float(data[name]) for name in FEATURE_ORDER]
    except KeyError as e:
        return jsonify(error=f"Missing field: {e.args[0]}"), 400
    except (TypeError, ValueError):
        return jsonify(error="All fields must be valid numbers."), 400

    x = np.array([row])
    proba = float(model.predict_proba(x)[0][1])
    pred = int(model.predict(x)[0])
    return jsonify(
        prediction=pred,
        probability=proba,
        label=POSITIVE_LABEL if pred == 1 else NEGATIVE_LABEL,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
