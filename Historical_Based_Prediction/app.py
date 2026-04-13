from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import joblib
import plotly.express as px
from flask import send_file
from pathlib import Path


app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'source'

# Load model
model = joblib.load("amount_prediction_model.pkl")

# Load data
file1 = pd.read_excel(DATA_DIR / "BookingApr-Jun.xlsx")
file2 = pd.read_excel(DATA_DIR / "BookingJulAug.xlsx")
file3 = pd.read_excel(DATA_DIR / "BookingSepOct.xlsx")
df = pd.concat([file1, file2, file3], ignore_index=True)
df.columns = df.columns.str.strip()

# Options
BRANCHES = sorted(df['Branch'].dropna().unique())
BLS = sorted(df['BL'].dropna().unique())
BILLING_CATEGORIES = sorted(df['Billing Category'].dropna().unique())
BILLING_SEGMENTS = sorted(df['Billing Segment'].dropna().unique())

# Month mapping
month_map = {i: m for i, m in enumerate(
    ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'], 1)}

# Helpers
def resolve_list(value):
    if not value or value == 'All':
        return None
    if isinstance(value, list):
        # when multiple values are submitted
        return value
    return value.split(',')



def get_rep(df, branch, bl, cat, seg):
    temp = df.copy()
    if branch: temp = temp[temp['Branch'].isin(branch)]
    if bl: temp = temp[temp['BL'].isin(bl)]
    if cat: temp = temp[temp['Billing Category'].isin(cat)]
    if seg: temp = temp[temp['Billing Segment'].isin(seg)]
    if temp.empty:
        temp = df.copy()
    rep = temp.mode().iloc[0].fillna('Unknown')
    return rep

def create_future(rep):
    return pd.DataFrame({
        'Branch': [rep['Branch']] * 12,
        'BL': [rep['BL']] * 12,
        'Billing Category': [rep['Billing Category']] * 12,
        'Billing Segment': [rep['Billing Segment']] * 12,
        'Month_Num': list(range(1, 13))
    })

# Routes
@app.route('/')
def form_page():
    return render_template(
        'index.html',
        branches=BRANCHES,
        bls=BLS,
        billing_categories=BILLING_CATEGORIES,
        billing_segments=BILLING_SEGMENTS
    )

@app.route('/predict', methods=['POST'])
def predict():
    branch = resolve_list(request.form.get('branch'))
    bl = resolve_list(request.form.get('bl'))
    cat = resolve_list(request.form.get('billing_category'))
    seg = resolve_list(request.form.get('billing_segment'))

    rep = get_rep(df, branch, bl, cat, seg)
    future = create_future(rep)

    # Prediction
    future['Predicted'] = [float(p) if p is not None else 0 for p in model.predict(future)]
    future['Month'] = future['Month_Num'].map(month_map)
    future['Lakhs'] = future['Predicted'] / 100000
    future['Lakhs_label'] = future['Lakhs'].apply(lambda x: f"{x:.2f} L")



    # Ensure Amount column is numeric
    # Total predicted sales for the year (in Lakhs)
    total_amount = future['Lakhs'].sum()

    # Historical total (last year)
    if 'Amount' in df.columns:
        df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce').fillna(0)
        last_year_total = df['Amount'].sum() / 100000
    else:
        last_year_total = total_amount * 0.9  # fallback if no historical data
# Calculate trend percentage
    change_pct = ((total_amount - last_year_total) / last_year_total) * 100
    trend = f"{'profitable 📈' if change_pct > 0 else 'less profitable 📉'} ({abs(change_pct):.2f}% change)"

    

    fig = px.line(future, x='Month', y='Lakhs', markers=True, text=(future['Lakhs_label']), title='Predicted Billing Amount (Jan–Dec)', labels={'Lakhs': 'Amount (in Lakhs)'})
    fig.update_traces(line=dict(color='purple', width=3), marker=dict(size=8))
    fig.update_traces(textposition='top center')
    
    graph_html = fig.to_html(full_html=False)

    # For summary
    branch_str = ', '.join(branch) if branch else 'All'
    bl_str = ', '.join(bl) if bl else 'All'
    cat_str = ', '.join(cat) if cat else 'All'
    seg_str = ', '.join(seg) if seg else 'All'

    return render_template(
        'charts.html',
        graph_html=graph_html,
        branch=branch_str,
        bl=bl_str,
        category=cat_str,
        segment=seg_str,
        total_amount=total_amount,
        trend=trend
    )

if __name__ == "__main__":
    app.run(debug=True)


