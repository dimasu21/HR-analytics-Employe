"""
HR Analytics Employee Attrition - Flask Web Application
Professional dashboard for HR analytics with interactive visualizations.
"""

from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import pandas as pd
import numpy as np
import plotly
import plotly.express as px
import plotly.graph_objects as go
import json
import os
from model import AttritionModel

app = Flask(__name__)
app.secret_key = 'hr_analytics_secret_key_123'

from translations import TRANSLATIONS

@app.context_processor
def inject_tr():
    lang = session.get('lang', 'id') # default ID for now since we just changed it to ID
    def t(key):
        return TRANSLATIONS.get(key, {}).get(lang, key)
    return dict(t=t, current_lang=lang)

def t(key):
    lang = session.get('lang', 'id')
    return TRANSLATIONS.get(key, {}).get(lang, key)

@app.route('/set_lang/<lang>')
def set_lang(lang):
    if lang in ['en', 'id']:
        session['lang'] = lang
    return redirect(request.referrer or url_for('dashboard'))

# ─── Data Loading ────────────────────────────────────────────
CSV_PATH = os.path.join(os.path.dirname(__file__), 'WA_Fn-UseC_-HR-Employee-Attrition.csv')
df = pd.read_csv(CSV_PATH)

# ─── ML Model ───────────────────────────────────────────────
attrition_model = AttritionModel()
attrition_model.train()

# ─── Color Palette ──────────────────────────────────────────
COLORS = {
    'primary': '#0d9488',
    'secondary': '#14b8a6',
    'accent': '#0d9488',
    'success': '#0d9488',
    'danger': '#dc2626',
    'warning': '#f59e0b',
    'bg': '#ffffff',
    'text': '#1f2937',
}

CHART_COLORS = ['#0d9488', '#dc2626', '#14b8a6', '#ef4444', '#0f766e',
                '#b91c1c', '#2dd4bf', '#f87171', '#115e59', '#fca5a5']

CHART_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#1f2937', family='Inter'),
    margin=dict(l=40, r=20, t=40, b=40),
    legend=dict(
        bgcolor='rgba(0,0,0,0)',
        font=dict(color='#4b5563')
    ),
    xaxis=dict(gridcolor='#f3f4f6', zerolinecolor='#e5e7eb'),
    yaxis=dict(gridcolor='#f3f4f6', zerolinecolor='#e5e7eb'),
)


def to_json(fig):
    """Convert Plotly figure to JSON for frontend rendering."""
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


# ─── Routes ─────────────────────────────────────────────────

@app.route('/')
def dashboard():
    """Main dashboard page with KPIs and overview charts."""
    total = len(df)
    attrition_yes = len(df[df['Attrition'] == 'Yes'])
    attrition_rate = round((attrition_yes / total) * 100, 1)
    avg_age = round(df['Age'].mean(), 1)
    avg_income = round(df['MonthlyIncome'].mean(), 0)
    avg_years = round(df['YearsAtCompany'].mean(), 1)

    kpis = {
        'total': total,
        'attrition_count': attrition_yes,
        'attrition_rate': attrition_rate,
        'avg_age': avg_age,
        'avg_income': f"{avg_income:,.0f}",
        'avg_years': avg_years,
        'retention_rate': round(100 - attrition_rate, 1),
    }

    # Chart 1: Attrition Distribution (Donut)
    attrition_counts = df['Attrition'].value_counts()
    fig1 = go.Figure(data=[go.Pie(
        labels=attrition_counts.index,
        values=attrition_counts.values,
        hole=0.6,
        marker=dict(colors=[COLORS['success'], COLORS['danger']]),
        textinfo='percent+label',
        textfont=dict(size=13, color='#1f2937'),
        hovertemplate='%{label}<br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
    )])
    fig1.update_layout(**CHART_LAYOUT, title=t('chart_attr_dist'), showlegend=False,
                        height=350)

    # Chart 2: Attrition by Department
    dept_attrition = df.groupby(['Department', 'Attrition']).size().reset_index(name='Count')
    fig2 = px.bar(dept_attrition, x='Department', y='Count', color='Attrition',
                  barmode='group', color_discrete_map={'Yes': COLORS['danger'], 'No': COLORS['primary']})
    fig2.update_layout(**CHART_LAYOUT, title=t('chart_attr_dept'), height=350,
                        legend_title_text='')

    # Chart 3: Age Distribution by Attrition
    fig3 = go.Figure()
    for att, color in [('No', COLORS['primary']), ('Yes', COLORS['danger'])]:
        fig3.add_trace(go.Histogram(
            x=df[df['Attrition'] == att]['Age'],
            name=att, marker_color=color, opacity=0.75,
            hovertemplate='Age: %{x}<br>Count: %{y}<extra></extra>'
        ))
    fig3.update_layout(**CHART_LAYOUT, title=t('chart_age_attr'),
                        barmode='overlay', height=350, legend_title_text=t('chart_attr_lbl'))

    # Chart 4: Monthly Income by Job Role
    fig4 = px.box(df, x='JobRole', y='MonthlyIncome', color='Attrition',
                  color_discrete_map={'Yes': COLORS['danger'], 'No': COLORS['primary']})
    fig4.update_layout(**CHART_LAYOUT, title=t('chart_inc_role'),
                        height=380, xaxis_tickangle=-30, legend_title_text='')

    charts = {
        'chart1': to_json(fig1),
        'chart2': to_json(fig2),
        'chart3': to_json(fig3),
        'chart4': to_json(fig4),
    }

    return render_template('dashboard.html', kpis=kpis, charts=charts)


@app.route('/analysis')
def analysis():
    """Detailed EDA / Analysis page."""

    # Chart 1: Overtime vs Attrition
    ot = df.groupby(['OverTime', 'Attrition']).size().reset_index(name='Count')
    fig1 = px.bar(ot, x='OverTime', y='Count', color='Attrition', barmode='group',
                  color_discrete_map={'Yes': COLORS['danger'], 'No': COLORS['primary']})
    fig1.update_layout(**CHART_LAYOUT, title=t('chart_ot_attr'), height=380)

    # Chart 2: Work-Life Balance
    wlb = df.groupby(['WorkLifeBalance', 'Attrition']).size().reset_index(name='Count')
    wlb['WorkLifeBalance'] = wlb['WorkLifeBalance'].map({1: 'Bad', 2: 'Good', 3: 'Better', 4: 'Best'})
    fig2 = px.bar(wlb, x='WorkLifeBalance', y='Count', color='Attrition', barmode='group',
                  color_discrete_map={'Yes': COLORS['danger'], 'No': COLORS['primary']})
    fig2.update_layout(**CHART_LAYOUT, title=t('chart_wlb_attr'), height=380)

    # Chart 3: Years at Company Distribution
    fig3 = px.histogram(df, x='YearsAtCompany', color='Attrition', barmode='overlay',
                        color_discrete_map={'Yes': COLORS['danger'], 'No': COLORS['primary']},
                        opacity=0.7, nbins=30)
    fig3.update_layout(**CHART_LAYOUT, title=t('chart_years_comp'), height=380)

    # Chart 4: Environment Satisfaction
    env = df.groupby(['EnvironmentSatisfaction', 'Attrition']).size().reset_index(name='Count')
    env['EnvironmentSatisfaction'] = env['EnvironmentSatisfaction'].map(
        {1: 'Low', 2: 'Medium', 3: 'High', 4: 'Very High'})
    fig4 = px.bar(env, x='EnvironmentSatisfaction', y='Count', color='Attrition', barmode='group',
                  color_discrete_map={'Yes': COLORS['danger'], 'No': COLORS['primary']})
    fig4.update_layout(**CHART_LAYOUT, title=t('chart_env_attr'), height=380)

    # Chart 5: Marital Status vs Attrition
    ms = df.groupby(['MaritalStatus', 'Attrition']).size().reset_index(name='Count')
    fig5 = px.bar(ms, x='MaritalStatus', y='Count', color='Attrition', barmode='group',
                  color_discrete_map={'Yes': COLORS['danger'], 'No': COLORS['primary']})
    fig5.update_layout(**CHART_LAYOUT, title=t('chart_ms_attr'), height=380)

    # Chart 6: Job Satisfaction vs Attrition
    js = df.groupby(['JobSatisfaction', 'Attrition']).size().reset_index(name='Count')
    js['JobSatisfaction'] = js['JobSatisfaction'].map(
        {1: 'Low', 2: 'Medium', 3: 'High', 4: 'Very High'})
    fig6 = px.bar(js, x='JobSatisfaction', y='Count', color='Attrition', barmode='group',
                  color_discrete_map={'Yes': COLORS['danger'], 'No': COLORS['primary']})
    fig6.update_layout(**CHART_LAYOUT, title=t('chart_js_attr'), height=380)

    # Chart 7: Distance from Home
    fig7 = px.histogram(df, x='DistanceFromHome', color='Attrition', barmode='overlay',
                        color_discrete_map={'Yes': COLORS['danger'], 'No': COLORS['primary']},
                        opacity=0.7, nbins=25)
    fig7.update_layout(**CHART_LAYOUT, title=t('chart_dist_attr'), height=380)

    # Chart 8: Feature Importance (from model)
    metrics = attrition_model.get_metrics()
    fi = metrics['feature_importance']
    fig8 = go.Figure(go.Bar(
        x=list(fi.values()),
        y=list(fi.keys()),
        orientation='h',
        marker_color=CHART_COLORS[:len(fi)]
    ))
    fig8.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#1f2937', family='Inter'),
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#4b5563')),
        xaxis=dict(gridcolor='#f3f4f6', zerolinecolor='#e5e7eb'),
        yaxis=dict(autorange='reversed', gridcolor='#f3f4f6', zerolinecolor='#e5e7eb'),
        title=t('chart_feat_imp'),
        height=450,
    )

    charts = {
        'chart1': to_json(fig1),
        'chart2': to_json(fig2),
        'chart3': to_json(fig3),
        'chart4': to_json(fig4),
        'chart5': to_json(fig5),
        'chart6': to_json(fig6),
        'chart7': to_json(fig7),
        'chart8': to_json(fig8),
    }

    return render_template('analysis.html', charts=charts)


@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    """ML Prediction page."""
    result = None
    metrics = attrition_model.get_metrics()

    if request.method == 'POST':
        input_data = {
            'Age': int(request.form.get('Age', 30)),
            'BusinessTravel': request.form.get('BusinessTravel', 'Travel_Rarely'),
            'DailyRate': int(request.form.get('DailyRate', 800)),
            'Department': request.form.get('Department', 'Research & Development'),
            'DistanceFromHome': int(request.form.get('DistanceFromHome', 5)),
            'Education': int(request.form.get('Education', 3)),
            'EducationField': request.form.get('EducationField', 'Life Sciences'),
            'EnvironmentSatisfaction': int(request.form.get('EnvironmentSatisfaction', 3)),
            'Gender': request.form.get('Gender', 'Male'),
            'HourlyRate': int(request.form.get('HourlyRate', 65)),
            'JobInvolvement': int(request.form.get('JobInvolvement', 3)),
            'JobLevel': int(request.form.get('JobLevel', 2)),
            'JobRole': request.form.get('JobRole', 'Research Scientist'),
            'JobSatisfaction': int(request.form.get('JobSatisfaction', 3)),
            'MaritalStatus': request.form.get('MaritalStatus', 'Married'),
            'MonthlyIncome': int(request.form.get('MonthlyIncome', 5000)),
            'MonthlyRate': int(request.form.get('MonthlyRate', 15000)),
            'NumCompaniesWorked': int(request.form.get('NumCompaniesWorked', 2)),
            'OverTime': request.form.get('OverTime', 'No'),
            'PercentSalaryHike': int(request.form.get('PercentSalaryHike', 13)),
            'PerformanceRating': int(request.form.get('PerformanceRating', 3)),
            'RelationshipSatisfaction': int(request.form.get('RelationshipSatisfaction', 3)),
            'StockOptionLevel': int(request.form.get('StockOptionLevel', 1)),
            'TotalWorkingYears': int(request.form.get('TotalWorkingYears', 8)),
            'TrainingTimesLastYear': int(request.form.get('TrainingTimesLastYear', 3)),
            'WorkLifeBalance': int(request.form.get('WorkLifeBalance', 3)),
            'YearsAtCompany': int(request.form.get('YearsAtCompany', 5)),
            'YearsInCurrentRole': int(request.form.get('YearsInCurrentRole', 3)),
            'YearsSinceLastPromotion': int(request.form.get('YearsSinceLastPromotion', 1)),
            'YearsWithCurrManager': int(request.form.get('YearsWithCurrManager', 3)),
        }
        result = attrition_model.predict(input_data)

    # Unique values for dropdowns
    options = {
        'departments': df['Department'].unique().tolist(),
        'job_roles': df['JobRole'].unique().tolist(),
        'education_fields': df['EducationField'].unique().tolist(),
        'business_travel': df['BusinessTravel'].unique().tolist(),
        'genders': df['Gender'].unique().tolist(),
        'marital_statuses': df['MaritalStatus'].unique().tolist(),
    }

    return render_template('prediction.html', result=result, metrics=metrics, options=options)


@app.route('/data')
def data():
    """Data explorer page with search & filter."""
    page = request.args.get('page', 1, type=int)
    per_page = 20
    search = request.args.get('search', '', type=str)
    dept_filter = request.args.get('department', '', type=str)
    attrition_filter = request.args.get('attrition', '', type=str)

    filtered = df.copy()

    if search:
        mask = filtered.apply(lambda row: row.astype(str).str.contains(search, case=False).any(), axis=1)
        filtered = filtered[mask]

    if dept_filter:
        filtered = filtered[filtered['Department'] == dept_filter]

    if attrition_filter:
        filtered = filtered[filtered['Attrition'] == attrition_filter]

    total = len(filtered)
    total_pages = max(1, (total + per_page - 1) // per_page)
    page = min(page, total_pages)

    start = (page - 1) * per_page
    end = start + per_page
    page_data = filtered.iloc[start:end]

    # Show only the most relevant columns for readability
    display_columns = [
        'EmployeeNumber', 'Age', 'Gender', 'Department',
        'JobRole', 'MonthlyIncome', 'OverTime',
        'YearsAtCompany', 'JobSatisfaction', 'Attrition'
    ]
    columns = [c for c in display_columns if c in df.columns]
    rows = page_data[columns].to_dict('records')

    departments = df['Department'].unique().tolist()

    return render_template('data.html',
                           columns=columns, rows=rows,
                           page=page, total_pages=total_pages, total=total,
                           search=search, dept_filter=dept_filter,
                           attrition_filter=attrition_filter,
                           departments=departments)


@app.route('/api/stats')
def api_stats():
    """API endpoint for general statistics."""
    stats = {
        'total_employees': len(df),
        'attrition_rate': round((len(df[df['Attrition'] == 'Yes']) / len(df)) * 100, 2),
        'avg_age': round(df['Age'].mean(), 1),
        'avg_monthly_income': round(df['MonthlyIncome'].mean(), 2),
        'departments': df['Department'].value_counts().to_dict(),
        'gender_dist': df['Gender'].value_counts().to_dict(),
    }
    return jsonify(stats)


if __name__ == '__main__':
    app.run(debug=True, port=5000)
