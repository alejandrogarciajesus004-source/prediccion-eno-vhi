import warnings

warnings.filterwarnings('ignore')

import io
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & TITLE
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title='HIV Multi-Risk Predictor (NAE, Cancer & CVD)',
    page_icon='🩺',
    layout='wide',
    initial_sidebar_state='expanded',
)

st.title('🩺 HIV Non-AIDS Event (NAE) Multi-Risk Calculator')
st.markdown("""
This clinical decision support tool estimates the **calibrated multi-risk profile** for people living with HIV (PWH) on ART, 
evaluating **Overall NAE Risk**, **Non-AIDS Cancer Risk**, and **Cardiovascular Event Risk**, alongside individualized **SHAP explainability**.
""")

MEDIANAS = {
    'LAB_V_num_CHOL': 162.0,
    'LAB_V_num_HDL': 40.0,
    'LAB_V_num_GLUC': 90.0,
    'LAB_V_num_TRIG': 102.0,
    'LAB_V_num_PLT': 217000.0,
    'LAB_V_num_AST': 24.0,
    'LAB_V_num_ALT': 24.0,
}


# -----------------------------------------------------------------------------
# 2. LOAD CALIBRATED & BASE MODELS (.PKL)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_all_models():
  try:
    cal_global = joblib.load('Overall_NADE_modelo_calibrado.pkl')
    cal_cancer = joblib.load('Cancer_modelo_calibrado.pkl')
    cal_cardio = joblib.load('Cardiovascular_modelo_calibrado.pkl')

    base_global = joblib.load('Overall_NADE_modelo_base.pkl')
    base_cancer = joblib.load('Cancer_modelo_base.pkl')
    base_cardio = joblib.load('Cardiovascular_modelo_base.pkl')

    try:
      metadata = joblib.load('metadatos_columnas.pkl')
    except Exception:
      metadata = None

    return (
        cal_global,
        cal_cancer,
        cal_cardio,
        base_global,
        base_cancer,
        base_cardio,
        metadata,
        None,
    )
  except Exception as e:
    return None, None, None, None, None, None, None, str(e)


(
    cal_global,
    cal_cancer,
    cal_cardio,
    base_global,
    base_cancer,
    base_cardio,
    metadata,
    error,
) = load_all_models()

if error:
  st.error(f'⚠️ **Error loading model files (.pkl):** {error}')
  st.info(
      "Ensure 'Overall_NADE_modelo_calibrado.pkl', 'Cancer_modelo_calibrado.pkl', "
      "'Cardiovascular_modelo_calibrado.pkl' and their corresponding '_modelo_base.pkl' files are in the repository."
  )
  st.stop()


# Helper para obtener opciones exactas si existen en metadatos_columnas.pkl
def get_options(col_name, fallback_list):
  if isinstance(metadata, dict) and col_name in metadata:
    opts = [str(x) for x in metadata[col_name] if pd.notna(x)]
    if opts:
      return opts
  return fallback_list


# Helper para generar gráfico SHAP Waterfall individual
def render_shap_waterfall(base_pipe, df_row, title):
  prep = base_pipe.named_steps['preprocessor']
  clf = base_pipe.named_steps['classifier']

  X_prep = prep.transform(df_row)
  feature_names = [
      col.replace('num__', '').replace('cat__', '')
      for col in prep.get_feature_names_out()
  ]
  X_df = pd.DataFrame(X_prep, columns=feature_names)

  try:
    explainer = shap.TreeExplainer(clf)
    shap_exp = explainer(X_df)
  except Exception:
    # Respaldo instantáneo para XGBoost 3.x (evita el bug de base_score='[5E-1]')
    # En datos estandarizados + OHE, un vector de ceros representa el perfil medio de referencia
    background = pd.DataFrame(np.zeros((1, X_df.shape[1])), columns=feature_names)
    explainer = shap.Explainer(
        lambda x: clf.predict_proba(x)[:, 1],
        background,
        feature_names=feature_names,
    )
    shap_exp = explainer(X_df)

  # Si devuelve salida 3D (muestras, features, clases), seleccionar clase positiva (1)
  if len(shap_exp.shape) == 3:
    shap_exp = shap_exp[0, :, 1]
  else:
    shap_exp = shap_exp[0]

  fig, ax = plt.subplots(figsize=(8, 4.5))
  shap.plots.waterfall(shap_exp, max_display=10, show=False)
  plt.title(title, fontsize=11, fontweight='bold')
  plt.tight_layout()
  return fig


# -----------------------------------------------------------------------------
# 3. MAIN NAVIGATION: INDIVIDUAL CALCULATOR VS BATCH VALIDATION
# -----------------------------------------------------------------------------
mode_app = st.radio(
    'Select Operational Mode:',
    ['👤 Individual Patient Assessment', '📂 Batch Cohort Prediction (External Validation)'],
    horizontal=True,
)

st.divider()

if mode_app == '👤 Individual Patient Assessment':
  # ---------------------------------------------------------------------------
  # SIDEBAR & PATIENT PROFILE INPUTS
  # ---------------------------------------------------------------------------
  st.sidebar.header('📋 Patient Demographics')

  edad = st.sidebar.number_input('Age (Years)', min_value=18, max_value=90, value=48)

  # Mapeo visible -> valor real en el dataset CoRIS ('Hombre', 'Mujer', 'Unknown')
  gender_map = {'Male': 'Hombre', 'Female': 'Mujer', 'Unknown': 'Unknown'}
  gender_ui = st.sidebar.selectbox('Sex at Birth', options=list(gender_map.keys()), index=0)
  gender = gender_map[gender_ui]

  seguimiento_anos = st.sidebar.slider(
      'Follow-up Time Horizon (Years)', min_value=0.5, max_value=25.0, value=7.3, step=0.1
  )
  seguimiento_dias = seguimiento_anos * 365.25

  tab1, tab2, tab3 = st.tabs([
      '👤 Demographics & History',
      '🧪 Labs & Metabolic Scores',
      '💊 HIV & ART Profile',
  ])

  with tab1:
    c1, c2 = st.columns(2)
    with c1:
      country = st.selectbox(
          'Country of Origin',
          get_options(
              'Country_origin',
              ['Spain', 'Latin America', 'Central/Eastern Europe', 'Sub-Saharan Africa', 'Others', 'Unknown'],
          ),
          index=0,
      )
      edu = st.selectbox(
          'Educational Level',
          get_options(
              'EDU_cat_label',
              ['Secondary/Vocational', 'University', 'Primary or less', 'Unknown'],
          ),
          index=0,
      )
      mode = st.selectbox(
          'Transmission Mode',
          get_options('MODE_cat', ['MSM', 'Heterosexual', 'IDU', 'Others/Unknown']),
          index=0,
      )
    with c2:
      smoking = st.selectbox(
          'Smoking Status',
          get_options('SMOKING', ['0', '1', 'Unknown']),
          index=0,
          help='0: Non-smoker, 1: Active smoker',
      )
      alcohol = st.selectbox(
          'Alcohol Consumption',
          get_options('ALCOHOL', ['0', '1', 'Unknown']),
          index=0,
          help='0: No/Moderate, 1: Heavy',
      )

  with tab2:
    c1, c2, c3 = st.columns(3)
    with c1:
      chol = st.number_input('Total Cholesterol (mg/dL)', 0, 500, 162)
      gluc = st.number_input('Fasting Glucose (mg/dL)', 0.0, 500.0, 90.0)
      hdl = st.number_input('HDL Cholesterol (mg/dL)', 0, 180, 40)
    with c2:
      trig = st.number_input('Triglycerides (mg/dL)', 0, 500, 102)
      plt_input = st.number_input('Platelets (cells/µL)', 0, 1000000, 217000)
      ast = st.number_input('AST (U/L)', 0, 500, 24)
    with c3:
      alt = st.number_input('ALT (U/L)', 0, 500, 24)

      plt_thousands = (
          (plt_input / 1000.0)
          if plt_input > 0
          else (MEDIANAS['LAB_V_num_PLT'] / 1000.0)
      )
      tyg_visual = np.log((trig * gluc) / 2) if (trig > 0 and gluc > 0) else 0.0
      fib4_visual = (
          (edad * ast) / (plt_thousands * np.sqrt(alt))
          if (plt_thousands > 0 and alt > 0)
          else 0.0
      )

      st.info(
          f'**Calculated TyG Index:** {tyg_visual:.2f}\n\n'
          f'**Calculated FIB-4 Index:** {fib4_visual:.2f}'
      )

  with tab3:
    c1, c2 = st.columns(2)
    with c1:
      vhc_map = {'Negative': 'Negativo', 'Positive': 'Positivo', 'Unknown': 'Unknown'}
      vhc_ui = st.selectbox('Anti-HCV Serostatus (VHC_ab)', list(vhc_map.keys()), index=0)
      vhc = vhc_map[vhc_ui]

      vhb = st.selectbox(
          'HBsAg Serostatus (VHB_ag)',
          get_options('VHB_ag', ['Negativo', 'Positivo', 'Unknown']),
          index=0,
      )
      aids = st.selectbox(
          'Prior AIDS-Defining Event',
          get_options('AIDS_Y', ['No', 'Yes', 'Unknown']),
          index=0,
      )
    with c2:
      cd4 = st.selectbox(
          'Baseline CD4 Category (cells/µL)',
          get_options('CD4_cat', ['>=500', '200-499', '<200', 'Unknown']),
          index=0,
      )
      carga = st.selectbox(
          'Baseline Viral Load (copies/mL)',
          get_options('carga_inicial_cat', ['<100.000', '>=100.000', 'Unknown']),
          index=0,
      )
      year_art = st.selectbox(
          'Year of ART Initiation',
          get_options(
              'Year_of_ART_initiation',
              ['2016-2019', '2012-2015', '2020-2024', '2004-2007', '2008-2011', '<2004', 'Unknown'],
          ),
          index=0,
      )
      tar = st.selectbox(
          'First-line ART Regimen',
          get_options(
              'tipo_primerTAR',
              ['2NRTI+1II', '2NRTI+1NNRTI', '2NRTI+1PI', 'Others', 'Unknown'],
          ),
          index=0,
      )

  st.divider()

  if st.button('🚀 CALCULATE CALIBRATED MULTI-RISK PROFILE', type='primary', use_container_width=True):
    plt_s = plt_input if plt_input > 0 else MEDIANAS['LAB_V_num_PLT']
    alt_s = alt if alt > 0 else MEDIANAS['LAB_V_num_ALT']
    plt_thousands_for_fib4 = plt_s / 1000.0

    tyg_f = np.log((trig * gluc) / 2) if (trig > 0 and gluc > 0) else 8.40
    fib4_f = (edad * ast) / (plt_thousands_for_fib4 * np.sqrt(alt_s))

    input_dict = {
        'edad': edad,
        'LAB_V_num_CHOL': chol,
        'LAB_V_num_HDL': hdl,
        'TyG': tyg_f,
        'FIB4': fib4_f,
        'tiempo_seguimiento': seguimiento_dias,
        'GENDER': str(gender),
        'MODE_cat': str(mode),
        'Country_origin': str(country),
        'EDU_cat_label': str(edu),
        'VHC_ab': str(vhc),
        'VHB_ag': str(vhb),
        'carga_inicial_cat': str(carga),
        'CD4_cat': str(cd4),
        'ALCOHOL': str(alcohol),
        'SMOKING': str(smoking),
        'Year_of_ART_initiation': str(year_art),
        'tipo_primerTAR': str(tar),
        'AIDS_Y': str(aids),
    }

    df_patient = pd.DataFrame([input_dict])

    # Probabilidades calibradas isotónicamente
    prob_global = cal_global.predict_proba(df_patient)[0][1]
    prob_cancer = cal_cancer.predict_proba(df_patient)[0][1]
    prob_cardio = cal_cardio.predict_proba(df_patient)[0][1]

    st.subheader('📊 Calibrated Multi-Risk Assessment Results')
    col_g, col_c, col_v = st.columns(3)

    # A. Overall NAE Risk (Baseline ~9.2%)
    with col_g:
      st.metric('Overall NAE Risk', f'{prob_global:.1%}')
      if prob_global < 0.10:
        st.success('✅ **LOW RISK** (<10%)\n\nNear or below cohort baseline.')
      elif prob_global < 0.25:
        st.warning('⚠️ **MODERATE RISK** (10–25%)\n\nClose clinical monitoring advised.')
      else:
        st.error('🚨 **HIGH RISK** (>25%)\n\nHigh cumulative comorbidity risk.')

    # B. Non-AIDS Cancer Risk (Baseline ~5.4%)
    with col_c:
      st.metric('Non-AIDS Cancer Risk', f'{prob_cancer:.1%}')
      if prob_cancer < 0.06:
        st.success('✅ **LOW RISK** (<6%)\n\nStandard oncological screening.')
      elif prob_cancer < 0.15:
        st.warning('⚠️ **MODERATE RISK** (6–15%)\n\nEnhanced screening recommended.')
      else:
        st.error('🚨 **HIGH RISK** (>15%)\n\nPriority oncological workup.')

    # C. Cardiovascular Event Risk (Baseline ~3.2%)
    with col_v:
      st.metric('Cardiovascular Event Risk', f'{prob_cardio:.1%}')
      if prob_cardio < 0.04:
        st.success('✅ **LOW RISK** (<4%)\n\nStandard cardiovascular prevention.')
      elif prob_cardio < 0.10:
        st.warning('⚠️ **MODERATE RISK** (4–10%)\n\nOptimize lipid & glycemic targets.')
      else:
        st.error('🚨 **HIGH RISK** (>10%)\n\nIntensive CV intervention.')

    # -------------------------------------------------------------------------
    # EXPLAINABLE AI: INDIVIDUAL SHAP WATERFALL PLOTS
    # -------------------------------------------------------------------------
    st.divider()
    st.subheader('🔍 Individualized Explainability (Local SHAP Drivers)')
    st.caption(
        'Positive SHAP values (red) push the risk score higher for this specific patient; '
        'negative values (blue) act as protective factors.'
    )

    shap_tab1, shap_tab2, shap_tab3 = st.tabs([
        'Overall NAE Drivers',
        'Non-AIDS Cancer Drivers',
        'Cardiovascular Drivers',
    ])

    with shap_tab1:
      fig_g = render_shap_waterfall(
          base_global, df_patient, 'Local SHAP Explanation - Overall NAE (LightGBM)'
      )
      st.pyplot(fig_g)
      plt.close(fig_g)

    with shap_tab2:
      fig_c = render_shap_waterfall(
          base_cancer, df_patient, 'Local SHAP Explanation - Non-AIDS Cancer (LightGBM)'
      )
      st.pyplot(fig_c)
      plt.close(fig_c)

    with shap_tab3:
      fig_v = render_shap_waterfall(
          base_cardio, df_patient, 'Local SHAP Explanation - Cardiovascular Event (XGBoost)'
      )
      st.pyplot(fig_v)
      plt.close(fig_v)

    with st.expander('ℹ️ **Technical & Calibration Details**'):
      st.markdown(f"""
- **Patient Parameters:** {edad} years old | Follow-up horizon: {seguimiento_anos:.1f} years.
- **Calculated Metabolic Indexes:** TyG Index = `{tyg_f:.2f}` | FIB-4 Index = `{fib4_f:.2f}`.
- **Calibrated Model Architectures (Isotonic Calibration):**
  - *Overall NAE Risk:* LightGBM (ROC-AUC: `0.956`, PR-AUC: `0.821`, Brier Score: `0.0330`).
  - *Non-AIDS Cancer Risk:* LightGBM (ROC-AUC: `0.935`, PR-AUC: `0.501`, Brier Score: `0.0338`).
  - *Cardiovascular Event Risk:* XGBoost (ROC-AUC: `0.928`, PR-AUC: `0.430`, Brier Score: `0.0225`).
            """)

else:
  # ---------------------------------------------------------------------------
  # BATCH MODE FOR EXTERNAL VALIDATION
  # ---------------------------------------------------------------------------
  st.subheader('📂 Batch Cohort Risk Prediction (CSV / Excel)')
  st.markdown("""
  Upload an anonymized cohort file (`.csv` or `.xlsx`) containing the 19 required predictor columns 
  to compute calibrated multi-risk probabilities across all patients simultaneously.
  """)

  required_cols = [
      'edad',
      'LAB_V_num_CHOL',
      'LAB_V_num_HDL',
      'TyG',
      'FIB4',
      'tiempo_seguimiento',
      'GENDER',
      'MODE_cat',
      'Country_origin',
      'EDU_cat_label',
      'VHC_ab',
      'VHB_ag',
      'carga_inicial_cat',
      'CD4_cat',
      'ALCOHOL',
      'SMOKING',
      'Year_of_ART_initiation',
      'tipo_primerTAR',
      'AIDS_Y',
  ]

  uploaded_file = st.file_uploader('Upload Cohort Dataset', type=['csv', 'xlsx'])

  if uploaded_file is not None:
    try:
      if uploaded_file.name.endswith('.csv'):
        df_batch = pd.read_csv(uploaded_file)
      else:
        df_batch = pd.read_excel(uploaded_file)

      missing_cols = [c for c in required_cols if c not in df_batch.columns]
      if missing_cols:
        st.error(f'Missing required columns in uploaded file: `{missing_cols}`')
      else:
        X_batch = df_batch[required_cols].copy()
        cat_cols = [
            'GENDER',
            'MODE_cat',
            'Country_origin',
            'EDU_cat_label',
            'VHC_ab',
            'VHB_ag',
            'carga_inicial_cat',
            'CD4_cat',
            'ALCOHOL',
            'SMOKING',
            'Year_of_ART_initiation',
            'tipo_primerTAR',
            'AIDS_Y',
        ]
        for c in cat_cols:
          X_batch[c] = X_batch[c].fillna('Unknown').astype(str)

        df_out = df_batch.copy()
        df_out['Prob_Overall_NAE'] = cal_global.predict_proba(X_batch)[:, 1].round(4)
        df_out['Prob_NonAIDS_Cancer'] = cal_cancer.predict_proba(X_batch)[:, 1].round(4)
        df_out['Prob_CVD'] = cal_cardio.predict_proba(X_batch)[:, 1].round(4)

        st.success(f'Successfully processed **{len(df_out)}** patient records.')
        st.dataframe(
            df_out[['Prob_Overall_NAE', 'Prob_NonAIDS_Cancer', 'Prob_CVD']].head(20),
            use_container_width=True,
        )

        csv_buffer = df_out.to_csv(index=False).encode('utf-8')
        st.download_button(
            label='⬇️ Download Predictions CSV',
            data=csv_buffer,
            file_name='CoRIS_Calibrated_MultiRisk_Predictions.csv',
            mime='text/csv',
            type='primary',
        )
    except Exception as e:
      st.error(f'Error processing uploaded dataset: {e}')

# SIDEBAR INFORMATIVA
st.sidebar.markdown('---')
st.sidebar.markdown('### Model Information')
st.sidebar.info(
    'This predictive tool runs on isotonically calibrated LightGBM and XGBoost pipelines '
    'trained on the Spanish CoRIS cohort (n = 16,981).'
)
