import gradio as gr
import numpy as np
import joblib
import pandas as pd

# ------------------------------
# 1️⃣ Load models and preprocessing objects
# ------------------------------
svm_model = joblib.load('../models/svm_model_40k_final.pkl')
scaler = joblib.load('../models/scaler_40k_final.pkl')
tfidf = joblib.load('../models/tfidf_vectorizer_40k.pkl')
svd = joblib.load('../models/svd_40k.pkl')

main_category_mapping = {'Art':0, 'Comics':1, 'Crafts':2, 'Dance':3, 'Design':4, 'Fashion':5,
                         'Film & Video':6, 'Food':7, 'Games':8, 'Journalism':9, 'Music':10,
                         'Photography':11, 'Publishing':12, 'Technology':13, 'Theater':14}

country_mapping = {'US':0, 'GB':1, 'CA':2, 'AU':3, 'DE':4, 'FR':5, 'NL':6, 'IT':7,
                   'ES':8, 'MX':9, 'SE':10, 'CH':11, 'NO':12, 'DK':13, 'JP':14}

# ------------------------------
# 2️⃣ Predict function
# ------------------------------
def predict_success(goal_usd, name, usd_pledged, duration, start_month, end_month, main_category, country):
    name_length = len(name)
    goal_usd_log = np.log1p(goal_usd)
    usd_pledged_log = np.log1p(usd_pledged)
    pledge_ratio = usd_pledged_log / (goal_usd_log + 1)
    
    numeric = np.array([goal_usd_log, usd_pledged_log, pledge_ratio, name_length, duration, start_month, end_month]).reshape(1, -1)
    numeric_scaled = scaler.transform(numeric)
    
    main_cat_encoded = np.array([[main_category_mapping.get(main_category, 0),
                                  country_mapping.get(country, 0)]])
    
    text_vect = tfidf.transform([name])
    text_reduced = svd.transform(text_vect)
    
    X_input = np.hstack([numeric_scaled, main_cat_encoded, text_reduced])
    
    pred_class = svm_model.predict(X_input)[0]
    pred_prob = svm_model.predict_proba(X_input).max() * 100
    
    return f"Predicted Class: {'Success' if pred_class==1 else 'Failure'} ({pred_prob:.2f}%)"

# ------------------------------
# 3️⃣ Model report function
# ------------------------------
def get_model_reports():
    data = {
        "Model": ["SVM", "Random Forest", "Logistic Regression", "Naive Bayes", "KNN"],
        "Accuracy": [99.78, 99.55, 99.61, 74.42, 93.96],
        "Confusion Matrix": [
            "[[3986, 14], \n [3, 3997]]",
            "[[3974, 26], \n [10, 3990]]",
            "[[3974, 26], \n [5, 3995]]",
            "[[3409, 591],\n [1455, 2545]]",
            "[[3582, 418],\n [65, 3935]]"
        ]
    }
    df = pd.DataFrame(data)
    return df

# ------------------------------
# 4️⃣ Build Gradio Interface (Bigger Widgets & Fonts)
# ------------------------------
with gr.Blocks(css="""
    body {font-family: 'Arial'; background-color: #F9FAFB;}
    h1 {font-size: 48px; color: #4CAF50; text-align: center; margin-bottom: 30px;}
    
    .gr-label {font-size: 24px; font-weight: bold;}
    .gr-textbox, .gr-number, .gr-dropdown {font-size: 22px !important; height: 70px !important; padding: 15px !important;}
    .gr-button {background-color: #4CAF50 !important; color: white !important; font-size: 26px !important; padding: 20px !important; border-radius: 12px;}
    .gr-row {gap: 30px; margin-bottom: 30px;}
    .gr-dataframe {font-size: 20px;}
""") as demo:
    
    gr.HTML("<h1>Kickstarter  Success Predictor</h1>")
    
    with gr.Tab("Predict Success"):
        with gr.Row():
            goal_input = gr.Number(label="Goal USD")
            usd_pledged_input = gr.Number(label="USD Pledged")
            duration_input = gr.Number(label="Duration (days)")
        with gr.Row():
            start_month_input = gr.Number(label="Start Month (1-12)")
            end_month_input = gr.Number(label="End Month (1-12)")
            name_input = gr.Textbox(label="Campaign Name")
        with gr.Row():
            main_cat_input = gr.Dropdown(label="Main Category", choices=list(main_category_mapping.keys()))
            country_input = gr.Dropdown(label="Country", choices=list(country_mapping.keys()))
            predict_btn = gr.Button("Predict")
        
        prediction_output = gr.Textbox(label="Prediction", interactive=False, lines=2)
        
        predict_btn.click(
            predict_success,
            inputs=[goal_input, name_input, usd_pledged_input, duration_input, start_month_input, end_month_input, main_cat_input, country_input],
            outputs=prediction_output
        )
    
    with gr.Tab("Model Reports"):
        report_df = get_model_reports()
        gr.Dataframe(value=report_df, headers=["Model","Accuracy","Confusion Matrix"], interactive=False)
    
demo.launch()
