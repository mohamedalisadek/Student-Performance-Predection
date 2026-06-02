import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report

# Set page config
st.set_page_config(page_title="Student Performance Prediction Dashboard", layout="wide")

# Title
st.title("🎓 Student Performance Prediction Dashboard")
st.markdown("Interactive comparison of machine learning models for predicting student academic performance")

# Load models and data
@st.cache_resource
def load_models_and_data():
    try:
        # Load regression models
        lin_reg = joblib.load('lin_reg_model.pkl')
        ridge_reg = joblib.load('ridge_reg_model.pkl')
        lasso_reg = joblib.load('lasso_reg_model.pkl')
        xgb_reg = joblib.load('xgb_reg_model.pkl')
        rf_reg = joblib.load('rf_reg_model.pkl')
        
        # Load binary classification models
        rf_clf = joblib.load('rf_clf_model.pkl')
        svm_clf = joblib.load('svm_clf_model.pkl')
        log_reg = joblib.load('log_reg_model.pkl')
        knn = joblib.load('knn_model.pkl')
        dt_clf = joblib.load('dt_clf_model.pkl')
        
        # Load test data
        X_test = joblib.load('X_test.pkl')
        y_test = joblib.load('y_test.pkl')
        X_test_balanced_pass = joblib.load('X_test_balanced_pass.pkl')
        y_test_balanced_pass = joblib.load('y_test_balanced_pass.pkl')
        
        return {
            'regression': {
                'Linear Regression': lin_reg,
                'Ridge Regression': ridge_reg,
                'Lasso Regression': lasso_reg,
                'XGBoost': xgb_reg,
                'Random Forest': rf_reg
            },
            'binary': {
                'Random Forest': rf_clf,
                'SVM': svm_clf,
                'Logistic Regression': log_reg,
                'KNN': knn,
                'Decision Tree': dt_clf
            },
            'X_test': X_test,
            'y_test': y_test,
            'X_test_binary': X_test_balanced_pass,
            'y_test_binary': y_test_balanced_pass
        }
    except FileNotFoundError:
        st.error("⚠️ Model files not found. Please ensure all model pickle files are in the current directory.")
        return None

models_data = load_models_and_data()

if models_data:
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["📊 Regression", "🎯 Binary Classification", "📈 Model Comparison"])
    
    # TAB 1: REGRESSION
    with tab1:
        st.header("Regression Model Comparison (Final Score Prediction)")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            selected_model = st.selectbox(
                "Select Regression Model",
                list(models_data['regression'].keys()),
                key="reg_model"
            )
        
        with col2:
            model = models_data['regression'][selected_model]
            y_pred = model.predict(models_data['X_test'])
            
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
            mae = mean_absolute_error(models_data['y_test'], y_pred)
            rmse = np.sqrt(mean_squared_error(models_data['y_test'], y_pred))
            r2 = r2_score(models_data['y_test'], y_pred)
            
            col1_metric, col2_metric, col3_metric = st.columns(3)
            with col1_metric:
                st.metric("MAE", f"{mae:.4f}")
            with col2_metric:
                st.metric("RMSE", f"{rmse:.4f}")
            with col3_metric:
                st.metric("R² Score", f"{r2:.4f}")
        
        # Residual Plot
        col1_plot, col2_plot = st.columns(2)
        
        with col1_plot:
            st.subheader("Residual Plot")
            residuals = models_data['y_test'] - y_pred
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.scatter(y_pred, residuals, alpha=0.5, s=20)
            ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
            ax.set_xlabel("Predicted Values")
            ax.set_ylabel("Residuals")
            ax.set_title(f"{selected_model} - Residual Error Plot")
            st.pyplot(fig)
        
        with col2_plot:
            st.subheader("Predicted vs Actual")
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.scatter(models_data['y_test'], y_pred, alpha=0.5, s=20)
            ax.plot([models_data['y_test'].min(), models_data['y_test'].max()], 
                   [models_data['y_test'].min(), models_data['y_test'].max()], 'r--', linewidth=2)
            ax.set_xlabel("Actual Values")
            ax.set_ylabel("Predicted Values")
            ax.set_title(f"{selected_model} - Actual vs Predicted")
            st.pyplot(fig)
    
    # TAB 2: BINARY CLASSIFICATION
    with tab2:
        st.header("Binary Classification Model Comparison (Pass/Fail Prediction)")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            selected_bin_model = st.selectbox(
                "Select Binary Classification Model",
                list(models_data['binary'].keys()),
                key="bin_model"
            )
        
        with col2:
            model = models_data['binary'][selected_bin_model]
            y_pred = model.predict(models_data['X_test_binary'])
            
            from sklearn.metrics import accuracy_score
            accuracy = accuracy_score(models_data['y_test_binary'], y_pred)
            
            col1_metric, col2_metric = st.columns(2)
            with col1_metric:
                st.metric("Test Accuracy", f"{accuracy:.4f}")
            with col2_metric:
                if hasattr(model, 'predict_proba'):
                    y_prob = model.predict_proba(models_data['X_test_binary'])[:, 1]
                    fpr, tpr, _ = roc_curve(models_data['y_test_binary'], y_prob)
                    roc_auc = auc(fpr, tpr)
                    st.metric("ROC-AUC", f"{roc_auc:.4f}")
        
        # Confusion Matrix and ROC Curve
        col1_plot, col2_plot = st.columns(2)
        
        with col1_plot:
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(models_data['y_test_binary'], y_pred)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                       xticklabels=['Fail', 'Pass'], yticklabels=['Fail', 'Pass'])
            ax.set_ylabel('Actual')
            ax.set_xlabel('Predicted')
            st.pyplot(fig)
        
        with col2_plot:
            st.subheader("ROC Curve")
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(models_data['X_test_binary'])[:, 1]
                fpr, tpr, _ = roc_curve(models_data['y_test_binary'], y_prob)
                roc_auc = auc(fpr, tpr)
                
                fig, ax = plt.subplots(figsize=(6, 5))
                ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.2f}')
                ax.plot([0, 1], [0, 1], color='navy', linestyle='--', linewidth=2)
                ax.set_xlabel('False Positive Rate')
                ax.set_ylabel('True Positive Rate')
                ax.set_title('ROC Curve')
                ax.legend(loc="lower right")
                ax.set_xlim([0.0, 1.0])
                ax.set_ylim([0.0, 1.05])
                st.pyplot(fig)
            else:
                st.info("This model does not support probability predictions")
        
        # Classification Report
        st.subheader("Classification Report")
        report = classification_report(models_data['y_test_binary'], y_pred, 
                                      target_names=['Fail', 'Pass'], output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df, use_container_width=True)
    
    # TAB 3: MODEL COMPARISON
    with tab3:
        st.header("Overall Model Performance Comparison")
        
        # Regression Summary Table
        st.subheader("📊 Regression Models Summary")
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        
        reg_results = []
        for model_name, model in models_data['regression'].items():
            y_pred = model.predict(models_data['X_test'])
            mae = mean_absolute_error(models_data['y_test'], y_pred)
            rmse = np.sqrt(mean_squared_error(models_data['y_test'], y_pred))
            r2 = r2_score(models_data['y_test'], y_pred)
            reg_results.append({
                'Model': model_name,
                'MAE': f"{mae:.4f}",
                'RMSE': f"{rmse:.4f}",
                'R² Score': f"{r2:.4f}"
            })
        
        reg_df = pd.DataFrame(reg_results)
        st.dataframe(reg_df, use_container_width=True)
        
        # Binary Classification Summary Table
        st.subheader("🎯 Binary Classification Models Summary")
        
        bin_results = []
        from sklearn.metrics import accuracy_score
        for model_name, model in models_data['binary'].items():
            y_pred = model.predict(models_data['X_test_binary'])
            accuracy = accuracy_score(models_data['y_test_binary'], y_pred)
            
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(models_data['X_test_binary'])[:, 1]
                fpr, tpr, _ = roc_curve(models_data['y_test_binary'], y_prob)
                roc_auc = auc(fpr, tpr)
            else:
                roc_auc = np.nan
            
            bin_results.append({
                'Model': model_name,
                'Accuracy': f"{accuracy:.4f}",
                'ROC-AUC': f"{roc_auc:.4f}" if not np.isnan(roc_auc) else "N/A"
            })
        
        bin_df = pd.DataFrame(bin_results)
        st.dataframe(bin_df, use_container_width=True)
        
        # Key Insights
        st.subheader("💡 Key Insights")
        
        insights_col1, insights_col2 = st.columns(2)
        
        with insights_col1:
            st.markdown("""
            ### Best Performing Models:
            - **Regression**: XGBoost & Random Forest
            - **Binary Classification**: Random Forest
            - **Reason**: Ensemble methods capture complex non-linear relationships
            
            ### Data Handling:
            - ✅ SMOTE applied for class balancing
            - ✅ Features scaled with StandardScaler
            - ✅ Outliers handled with quantile-based clipping
            """)
        
        with insights_col2:
            st.markdown("""
            ### Most Important Factors:
            1. **Quiz & Midterm Scores** - Strong indicators
            2. **Lecture Attendance** - Engagement matters
            3. **Prior Academic Performance** - Past success predicts future
            4. **Engagement Score** - Multi-dimensional behavioral metric
            5. **Stress-Sleep Ratio** - Wellness impacts performance
            """)

else:
    st.error("Failed to load models. Please check that all required files are present.")
