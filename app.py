import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
from sklearn.metrics import r2_score

# Must be the very first Streamlit command
st.set_page_config(page_title="Retail AI Forecast", layout="wide", page_icon="⚡")

# Modern CSS Injection
st.markdown("""
<style>
    /* Global Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main Background & Gradient */
    .stApp {
        background: #0e1117;
        color: #e0e0e0;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1c24 0%, #0e1117 100%);
        border-right: 1px solid #2a2d3d;
    }
    
    /* Custom Header Gradient */
    .hero-title {
        background: -webkit-linear-gradient(45deg, #FF6B6B, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 0px;
    }
    .hero-subtitle {
        color: #8f95a5;
        font-size: 1.1rem;
        margin-top: -10px;
        margin-bottom: 2rem;
    }
    
    /* Metric Cards */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: #4ECDC4 !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 1rem;
        color: #8f95a5 !important;
    }
    
    /* Beautiful Warning/Alert boxes */
    .stAlert {
        border-radius: 12px;
        border: none;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
    }
    
    /* Button Styling */
    .stButton>button {
        background: linear-gradient(90deg, #4ECDC4 0%, #2980b9 100%);
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(78, 205, 196, 0.4);
        color: white;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    models = {}
    if os.path.exists('models/model_results.pkl'):
        model_names = ['Linear Regression', 'Decision Tree', 'Random Forest', 'XGBoost']
        for name in model_names:
            path = f'models/{name.replace(" ", "_").lower()}_pipeline.pkl'
            if os.path.exists(path):
                models[name] = joblib.load(path)
        results = joblib.load('models/model_results.pkl')
        return models, results
    return None, None

def main():
    st.sidebar.markdown("<h2 style='text-align: center; color: #4ECDC4;'>⚡ NextGen Retail</h2>", unsafe_allow_html=True)
    st.sidebar.markdown("---")
    
    menu = st.sidebar.radio("Navigation", [
        "🏠 Dashboard Overview", 
        "📊 Deep Analytics (EDA)", 
        "🤖 AI Engine Comparison", 
        "🔮 What-If Simulator", 
        "⚙️ MLOps & Retraining"
    ])
    
    st.sidebar.markdown("---")
    st.sidebar.caption("System Status: 🟢 Online")
    
    # Load data
    df = pd.read_csv('retail_complex_10000.csv') if os.path.exists('retail_complex_10000.csv') else pd.DataFrame()
    models, results = load_models()
    best_model = models.get('XGBoost') if models else None
    
    if menu == "🏠 Dashboard Overview":
        st.markdown("<div class='hero-title'>Enterprise AI Forecast</div>", unsafe_allow_html=True)
        st.markdown("<div class='hero-subtitle'>Actionable intelligence for modern retail operations.</div>", unsafe_allow_html=True)
        
        if not df.empty:
            # Top KPIs
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Records", f"{len(df):,}")
            col2.metric("Total Revenue", f"${(df['Price']*df['Quantity']).sum():,.0f}")
            col3.metric("Avg Margin (Discount)", f"{df['Discount'].mean()*100:.1f}%")
            col4.metric("Active Regions", f"{df['Region'].nunique()}")
            
            st.markdown("---")
            st.subheader("🚨 Intelligent Threat & Anomaly Detection")
            
            mean_q = df['Quantity'].mean()
            std_q = df['Quantity'].std()
            recent_data = df.tail(200)
            high_demand = recent_data[recent_data['Quantity'] > mean_q + 1.8 * std_q]
            
            if not high_demand.empty:
                st.error(f"⚠️ Action Required: Detected {len(high_demand)} abnormal demand spikes in recent transactions.")
                
                # Show cards for top 3 anomalies
                top_3 = high_demand.nlargest(3, 'Quantity')
                a1, a2, a3 = st.columns(3)
                for idx, (i, row) in enumerate(top_3.iterrows()):
                    col = [a1, a2, a3][idx]
                    with col:
                        st.info(f"📈 **Surge Detected**\n\n**Category:** {row['Category']}\n**Region:** {row['Region']}\n**Vol:** {row['Quantity']} units")
            else:
                st.success("✅ Operational Status: Normal. No extreme anomalies detected.")
                
            st.markdown("<br><h4>Raw Data Feed</h4>", unsafe_allow_html=True)
            st.dataframe(df.head(50), use_container_width=True)
            
    elif menu == "📊 Deep Analytics (EDA)":
        st.markdown("<div class='hero-title'>Deep Analytics</div>", unsafe_allow_html=True)
        st.markdown("<div class='hero-subtitle'>Uncover hidden patterns in your sales data.</div>", unsafe_allow_html=True)
        
        if df.empty: return
        
        c1, c2 = st.columns(2)
        with c1:
            cat_data = df.groupby('Category')['Quantity'].sum().reset_index()
            fig1 = px.pie(cat_data, values='Quantity', names='Category', hole=0.4, title='Volume Share by Category', color_discrete_sequence=px.colors.sequential.Tealgrn)
            fig1.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
            st.plotly_chart(fig1, use_container_width=True)
            
        with c2:
            monthly = df.groupby('Month')['Quantity'].mean().reset_index()
            fig2 = px.area(monthly, x='Month', y='Quantity', title='Average Monthly Demand Trend', color_discrete_sequence=['#FF6B6B'])
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
            st.plotly_chart(fig2, use_container_width=True)
            
        fig3 = px.box(df, x='Region', y='Quantity', color='Region', title='Demand Variance Across Regions', color_discrete_sequence=px.colors.qualitative.Pastel)
        fig3.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
        st.plotly_chart(fig3, use_container_width=True)
        
    elif menu == "🤖 AI Engine Comparison":
        st.markdown("<div class='hero-title'>AI Engine Telemetry</div>", unsafe_allow_html=True)
        st.markdown("<div class='hero-subtitle'>Live performance metrics of deployed machine learning models.</div>", unsafe_allow_html=True)
        
        if not results: return
        metrics_df = pd.DataFrame(results).T.reset_index().rename(columns={'index': 'Model'})
        
        st.dataframe(metrics_df.style.background_gradient(cmap='viridis', subset=['R2']), use_container_width=True)
        
        c1, c2 = st.columns(2)
        with c1:
            fig_r2 = px.bar(metrics_df, x='Model', y='R2', text='R2', title='Accuracy Score (R²)', color='R2', color_continuous_scale='Teal')
            fig_r2.update_traces(texttemplate='%{text:.3f}', textposition='outside')
            fig_r2.update_layout(yaxis_range=[0.8, 1.0], plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
            st.plotly_chart(fig_r2, use_container_width=True)
            
        with c2:
            fig_err = go.Figure(data=[
                go.Bar(name='MAE', x=metrics_df['Model'], y=metrics_df['MAE'], marker_color='#FF6B6B'),
                go.Bar(name='RMSE', x=metrics_df['Model'], y=metrics_df['RMSE'], marker_color='#4ECDC4')
            ])
            fig_err.update_layout(barmode='group', title='Error Rates (Lower is Better)', plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
            st.plotly_chart(fig_err, use_container_width=True)

    elif menu == "🔮 What-If Simulator":
        st.markdown("<div class='hero-title'>Predictive Simulator</div>", unsafe_allow_html=True)
        st.markdown("<div class='hero-subtitle'>Simulate pricing strategies using the XGBoost engine.</div>", unsafe_allow_html=True)
        
        if not best_model: return
        
        with st.container():
            st.markdown("""<div style='background:#1a1c24; padding:20px; border-radius:10px; border:1px solid #2a2d3d;'>""", unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                category = st.selectbox("Category", df['Category'].unique() if not df.empty else ['Electronics'])
                sub_category = st.selectbox("Sub-Category", df['Sub-Category'].unique() if not df.empty else ['Laptop'])
                month = st.slider("Target Month", 1, 12, 6)
            with c2:
                region = st.selectbox("Region", df['Region'].unique() if not df.empty else ['North'])
                segment = st.selectbox("Segment", df['Segment'].unique() if not df.empty else ['Consumer'])
                year = st.selectbox("Year", [2024, 2025])
            with c3:
                price = st.number_input("Unit Price ($)", value=100.0)
                discount = st.slider("Discount Margin", 0.0, 0.5, 0.1)
                lag_1 = st.number_input("Last Month Volume", value=50.0)
                rolling_mean = st.number_input("Market Trend Index", value=55.0)
            st.markdown("</div>", unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🚀 Run Neural Simulation", use_container_width=True):
            input_df = pd.DataFrame({'Month': [month], 'Year': [year], 'Category': [category], 'Sub-Category': [sub_category],
                                     'Region': [region], 'Segment': [segment], 'Discount': [discount], 'Price': [price],
                                     'Lag_1': [lag_1], 'Rolling_Mean': [rolling_mean]})
            pred = best_model.predict(input_df)[0]
            
            pc1, pc2 = st.columns([1, 2])
            with pc1:
                st.markdown("<div style='text-align:center; padding:30px; background:linear-gradient(135deg, #1f2235, #141624); border-radius:15px; border: 1px solid #4ECDC4;'>", unsafe_allow_html=True)
                st.markdown("<h3 style='color:#8f95a5;'>Projected Demand</h3>", unsafe_allow_html=True)
                st.markdown(f"<h1 style='color:#4ECDC4; font-size:4rem; margin:0;'>{int(pred)}</h1>", unsafe_allow_html=True)
                st.markdown("<p style='color:#8f95a5;'>Units / Month</p>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
                
            with pc2:
                prices = [price*0.8, price*0.9, price, price*1.1, price*1.2]
                sim_data = pd.concat([input_df]*5, ignore_index=True)
                sim_data['Price'] = prices
                preds = best_model.predict(sim_data)
                
                elasticity_df = pd.DataFrame({'Scenario': ['-20%', '-10%', 'Current', '+10%', '+20%'], 'Price': prices, 'Demand': preds})
                fig_el = px.line(elasticity_df, x='Price', y='Demand', markers=True, title='Price Elasticity Curve', text='Demand')
                fig_el.update_traces(textposition='top center', line=dict(color='#FF6B6B', width=3), marker=dict(size=10, color='#4ECDC4'))
                fig_el.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
                st.plotly_chart(fig_el, use_container_width=True)

    elif menu == "⚙️ MLOps & Retraining":
        st.markdown("<div class='hero-title'>MLOps Control Center</div>", unsafe_allow_html=True)
        st.markdown("<div class='hero-subtitle'>Monitor data drift and trigger continuous learning pipelines.</div>", unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader("Ingest New Batch Data (CSV format)", type="csv")
        if uploaded_file:
            new_df = pd.read_csv(uploaded_file)
            st.success("✅ Secure Data Ingestion Complete")
            st.dataframe(new_df.head(), use_container_width=True)
            
            if best_model and st.button("Evaluate Live Model Resilience"):
                y_new = new_df['Quantity']
                y_pred = best_model.predict(new_df.drop('Quantity', axis=1))
                new_r2 = r2_score(y_new, y_pred)
                drift = new_r2 - results['XGBoost']['R2']
                
                st.metric("New R² Score", f"{new_r2:.4f}", f"{drift:.4f} Data Drift")
                
                if new_r2 < 0.90:
                    st.error("⚠️ CRITICAL: Model resilience dropped. Immediate retraining advised.")
                else:
                    st.success("✅ Model maintaining high accuracy bounds.")
                    
            if st.button("🔄 Initiate Production Retraining Sequence", use_container_width=True):
                with st.spinner("Initializing XGBoost cluster training..."):
                    os.system("python train_models.py")
                    st.cache_resource.clear()
                    st.success("✅ Sequence complete. NextGen models deployed to production.")
                    st.rerun()

if __name__ == "__main__":
    main()
