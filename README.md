⚡ Electricity Usage & Bill Forecaster (Gujarat)

An interactive machine learning web application that predicts monthly household electricity consumption (kWh) and calculates itemized electricity bills in INR (₹) for Torrent Power (Ahmedabad RGP) and UGVCL (Urban RGPU) residential consumers in Gujarat, India.
Author: Pancholi Sakshi (Enrollment No: 2401031800133)
University: Silver Oak University
Organization: ACA - Bharat Cares

🚀 Key Features

• ML Consumption Forecasting: Uses a Scikit-learn RandomForestRegressor trained on 2,000 season-aware household records (data/synthetic_data.csv) to predict monthly kWh usage.
• Gujarat Telescopic Tariff Engine (src/tariff.py): Computes exact slab-wise energy charges, fixed/demand charges, FPPAS (₹2.50/unit), and 15% Government Electricity Duty for both Torrent Power and UGVCL.
• Persistent SQLite History (src/db.py): Logs user appliance configurations and itemized bills into database/energy_logs.db.
• Interactive Streamlit & Plotly Dashboard (app.py): Features a two-tab interface with real-time bill receipts, KPI summaries, historical bill comparisons, and appliance kWh share charts.

🛠️ Tech Stack

• Language: Python 3.12+
• Frontend: Streamlit
• Machine Learning & Data: Scikit-learn, Pandas, NumPy, Joblib
• Visualization: Plotly
• Database: SQLite (sqlite3)

📂 Project Structure

Show Code
Download diagram SVG

💻 How to Run Locally

1. Clone the repository:bash
git clone https://github.com/SakshiPancholi-sou/PBL_Project.git
cd PBL_Project
Use code with caution.
2. Install dependencies:bash
pip install -r requirements.txt
Use code with caution.
3. Run the Streamlit dashboard:bash
streamlit run app.py
Use code with caution.
(Note: If models/energy_model.joblib is missing, the app automatically runs src/train.py on startup.)
