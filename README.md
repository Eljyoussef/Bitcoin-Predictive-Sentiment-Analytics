QUANT_ENGINE_V1: Bitcoin Predictive Sentiment Analytics


A high-performance quantitative analysis framework that bridges Natural Language Processing (NLP) with Machine Learning to forecast Bitcoin (BTC-GBP) market returns. This project utilizes an ETL pipeline to ingest global news, scores market sentiment via a dual-library approach, and employs a Multi-Output Random Forest Regressor to predict the next-day OHLC candlestick and percentage move.

🚀 System Architecture & Pipeline
The engine operates on a synchronized three-tier architecture:

Data Ingestion Layer: Scrapes real-time headlines using the SerpAPI Google News engine.

Intelligence Layer: * NLP: Dual-scoring via VADER (lexicon-based) and TextBlob (rule-based) for high-fidelity sentiment vectors.

Machine Learning: A Scikit-Learn MultiOutputRegressor trained on stationary financial data (percentage returns and ratios) rather than absolute price points to ensure mathematical validity.

Visualization Layer: A FastAPI-driven dashboard featuring interactive Plotly charts, institutional-grade reporting, and a cross-model verification link to the Gemini-2.5-Flash Oracle.

🛠 Installation & Setup
1. Environment Preparation
Ensure you have Python 3.10+ installed.

Bash
# Initialize Virtual Environment
python -m venv btc_env

# Activate Environment (Windows)
btc_env\Scripts\activate

# Activate Environment (Linux/macOS)
source btc_env/bin/activate

# Install Dependencies
pip install -r requirements.txt
2. Configuration
Open config/settings.py and input your API credentials:

SERPAPI_KEY: For news ingestion.

GEMINI_API_KEY: For the AI Oracle verification report.

⚡ Execution Protocol
The system is designed for single-command orchestration via run.py.

Step 1: Bootstrap & Initialize
Run the orchestrator once to build the directory structure (/data, /logs) and initialize the SQLite schema.

Bash
python run.py
Wait for "Database schema verified" then exit with Ctrl+C.

Step 2: Historical Data Injection (Migration)
To enable the ML model to generate immediate predictions, migrate your historical article database and fetch synchronized OHLC data.

Bash
python migrate_db.py
Step 3: Deployment
Launch the full production stack. This starts the background scheduler (running ETL/ML loops) and the web server simultaneously.

Bash
python run.py
Access Dashboard: http://127.0.0.1:8000/dashboard

📊 Core Features
🔹 Quantitative Forecasting
Unlike basic tracking bots, this system calculates Stationary Target Returns. It predicts the percentage variance of the next-day Open, High, Low, and Close, reconstructing a "Prediction Candle" displayed in the UI.

🔹 Divergence Analysis
The dual-axis Price & Sentiment Overlay allows quants to identify market "exhaustion" or "accumulation" phases where news sentiment diverges from price action.

🔹 AI Oracle Verification
Integrated "Machine-to-Machine" verification. With one click, the system transmits its mathematical state to a peer LLM (Gemini) to cross-reference algorithmic predictions with macro-economic logic, generating an institutional research briefing.

📁 Project Structure
Plaintext
├── config/             # Environment & API configurations
├── data/               # Persistent SQLite storage
├── src/
│   ├── api.py          # FastAPI server & Plotly rendering
│   ├── database.py     # SQLAlchemy connection engine
│   ├── fetch_data.py   # ETL pipeline (Scraping & YFinance)
│   ├── ml_predict.py   # Random Forest Quant Model
│   ├── models.py       # SQL Schema definitions
│   └── scheduler.py    # Background automation loop
├── templates/          # Professional Swiss-design UI
├── run.py              # Master Orchestrator
└── migrate_db.py       # Data Imputation tool
🛡 Disclaimer
This tool is for quantitative research and educational purposes only. Market trading involves significant risk. Predictive models are based on historical correlations and do not guarantee future results.