import os

# Base directory of the entire project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Folders
DATA_DIR = os.path.join(BASE_DIR, 'data')
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')
LOGS_DIR = os.path.join(BASE_DIR, 'logs')

# Database
DB_PATH = os.path.join(DATA_DIR, 'news.db')
DATABASE_URL = f"sqlite:///{DB_PATH}"

# API Keys
SERPAPI_KEY = ""
DEEPSEEK_API_KEY = ""  
GEMINI_API_KEY = ""