import os
import threading
import uvicorn
import logging
from config.settings import DATA_DIR, LOGS_DIR
from src.database import Base, engine
from src.scheduler import start_background_scheduler

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def initialize_system():
    logger.info("Initializing System Architecture...")
    
    # Ensure directories exist
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
        
    # Initialize SQLite Database tables
    Base.metadata.create_all(bind=engine)
    logger.info("Database schema verified and loaded.")

if __name__ == "__main__":
    # 1. Setup the environment
    initialize_system()
    
    # 2. Start the ML & Scraping Scheduler in a background thread
    scheduler_thread = threading.Thread(target=start_background_scheduler, daemon=True)
    scheduler_thread.start()
    
    # 3. Start the Web Server on the main thread
    logger.info("Starting FastAPI Web Dashboard...")
    uvicorn.run("src.api:app", host="127.0.0.1", port=8000, reload=False)