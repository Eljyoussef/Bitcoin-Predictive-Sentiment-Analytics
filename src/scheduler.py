import schedule
import time
import asyncio
import logging
from src.fetch_data import main as fetch_all_data
from src.ml_predict import generate_predictions

logger = logging.getLogger(__name__)

def daily_job():
    logger.info("--- Starting Daily Pipeline ---")
    asyncio.run(fetch_all_data())
    generate_predictions()
    logger.info("--- Daily Pipeline Completed ---")

def start_background_scheduler():
    logger.info("Background Scheduler Started. Executing immediate initial run...")
    
    daily_job() # FORCE EXECUTION IMMEDIATELY ON STARTUP
    
    schedule.every().day.at("01:47").do(daily_job)
    
    logger.info("Initial run complete. Now monitoring schedule...")
    while True:
        schedule.run_pending()
        time.sleep(60)