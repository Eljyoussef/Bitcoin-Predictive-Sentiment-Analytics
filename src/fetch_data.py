import logging
import os
from datetime import datetime
from sqlalchemy import func
from src.database import SessionLocal
from src.models import NewsArticle, TrainingData
from src.sentiment_analysis import get_data, data_to_dict, sentiment_analysis
from config.settings import LOGS_DIR
import yfinance as yf
import asyncio

logging.basicConfig(
    level=logging.INFO,
    filename=os.path.join(LOGS_DIR, 'fetch_data.log'), 
    filemode='a',
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def get_unproccessed_data():
    params = {"engine": "google_news", "hl": "en", "q": "bitcoin"}
    try:
        data = get_data(params)
        return data_to_dict(data)
    except Exception as e:
        logger.error(f'Error fetching google news data: {e}')
        return []

async def fetch_and_store_data():
    try:
        data = get_unproccessed_data()
        if not data: return 0
        titles = [item['title'] for item in data]
        
        with SessionLocal() as db:
            existing_titles = {row[0] for row in db.query(NewsArticle.title).filter(NewsArticle.title.in_(titles)).all()}        
            new_articles = [item for item in data if item['title'] not in existing_titles]
        
            seen_titles = set()
            deduped = [item for item in new_articles if item['title'] not in seen_titles and not seen_titles.add(item['title'])]
                    
            processed = sentiment_analysis(deduped)
            
            stored_count = 0
            for x in processed:
                try:
                    pub_date = datetime.strptime(x['date'], "%m/%d/%Y, %I:%M %p, +0000 UTC")
                except ValueError:
                    continue
                    
                article = NewsArticle(
                    title=x['title'], date=pub_date, vader_compound=x['vader_compound'],
                    vader_sentiment=x['vader_sentiment'], textblob_sentiment=x['textblob_sentiment'],
                    textblob_polarity=x['textblob_polarity'], combined_sentiment=x['combined_sentiment']
                )
                db.add(article)
                db.commit()
                stored_count += 1
        return stored_count
    except Exception as e:
        logger.error(f'Error storing data: {e}')
        return 0

async def fetch_and_store_training_data():
    try:
        with SessionLocal() as db:
            today = datetime.now().date()
            articles = db.query(NewsArticle).filter(func.date(NewsArticle.date) == today).all()
            if not articles: return False
            
            avg_vader = sum(a.vader_compound for a in articles) / len(articles)
            avg_textblob = sum(a.textblob_polarity for a in articles) / len(articles)
            avg_combined = sum(a.combined_sentiment for a in articles) / len(articles)
            
            btc_data = yf.Ticker('BTC-USD').history(period='2d')
            today_open, today_high, today_low, today_close = btc_data['Open'].iloc[-1], btc_data['High'].iloc[-1], btc_data['Low'].iloc[-1], btc_data['Close'].iloc[-1]
            
            record = db.query(TrainingData).filter(func.date(TrainingData.date) == today).first()
            if not record:
                record = TrainingData(
                    date=datetime.now(), vader_score=avg_vader, textblob_score=avg_textblob,
                    combined_sentiment=avg_combined, sentiment_momentum=0,
                    btc_open=today_open, btc_high=today_high, btc_low=today_low, btc_price=today_close,
                    btc_volume=btc_data['Volume'].iloc[-1], price_volatility=btc_data['Close'].std(), total_articles=len(articles)
                )
                db.add(record)
            else:
                record.vader_score, record.textblob_score, record.combined_sentiment = avg_vader, avg_textblob, avg_combined
                record.btc_open, record.btc_high, record.btc_low, record.btc_price = today_open, today_high, today_low, today_close
                record.btc_volume, record.total_articles = btc_data['Volume'].iloc[-1], len(articles)
            db.commit()
            return True
    except Exception as e:
        logger.error(f'Error in daily summary: {e}')
        return False

async def main():
    await fetch_and_store_data()
    await fetch_and_store_training_data()