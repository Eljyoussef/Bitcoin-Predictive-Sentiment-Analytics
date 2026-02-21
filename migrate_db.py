import sqlite3
import pandas as pd
import yfinance as yf
import logging
import os
from datetime import datetime
from src.ml_predict import generate_predictions
from config.settings import DATA_DIR, DB_PATH

old_db_path = os.path.join(DATA_DIR, 'old_news.db')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def run_migration():
    logging.info("Connecting to old_news.db to extract raw articles...")
    try:
        old_conn = sqlite3.connect(old_db_path)
        query = "SELECT title, date, vader_sentiment, vader_compound, textblob_sentiment, textblob_polarity, combined_sentiment FROM news_articles"
        df_articles = pd.read_sql_query(query, old_conn)
        old_conn.close()
        
        df_articles['date'] = pd.to_datetime(df_articles['date'])
        
        new_conn = sqlite3.connect(DB_PATH)
        
        try:
            df_articles.to_sql('news_articles', new_conn, if_exists='append', index=False)
        except Exception: pass

        df_articles['just_date'] = pd.to_datetime(df_articles['date'].dt.date)
        daily_stats = df_articles.groupby('just_date').agg(
            vader_score=('vader_compound', 'mean'), textblob_score=('textblob_polarity', 'mean'),
            combined_sentiment=('combined_sentiment', 'mean'), total_articles=('title', 'count')
        ).reset_index()

        min_date, max_date = daily_stats['just_date'].min(), daily_stats['just_date'].max() + pd.Timedelta(days=2)
        btc_data = yf.Ticker('BTC-USD').history(start=min_date.strftime('%Y-%m-%d'), end=max_date.strftime('%Y-%m-%d'))
        btc_data.index = btc_data.index.tz_localize(None).normalize()
        
        all_dates = pd.date_range(start=min_date, end=max_date)
        btc_data = btc_data.reindex(all_dates).ffill().bfill()
        
        records = []
        for _, row in daily_stats.iterrows():
            row_date = row['just_date']
            day_data = btc_data.loc[row_date]
            records.append((
                row_date.to_pydatetime(), float(row['vader_score']), float(row['textblob_score']),
                float(row['combined_sentiment']), float(row['combined_sentiment'] * 1.5), 
                float(day_data['Open']), float(day_data['High']), float(day_data['Low']), float(day_data['Close']), float(day_data['Volume']), float(day_data['Close'] * 0.02),
                None, None, None, None, None, int(row['total_articles'])
            ))

        cursor = new_conn.cursor()
        cursor.executemany("""
            INSERT INTO training_data (
                date, vader_score, textblob_score, combined_sentiment, sentiment_momentum,
                btc_open, btc_high, btc_low, btc_price, btc_volume, price_volatility,
                predicted_open, predicted_high, predicted_low, predicted_close, predicted_percent_move, total_articles
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, records)
        new_conn.commit()
        new_conn.close()
        
        generate_predictions()
    except Exception as e:
        logging.error(f"Migration failed: {e}")

if __name__ == "__main__":
    run_migration()