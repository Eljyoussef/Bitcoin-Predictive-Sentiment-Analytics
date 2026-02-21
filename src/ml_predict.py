import pandas as pd
import numpy as np
import logging
from src.database import SessionLocal
from src.models import TrainingData
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def generate_predictions():
    with SessionLocal() as db:
        records = db.query(TrainingData).order_by(TrainingData.date.asc()).all()
        
        if len(records) < 5:
            logging.warning("Need at least 5 days of data to train.")
            return False

        data = [{
            'id': r.id, 'sentiment': r.combined_sentiment, 'open': r.btc_open,
            'high': r.btc_high, 'low': r.btc_low, 'close': r.btc_price,
            'volume': r.btc_volume, 'volatility': r.price_volatility
        } for r in records]
        df = pd.DataFrame(data)

        # 1. QUANTITATIVE FEATURE ENGINEERING (Stationary Data)
        # Never feed absolute prices to a tree model. Feed returns and ratios.
        df['daily_return'] = df['close'].pct_change()
        df['high_ratio'] = (df['high'] - df['open']) / df['open']
        df['low_ratio'] = (df['low'] - df['open']) / df['open']
        df['vol_change'] = df['volume'].pct_change()
        
        # Lag features (What happened yesterday influences tomorrow)
        df['sentiment_lag1'] = df['sentiment'].shift(1)
        df['return_lag1'] = df['daily_return'].shift(1)

        # 2. THE TARGETS (Predict the % change for tomorrow, not the price)
        df['Target_Return'] = df['daily_return'].shift(-1)
        df['Target_High_Ratio'] = df['high_ratio'].shift(-1)
        df['Target_Low_Ratio'] = df['low_ratio'].shift(-1)
        
        # Isolate today's row for the live prediction before dropping NaNs
        live_row = df.iloc[[-1]].copy() 
        train_df = df.dropna()
        
        if len(train_df) < 5:
            logging.info("Not enough clean data after calculating lags/returns.")
            return False
            
        features = ['sentiment', 'sentiment_lag1', 'daily_return', 'return_lag1', 'high_ratio', 'low_ratio', 'vol_change']
        targets = ['Target_Return', 'Target_High_Ratio', 'Target_Low_Ratio']

        X_train = train_df[features]
        y_train = train_df[targets]
        X_live = live_row[features]

        # 3. SCALE AND TRAIN
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_live_scaled = scaler.transform(X_live)

        model = MultiOutputRegressor(RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42))
        model.fit(X_train_scaled, y_train)

        # 4. PREDICT & CONVERT BACK TO ABSOLUTE PRICES
        preds = model.predict(X_live_scaled)[0] 
        pred_return, pred_high_ratio, pred_low_ratio = preds
        
        current_close = live_row['close'].values[0]
        
        # Mathematically reconstruct tomorrow's OHLC based on the predicted % moves
        pred_open = current_close # Tomorrow's open is roughly today's close
        pred_close = current_close * (1 + pred_return)
        pred_high = pred_open * (1 + pred_high_ratio)
        pred_low = pred_open * (1 + pred_low_ratio)
        percent_move = pred_return * 100

        # 5. SAVE TO DB
        latest_id = int(live_row['id'].values[0])
        latest_record = db.query(TrainingData).filter(TrainingData.id == latest_id).first()
        
        latest_record.predicted_open = pred_open
        latest_record.predicted_high = pred_high
        latest_record.predicted_low = pred_low
        latest_record.predicted_close = pred_close
        latest_record.predicted_percent_move = percent_move
        
        db.commit()
        logging.info(f"Quant Model Updated. Expected move: {percent_move:.2f}% | Target: £{pred_close:.2f}")
        return True