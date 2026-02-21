from fastapi import FastAPI, Request, Header
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from datetime import timedelta
from src.database import SessionLocal
from sqlalchemy import func
from datetime import datetime
from fastapi.responses import JSONResponse
from verification_service import generate_verification_report
from src.fetch_data import fetch_and_store_data
from src.models import NewsArticle, TrainingData
from config.settings import TEMPLATE_DIR
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

app = FastAPI()
templates = Jinja2Templates(directory=TEMPLATE_DIR)

@app.get('/dashboard', response_class=HTMLResponse)
async def dashboard(request: Request, cache_control: str = Header(default="max-age=3600")):
    with SessionLocal() as db:
        articles = db.query(NewsArticle).order_by(NewsArticle.date.desc()).limit(100).all()
        training = db.query(TrainingData).order_by(TrainingData.date.asc()).all()
    
    if not training:
        return templates.TemplateResponse("index.html", {"request": request, "error": "No data available."})

    data = [{
        'date': t.date, 'open': t.btc_open, 'high': t.btc_high, 'low': t.btc_low, 'close': t.btc_price,
        'sentiment': t.combined_sentiment, 'pred_open': t.predicted_open, 'pred_high': t.predicted_high,
        'pred_low': t.predicted_low, 'pred_close': t.predicted_close, 'pred_move': t.predicted_percent_move
    } for t in training]
    df = pd.DataFrame(data)

    graph_candle = create_candle_predictor(df)
    graph_overlay = create_price_sentiment_overlay(df)
    graph_macro_price = create_macro_price(df)
    graph_macro_sent = create_macro_sentiment(df)
    
    latest = df.iloc[-1]
    pred_text = "Pending ML Run..."
    if pd.notna(latest['pred_move']):
        direction = "Bullish ↑" if latest['pred_move'] > 0 else "Bearish ↓"
        pred_text = f"Tomorrow's Prediction: {direction} ({latest['pred_move']:.2f}%) | Target Close: £{latest['pred_close']:,.2f}"

    response = templates.TemplateResponse('index.html', {
        'request': request, 'graph_candle': graph_candle, 'graph_overlay': graph_overlay,
        'graph_macro_price': graph_macro_price, 'graph_macro_sent': graph_macro_sent,
        'pred_text': pred_text, 'training_data': reversed(training[-10:]), 'articles': articles
    })
    response.headers["Cache-Control"] = cache_control
    return response

def create_candle_predictor(df):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df['date'], open=df['open'], high=df['high'], low=df['low'], close=df['close'],
        name='Actual Price', increasing_line_color='#26a69a', decreasing_line_color='#ef5350'
    ))
    latest = df.iloc[-1]
    if pd.notna(latest['pred_close']):
        tomorrow = latest['date'] + timedelta(days=1)
        fig.add_trace(go.Candlestick(
            x=[tomorrow], open=[latest['pred_open']], high=[latest['pred_high']],
            low=[latest['pred_low']], close=[latest['pred_close']], name='ML Prediction',
            increasing_line_color='#9D40C5', decreasing_line_color='#9D40C5',
            increasing_fillcolor='rgba(157, 64, 197, 0.5)', decreasing_fillcolor='rgba(157, 64, 197, 0.5)'
        ))
    fig.update_layout(title='<b>Daily Candlesticks & ML Target</b>', xaxis_rangeslider_visible=False, margin=dict(t=40, l=20, r=20, b=20), height=400, plot_bgcolor='white', paper_bgcolor='white')
    return fig.to_html(full_html=False)

def create_price_sentiment_overlay(df):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df['date'], y=df['close'], name="BTC Price", line=dict(color='#4285F4', width=2)), secondary_y=False)
    fig.add_trace(go.Scatter(x=df['date'], y=df['sentiment'], name="Sentiment", line=dict(color='#34A853', width=2, dash='dot')), secondary_y=True)
    fig.update_layout(title='<b>Price & Sentiment Divergence</b>', margin=dict(t=40, l=20, r=20, b=20), height=400, plot_bgcolor='white', paper_bgcolor='white', hovermode="x unified")
    fig.update_yaxes(title_text="Price (£)", secondary_y=False, gridcolor='#f0f0f0')
    fig.update_yaxes(title_text="Sentiment Score", secondary_y=True, showgrid=False)
    return fig.to_html(full_html=False)

def create_macro_price(df):
    fig = px.area(df, x='date', y='close', title='<b>Macro Price Trend</b>', color_discrete_sequence=['rgba(66, 133, 244, 0.3)'])
    fig.update_traces(line=dict(color='#4285F4', width=2))
    fig.update_layout(margin=dict(t=40, l=20, r=20, b=20), height=300, plot_bgcolor='white', paper_bgcolor='white')
    return fig.to_html(full_html=False)

def create_macro_sentiment(df):
    df['color'] = df['sentiment'].apply(lambda x: '#34A853' if x > 0 else '#EA4335')
    fig = go.Figure(data=[go.Bar(x=df['date'], y=df['sentiment'], marker_color=df['color'], name='Sentiment')])
    fig.update_layout(title='<b>Daily Sentiment Momentum</b>', margin=dict(t=40, l=20, r=20, b=20), height=300, plot_bgcolor='white', paper_bgcolor='white')
    fig.add_hline(y=0, line_dash="dash", line_color="black", line_width=1)
    return fig.to_html(full_html=False)

@app.get('/verify-prediction')
async def verify_prediction(request: Request):
    with SessionLocal() as db:
        latest_training = db.query(TrainingData).order_by(TrainingData.date.desc()).first()
        todays_articles = db.query(NewsArticle).order_by(NewsArticle.date.desc()).limit(15).all()

    if not latest_training:
        return JSONResponse({"error": "No data."})

    # Get the raw text from the Oracle service
    report_text = generate_verification_report(latest_training, todays_articles)
    
    # We will now render a specific professional template
    return templates.TemplateResponse("verification_report.html", {
        "request": request,
        "report_content": report_text,
        "data": latest_training,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    })
# from fastapi import FastAPI, Request, Header
# from fastapi.templating import Jinja2Templates
# from fastapi.responses import HTMLResponse
# from sqlalchemy import func
# from datetime import datetime, timedelta
# from database import SessionLocal
# from models import NewsArticle, TrainingData
# import plotly.express as px
# import pandas as pd
# import yfinance as yf


# CHART_CONFIG = {
#     "width": 1100,
#     "height": 650,
#     "font_family": "Arial",
#     "title_font_size": 20,
#     "axis_title_font_size": 14,
#     "axis_tick_font_size": 12,
#     "legend_font_size": 12,
#     "hover_font_size": 12,
#     "colors": {
#         "vader": "#4285F4",
#         "textblob": "#EA4335",
#         "combined": "#34A853",
#         "trend_line": "#9D40C5",
#         "neutral_line": "#5F6368",
#         "background": "white",
#         "grid": "rgba(0,0,0,0.05)"
#     },
#     "range_selector": {
#         "buttons": [
#             {"count": 7, "label": "1w", "step": "day", "stepmode": "backward"},
#             {"count": 1, "label": "1m", "step": "month", "stepmode": "backward"},
#             {"count": 3, "label": "3m", "step": "month", "stepmode": "backward"},
#             {"step": "all", "label": "Full Range"}
#         ],
#         "font_size": 11,
#         "bgcolor": "rgba(255,255,255,0.8)",
#         "bordercolor": "rgba(0,0,0,0.1)"
#     }
# }

# app = FastAPI()
# templates = Jinja2Templates(directory='templates')


# @app.get('/dashboard', response_class=HTMLResponse)
# async def combined_graph(request: Request, cache_control: str = Header(default="max-age=3600")):
#     with SessionLocal() as db:
#         articles = db.query(NewsArticle).order_by(NewsArticle.date.asc()).all()
#         training = db.query(TrainingData).order_by(TrainingData.date.asc()).all()
#         min_date = db.query(func.min(NewsArticle.date)).scalar()
#         max_date = db.query(func.max(NewsArticle.date)).scalar()
    
#     if not articles: return templates.TemplateResponse("graph.html", {"request": request, "sentiment_graph": "<p>No sentiment data available</p>",})
    
#     start_date = min_date.strftime('%Y-%m-%d')
#     end_date = (max_date + timedelta(days=1)).strftime('%Y-%m-%d')  
#     btc_data = yf.Ticker('BTC-GBP').history(start=start_date, end=end_date, interval='1h')        
#     df_btc = pd.DataFrame({'date': btc_data.index, 'btc_price': btc_data['Close']})
    
#     btc_graph = create_btc_graph(df_btc)
#     sentiment_graph = create_sentiment_graph(articles)
    
#     response = templates.TemplateResponse('index.html',{'request': request,'sentiment_graph': sentiment_graph,'btc_graph': btc_graph,'training_data': training,'articles': articles})
#     response.headers["Cache-Control"] = cache_control
#     return response

# def create_sentiment_graph(articles):
#     dates = [article.date for article in articles]
#     vader_compound = [article.vader_compound for article in articles]
#     textblob_polarity = [article.textblob_polarity for article in articles]
#     combined_sentiment = [article.combined_sentiment for article in articles]
#     df = pd.DataFrame({
#         'date': pd.to_datetime(dates),
#         'vader_compound': vader_compound,
#         'textblob_polarity': textblob_polarity,
#         'combined_sentiment': combined_sentiment
#     }).sort_values(by='date')
#     window_size = 3
#     df['smoothed_avg'] = df['combined_sentiment'].rolling(
#         window=window_size,
#         min_periods=1,
#         center=True
#     ).mean()
#     fig = px.line(
#         df,
#         x='date',
#         y=['vader_compound', 'textblob_polarity', 'combined_sentiment'],
#         labels={'date': 'Date', 'value': 'Sentiment Score'},
#         title='<b>Bitcoin News Sentiment</b>',
#     )
#     line_styles = {
#         'vader_compound': {'color': '#4285F4', 'width': 2.2, 'dash': 'solid'},
#         'textblob_polarity': {'color': '#EA4335', 'width': 2.2, 'dash': 'solid'},
#         'combined_sentiment': {'color': '#34A853', 'width': 3, 'dash': 'solid'}
#     }
#     for trace in fig.data:
#         if trace.name in line_styles:
#             trace.update(line=line_styles[trace.name])
#     fig.add_scatter(
#         x=df['date'],
#         y=df['smoothed_avg'],
#         mode='lines',
#         name=f'Trend Line ({window_size}-day)',
#         line=dict(color='#9D40C5', width=3.5, dash='dot')
#     )
#     sentiment_regions = [
#         {'range': (-1, -0.5), 'color': 'rgba(234, 67, 53, 0.15)', 'label': 'Negative'},
#         {'range': (-0.5, -0.1), 'color': 'rgba(234, 67, 53, 0.08)', 'label': 'Slightly Negative'},
#         {'range': (-0.1, 0.1), 'color': 'rgba(189, 189, 189, 0.1)', 'label': 'Neutral'},
#         {'range': (0.1, 0.5), 'color': 'rgba(52, 168, 83, 0.08)', 'label': 'Slightly Positive'},
#         {'range': (0.5, 1), 'color': 'rgba(52, 168, 83, 0.15)', 'label': 'Positive'}
#     ]
#     for region in sentiment_regions:
#         fig.add_shape(
#             type="rect",
#             x0=df['date'].min(),
#             x1=df['date'].max(),
#             y0=region['range'][0],
#             y1=region['range'][1],
#             fillcolor=region['color'],
#             layer="below",
#             line_width=0
#         )
#     fig.add_hline(
#         y=0,
#         line_dash='dash',
#         line_color='#5F6368',
#         line_width=2,
#         annotation_text="Neutral Baseline",
#         annotation_position="bottom right",
#         annotation_font=dict(size=12)
#     )
#     df['change'] = df['combined_sentiment'].diff()
#     change_threshold = 0.25
#     significant_changes = df[abs(df['change']) > change_threshold].nlargest(3, 'change')
#     for _, row in significant_changes.iterrows():
#         direction = "↑" if row['change'] > 0 else "↓"
#         fig.add_annotation(
#             x=row['date'],
#             y=row['combined_sentiment'],
#             text=f"{direction} {abs(row['change']):.2f}",
#             showarrow=True,
#             arrowhead=2,
#             ax=0,
#             ay=-40 if row['change'] > 0 else 40,
#             bgcolor="white",
#             bordercolor="#5F6368",
#             borderwidth=1,
#             font=dict(size=12, color='#5F6368')
#         )
#     fig.update_layout(
#         autosize=True,
#         plot_bgcolor='white',
#         paper_bgcolor='white',
#         font=dict(family="Arial", size=13, color="#202124"),
#         title={
#             'text': "<b>News Sentiment Analysis</b>",
#             'y':0.96,
#             'x':0.5,
#             'xanchor': 'center',
#             'yanchor': 'top',
#             'font': dict(size=20, color='#202124')
#         },
#         xaxis=dict(
#             title="<b>Date</b>",
#             title_font=dict(size=14),
#             gridcolor='rgba(0,0,0,0.05)',
#             showgrid=True,
#             rangeslider=dict(visible=True, thickness=0.08),
#             rangeselector=dict(
#                 buttons=list([
#                     dict(count=7, label="1w", step="day", stepmode="backward"),
#                     dict(count=1, label="1m", step="month", stepmode="backward"),
#                     dict(count=3, label="3m", step="month", stepmode="backward"),
#                     dict(step="all", label="Full Range")
#                 ]),
#                 font=dict(size=11),
#                 bgcolor='rgba(255,255,255,0.8)',
#                 bordercolor='rgba(0,0,0,0.1)',
#                 borderwidth=1
#             )
#         ),
#         yaxis=dict(
#             title="<b>Sentiment Score</b>",
#             title_font=dict(size=14),
#             gridcolor='rgba(0,0,0,0.05)',
#             zerolinecolor='#5F6368',
#             zerolinewidth=1.5,
#             range=[-1.05, 1.05],
#             tickvals=[-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1],
#             tickfont=dict(size=12)
#         ),
#         legend=dict(
#             orientation="h",
#             yanchor="bottom",
#             y=1.02,
#             xanchor="center",
#             x=0.5,
#             bgcolor='rgba(255,255,255,0.8)',
#             bordercolor='rgba(0,0,0,0.1)',
#             borderwidth=1,
#             font=dict(size=12),
#             itemwidth=30
#         ),
#         margin=dict(l=50, r=50, t=90, b=60),
#         hovermode="x unified",
#         hoverlabel=dict(
#             bgcolor="white",
#             font_size=12,
#             font_family="Arial",
#             bordercolor="#5F6368"
#         )
#     )

#     fig.update_traces(hovertemplate="<b>%{x|%b %d, %Y}</b><br>Sentiment: %{y:.3f}<extra>%{fullData.name}</extra>")
#     return fig.to_html(full_html=False)
# def create_btc_graph(df_btc):
#     fig = px.line(
#         df_btc,
#         x='date',
#         y='btc_price',
#         labels={'date': 'Date', 'btc_price': 'Bitcoin Price (GBP)'},
#         title='<b>Bitcoin Price History</b>'
#     )

#     fig.update_layout(
#         plot_bgcolor='white',
#         paper_bgcolor='white',
#         font=dict(family="Arial", size=13),
#         title={'text': "<b>Bitcoin Price History</b>", 'y': 0.96, 'x': 0.5, 'xanchor': 'center', 'yanchor': 'top'},
#         xaxis=dict(title="<b>Date</b>", gridcolor='rgba(0,0,0,0.05)', showgrid=True),
#         yaxis=dict(title="<b>Price (GBP)</b>", gridcolor='rgba(0,0,0,0.05)', tickformat=",.0f"),
#         hovermode="x unified",
#     )
    
#     fig.update_layout(
#         xaxis=dict(
#             title="<b>Date</b>",
#             title_font=dict(size=14),
#             gridcolor='rgba(0,0,0,0.05)',
#             showgrid=True,
#             rangeslider=dict(visible=True, thickness=0.08),
#             rangeselector=dict(
#                 buttons=list([
#                     dict(count=7, label="1w", step="day", stepmode="backward"),
#                     dict(count=1, label="1m", step="month", stepmode="backward"),
#                     dict(count=3, label="3m", step="month", stepmode="backward"),
#                     dict(step="all", label="Full Range")
#                 ]),
#                 font=dict(size=11),
#                 bgcolor='rgba(255,255,255,0.8)',
#                 bordercolor='rgba(0,0,0,0.1)',
#                 borderwidth=1
#             )
#         ),
#     )

#     fig.update_traces(
#         line=dict(color='#4285F4', width=2.5),
#         hovertemplate="<b>%{x|%b %d, %Y}</b><br>Price: £%{y:,.2f}<extra></extra>"
#     )

#     return fig.to_html(full_html=False)