import logging
from google import genai
from google.genai import types
from config.settings import GEMINI_API_KEY

logger = logging.getLogger(__name__)

# Initialize the new official client
client = genai.Client(api_key=GEMINI_API_KEY)

def generate_verification_report(prediction_data, articles):
    # Format the articles
    articles_text = "\n".join([
        f"- TITLE: {a.title} | VADER SCORE: {a.vader_compound} | TEXTBLOB: {a.textblob_polarity}" 
        for a in articles[:15]
    ])

    direction = "BULLISH" if prediction_data.predicted_percent_move > 0 else "BEARISH"
    
    system_prompt = "You are an elite quantitative analyst AI evaluating a peer AI's Random Forest regression model predicting Bitcoin returns."

    user_prompt = f"""
SYSTEM STATE: 
Today's BTC Close: £{prediction_data.btc_price:.2f}
Target Close: £{prediction_data.predicted_close:.2f}
Predicted Move: {prediction_data.predicted_percent_move:.2f}% ({direction})

LATEST INGESTED ARTICLES & SENTIMENT SCORES:
{articles_text}

TASK REQUIREMENTS:
Provide a structured verification report with the following exact sections:
1. ARTICLE-BY-ARTICLE ANALYSIS: Briefly evaluate the market implication of each provided headline. Do you agree with the NLP sentiment score assigned to it?
2. AGGREGATE SENTIMENT IMPACT: What is your assessment of the combined market weight of these specific articles? Does it align with my model's {direction} prediction?
3. INDEPENDENT VERIFICATION & PREDICTION: Ignoring the articles provided, using your broader macro-economic logic and training data, what is your independent conclusion on Bitcoin's short-term trajectory, and what is your predicted percentage move?
"""

    try:
        # Use the latest gemini-2.5-flash model with the new config syntax
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.3, # Low temperature for more analytical/quantitative responses
            )
        )
        return response.text
        
    except Exception as e:
        logger.error(f"Oracle API Error: {e}")
        return f"Error contacting verification oracle: {str(e)}"
#
#  import requests
# import json
# import logging
# from config.settings import DEEPSEEK_API_KEY

# logger = logging.getLogger(__name__)

# def generate_verification_report(prediction_data, articles):
#     url = "https://api.deepseek.com/chat/completions"
    
#     # Format the articles for the prompt
#     articles_text = "\n".join([
#         f"- TITLE: {a.title} | VADER SCORE: {a.vader_compound} | TEXTBLOB: {a.textblob_polarity}" 
#         for a in articles[:15] # Send top 15 to avoid token limits
#     ])

#     direction = "BULLISH" if prediction_data.predicted_percent_move > 0 else "BEARISH"
    
#     # The Machine-to-Machine Quant Prompt
#     system_prompt = """You are an elite quantitative analyst AI. You are evaluating a peer AI's Random Forest regression model.
# This model predicts daily Bitcoin returns using stationary OHLC data, rolling volume volatility, and NLP sentiment scores (VADER/TextBlob)."""

#     user_prompt = f"""
# SYSTEM STATE: 
# Today's BTC Close: £{prediction_data.btc_price:.2f}
# Target Close: £{prediction_data.predicted_close:.2f}
# Predicted Move: {prediction_data.predicted_percent_move:.2f}% ({direction})

# LATEST INGESTED ARTICLES & SENTIMENT SCORES:
# {articles_text}

# TASK REQUIREMENTS:
# Provide a structured verification report with the following exact sections:
# 1. ARTICLE-BY-ARTICLE ANALYSIS: Briefly evaluate the market implication of each provided headline. Do you agree with the NLP sentiment score assigned to it?
# 2. AGGREGATE SENTIMENT IMPACT: What is your assessment of the combined market weight of these specific articles? Does it align with my model's {direction} prediction?
# 3. INDEPENDENT VERIFICATION & PREDICTION: Ignoring the articles provided, using your broader macro-economic logic and training data, what is your independent conclusion on Bitcoin's short-term trajectory, and what is your predicted percentage move?
# """

#     headers = {
#         "Content-Type": "application/json",
#         "Authorization": f"Bearer {DEEPSEEK_API_KEY}"
#     }

#     payload = {
#         "model": "deepseek-chat",
#         "messages": [
#             {"role": "system", "content": system_prompt},
#             {"role": "user", "content": user_prompt}
#         ],
#         "temperature": 0.3
#     }

#     try:
#         response = requests.post(url, headers=headers, data=json.dumps(payload))
#         response.raise_for_status()
#         result = response.json()
#         return result['choices'][0]['message']['content']
#     except Exception as e:
#         logger.error(f"DeepSeek API Error: {e}")
#         return f"Error contacting verification oracle: {str(e)}"


