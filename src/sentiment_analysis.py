from serpapi import GoogleSearch
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from config.settings import SERPAPI_KEY

def get_data(parameters):
    # Override with our config key
    parameters['api_key'] = SERPAPI_KEY
    search = GoogleSearch(parameters)
    return search.get_dict()

def data_to_dict(data):
    stories = []
    for story in data.get('news_results', []):
        if 'date' in story:
            stories.append({'title': story['title'], 'date': str(story['date'])})
    stories = sorted(stories, key=lambda x: x['date'])
    stories.reverse()
    return stories

def sentiment_analysis(data):
    SIA = SentimentIntensityAnalyzer()    
    for x in data:
        sentimentTextBlob = TextBlob(x['title'])
        sentimentVader = SIA.polarity_scores(x['title'])
        textblob_dict = {
            'polarity': sentimentTextBlob.sentiment.polarity,
            'subjectivity': sentimentTextBlob.sentiment.subjectivity
        }
        x['vader_sentiment'] = str(sentimentVader)
        x['vader_compound'] = sentimentVader['compound']
        x['textblob_sentiment'] = str(textblob_dict)
        x['textblob_polarity'] = textblob_dict['polarity']
        x['combined_sentiment'] = (0.7 * float(sentimentVader['compound'])) + (0.3 * float(textblob_dict['polarity']))
    return data