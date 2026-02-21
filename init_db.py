from src.database import Base, engine
from src.models import NewsArticle, TrainingData

# Create all tables defined in models.py
Base.metadata.create_all(bind=engine)
print("Database tables created successfully.")