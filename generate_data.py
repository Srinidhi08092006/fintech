import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def analyze_sentiment_raw(category, description):
    # Rule-based sentiment engine
    description = str(description).lower()
    
    happy_keywords = ['gift', 'movie', 'hobby', 'decor', 'gym', 'friend', 'snack', 'restaurant', 'coffee']
    sad_keywords = ['bill', 'tax', 'fine', 'medical', 'rent', 'insurance', 'water', 'electricity']
    
    if any(k in description for k in happy_keywords):
        return 'Happy 😊'
    if any(k in description for k in sad_keywords):
        return 'Sad 😔'
    
    # Category defaults
    if category in ['Shopping', 'Others']:
        return 'Happy 😊'
    if category in ['Bills']:
        return 'Sad 😔'
    
    return 'Neutral 😐'

def generate_sample_data(filename="expenses.csv"):
    categories = ['Food', 'Transport', 'Shopping', 'Bills', 'Others']
    descriptions = {
        'Food': ['Grocery shopping', 'Dinner at restaurant', 'Lunch at office', 'Coffee break', 'Snacks'],
        'Transport': ['Uber ride', 'Gas refill', 'Bus ticket', 'Parking fee', 'Train pass'],
        'Shopping': ['Amazon purchase', 'New clothes', 'Home decor', 'Electronics', 'Hobby supplies'],
        'Bills': ['Electricity bill', 'Water bill', 'Internet subscription', 'Rent', 'Insurance'],
        'Others': ['Gym membership', 'Movie ticket', 'Gift for friend', 'Medical checkup', 'Pet supplies']
    }
    
    data = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=180)
    
    for i in range(200):
        date = start_date + timedelta(days=random.randint(0, 180))
        category = random.choice(categories)
        amount = round(random.uniform(5, 500), 2)
        if category == 'Bills' and 'Rent' in descriptions['Bills']:
            amount = round(random.uniform(500, 1500), 2)
            
        description = random.choice(descriptions[category])
        sentiment = analyze_sentiment_raw(category, description)
        
        data.append({
            'Date': date.strftime('%Y-%m-%d'),
            'Category': category,
            'Amount': amount,
            'Description': description,
            'Sentiment': sentiment
        })
    
    df = pd.DataFrame(data)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(by='Date')
    df.to_csv(filename, index=False)
    print(f"Generated {len(df)} sample entries with Sentiment in {filename}")

if __name__ == "__main__":
    generate_sample_data()
