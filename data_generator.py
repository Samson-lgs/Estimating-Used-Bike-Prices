"""
Used Bike Price Dataset Generator
This module creates a realistic synthetic dataset for used bike price prediction.
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_bike_dataset(n_samples=5000):
    """
    Generate a synthetic dataset of used bike listings with realistic features.
    
    Parameters:
    n_samples (int): Number of bike listings to generate
    
    Returns:
    pd.DataFrame: Generated dataset
    """
    
    # Define Indian bike brands and their typical price ranges (in INR)
    brands = {
        'Hero MotoCorp': {'base_price': 80000, 'premium': 0.8},
        'Honda': {'base_price': 90000, 'premium': 1.0},
        'Bajaj': {'base_price': 85000, 'premium': 0.9},
        'TVS': {'base_price': 75000, 'premium': 0.7},
        'Yamaha': {'base_price': 95000, 'premium': 1.1},
        'Royal Enfield': {'base_price': 180000, 'premium': 1.8},
        'KTM': {'base_price': 150000, 'premium': 1.5},
        'Suzuki': {'base_price': 100000, 'premium': 1.0},
        'Kawasaki': {'base_price': 200000, 'premium': 2.0},
        'Harley-Davidson': {'base_price': 800000, 'premium': 4.0}
    }
    
    # Define bike categories popular in India and engine sizes
    categories = {
        'Commuter': {'engine_range': (100, 160), 'price_multiplier': 0.8},
        'Sport': {'engine_range': (150, 400), 'price_multiplier': 1.3},
        'Cruiser': {'engine_range': (350, 800), 'price_multiplier': 1.5},
        'Adventure': {'engine_range': (200, 500), 'price_multiplier': 1.4},
        'Naked': {'engine_range': (150, 400), 'price_multiplier': 1.2},
        'Scooter': {'engine_range': (100, 160), 'price_multiplier': 0.9},
        'Electric': {'engine_range': (50, 100), 'price_multiplier': 1.1}
    }
    
    # Generate data
    data = []
    
    for _ in range(n_samples):
        # Select brand and category
        brand = random.choice(list(brands.keys()))
        category = random.choice(list(categories.keys()))
        
        # Generate year (2010-2024)
        year = random.randint(2010, 2024)
        age = 2024 - year
        
        # Generate engine size based on category
        engine_min, engine_max = categories[category]['engine_range']
        engine_size = random.randint(engine_min, engine_max)
        
        # Generate mileage (more realistic distribution)
        if age <= 2:
            mileage = np.random.exponential(3000) + np.random.normal(2000, 1000)
        elif age <= 5:
            mileage = np.random.exponential(8000) + np.random.normal(5000, 2000)
        else:
            mileage = np.random.exponential(15000) + np.random.normal(10000, 5000)
        
        mileage = max(0, int(mileage))
        
        # Generate condition (1-10 scale)
        # Newer bikes tend to be in better condition
        condition_base = 10 - (age * 0.8) + np.random.normal(0, 1.5)
        condition = max(1, min(10, round(condition_base)))
        
        # Generate features
        has_abs = random.choice([True, False]) if year >= 2015 else random.choice([True, False]) if random.random() < 0.3 else False
        fuel_injection = random.choice([True, False]) if year >= 2012 else random.choice([True, False]) if random.random() < 0.4 else False
        digital_display = random.choice([True, False]) if year >= 2018 else random.choice([True, False]) if random.random() < 0.2 else False
        led_lights = random.choice([True, False]) if year >= 2020 else random.choice([True, False]) if random.random() < 0.1 else False
        
        # Generate location (affects price due to market differences)
        location = random.choice(['Maharashtra', 'Karnataka', 'Tamil Nadu', 'Delhi', 'Gujarat', 
                                'Uttar Pradesh', 'West Bengal', 'Rajasthan', 'Madhya Pradesh', 'Punjab',
                                'Haryana', 'Kerala', 'Andhra Pradesh', 'Telangana', 'Bihar'])
        
        # Calculate base price
        base_price = brands[brand]['base_price']
        category_multiplier = categories[category]['price_multiplier']
        brand_premium = brands[brand]['premium']
        
        # Price calculation with various factors
        price = base_price * brand_premium * category_multiplier
        
        # Engine size effect (larger engines generally more expensive)
        price *= (1 + (engine_size - 500) / 2000)
        
        # Age depreciation (non-linear)
        depreciation = 0.85 ** age
        price *= depreciation
        
        # Mileage effect (non-linear)
        mileage_factor = 1 - (mileage / 100000) * 0.4
        price *= max(0.3, mileage_factor)
        
        # Condition effect
        price *= (condition / 10) ** 1.5
        
        # Feature premiums
        if has_abs:
            price *= 1.05
        if fuel_injection:
            price *= 1.08
        if digital_display:
            price *= 1.03
        if led_lights:
            price *= 1.02
        
        # Location effect (some markets are more expensive)
        location_multipliers = {
            'Maharashtra': 1.15, 'Karnataka': 1.12, 'Tamil Nadu': 1.05,
            'Delhi': 1.18, 'Gujarat': 1.03, 'Uttar Pradesh': 0.95,
            'West Bengal': 0.98, 'Rajasthan': 0.97, 'Madhya Pradesh': 0.93, 
            'Punjab': 1.02, 'Haryana': 1.08, 'Kerala': 1.00,
            'Andhra Pradesh': 0.96, 'Telangana': 1.01, 'Bihar': 0.90
        }
        price *= location_multipliers[location]
        
        # Add some random variation
        price *= np.random.normal(1.0, 0.1)
        
        # Ensure minimum price for Indian market
        price = max(30000, round(price))
        
        # Create model name for Indian brands
        models = {
            'Hero MotoCorp': ['Splendor Plus', 'HF Deluxe', 'Passion Pro', 'Glamour', 'Xtreme', 'Xpulse'],
            'Honda': ['Activa', 'CB Shine', 'Unicorn', 'Hornet', 'CBR', 'X-Blade'],
            'Bajaj': ['Pulsar', 'Platina', 'Avenger', 'Dominar', 'CT', 'Chetak'],
            'TVS': ['Apache', 'Jupiter', 'Star City', 'Radeon', 'Sport', 'Ntorq'],
            'Royal Enfield': ['Classic', 'Bullet', 'Himalayan', 'Interceptor', 'Continental'],
            'Yamaha': ['FZ', 'R15', 'MT', 'Ray ZR', 'Fascino', 'Aerox'],
            'KTM': ['Duke', 'RC', 'Adventure', 'Super Duke', 'SMC'],
            'Suzuki': ['Access', 'Gixxer', 'Burgman', 'Intruder', 'Hayabusa'],
            'Mahindra': ['Mojo', 'Centuro', 'Gusto', 'Duro', 'Rodeo'],
            'Kawasaki': ['Ninja', 'Z', 'Versys', 'Vulcan', 'KLR'],
            'Harley-Davidson': ['Street', 'Iron', 'Forty-Eight', 'Road King', 'LiveWire'],
            'BMW': ['G', 'R', 'S', 'F', 'K'],
            'Ducati': ['Panigale', 'Monster', 'Multistrada', 'Scrambler', 'Diavel'],
            'Triumph': ['Street', 'Speed', 'Tiger', 'Bonneville', 'Rocket']
        }
        
        model_base = random.choice(models[brand])
        model = f"{model_base} {engine_size}"
        
        data.append({
            'brand': brand,
            'model': model,
            'year': year,
            'engine_size': engine_size,
            'category': category,
            'mileage': mileage,
            'condition': condition,
            'has_abs': has_abs,
            'fuel_injection': fuel_injection,
            'digital_display': digital_display,
            'led_lights': led_lights,
            'location': location,
            'price': price
        })
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    # Generate dataset
    print("Generating used bike dataset...")
    df = generate_bike_dataset(5000)
    
    # Save to CSV
    df.to_csv('used_bikes_dataset.csv', index=False)
    print(f"Dataset saved as 'used_bikes_dataset.csv'")
    print(f"Dataset shape: {df.shape}")
    print("\nDataset preview:")
    print(df.head())
    print("\nDataset info:")
    print(df.info())
    print("\nPrice statistics:")
    print(df['price'].describe())
