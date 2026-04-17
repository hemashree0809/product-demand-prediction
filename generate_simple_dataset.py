import pandas as pd
import numpy as np
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Generate simplified retail dataset
def generate_simple_dataset(num_records=5000):
    print(f"Generating {num_records} simplified retail records...")
    
    # Product names and categories
    products = [
        'Laptop', 'Phone', 'Tablet', 'Headphones', 'Speaker', 'Mouse', 'Keyboard', 'Monitor',
        'Camera', 'Smartwatch', 'Router', 'Printer', 'Scanner', 'Webcam', 'Microphone',
        'Charger', 'Cable', 'Case', 'Screen Protector', 'Battery', 'Memory Card', 'USB Drive',
        'External HDD', 'SSD', 'Cooling Pad', 'Stand', 'Hub', 'Adapter', 'Dock', 'Bag'
    ]
    
    categories = {
        'Electronics': ['Laptop', 'Phone', 'Tablet', 'Smartwatch'],
        'Accessories': ['Headphones', 'Speaker', 'Mouse', 'Keyboard', 'Camera', 'Webcam', 'Microphone'],
        'Components': ['Monitor', 'Router', 'Printer', 'Scanner', 'Charger', 'Cable', 'Case'],
        'Storage': ['Screen Protector', 'Battery', 'Memory Card', 'USB Drive', 'External HDD', 'SSD'],
        'Peripherals': ['Cooling Pad', 'Stand', 'Hub', 'Adapter', 'Dock', 'Bag']
    }
    
    data = []
    
    for i in range(num_records):
        # Random product selection
        product = random.choice(products)
        
        # Determine category based on product
        category = 'Electronics'  # default
        for cat, prod_list in categories.items():
            if product in prod_list:
                category = cat
                break
        
        # Price based on category and product type
        base_prices = {
            'Electronics': (200, 1500),
            'Accessories': (20, 300),
            'Components': (15, 500),
            'Storage': (10, 200),
            'Peripherals': (5, 100)
        }
        
        min_price, max_price = base_prices.get(category, (10, 100))
        price = round(random.uniform(min_price, max_price), 2)
        
        # Discount percentage (0-50%)
        discount = round(random.uniform(0, 50), 1)
        
        # Calculate quantity based on price and discount
        # Lower price + higher discount = higher quantity
        base_quantity = random.randint(10, 100)
        
        # Price effect (inverse relationship)
        price_effect = (max_price - price) / (max_price - min_price) * 30
        
        # Discount effect (direct relationship)
        discount_effect = discount * 0.8
        
        # Category effect (some categories sell more)
        category_multipliers = {
            'Electronics': 1.2,
            'Accessories': 1.5,
            'Components': 1.0,
            'Storage': 1.3,
            'Peripherals': 1.1
        }
        
        category_effect = category_multipliers.get(category, 1.0) * 10
        
        # Calculate final quantity
        quantity = int(base_quantity + price_effect + discount_effect + category_effect + random.uniform(-10, 10))
        quantity = max(1, min(quantity, 200))  # Clamp between 1 and 200
        
        data.append({
            'Product': product,
            'Category': category,
            'Price': price,
            'Discount': discount,
            'Quantity': quantity
        })
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    print(f"Generated dataset shape: {df.shape}")
    print(f"Products: {df['Product'].nunique()}")
    print(f"Categories: {df['Category'].nunique()}")
    print(f"Average quantity: {df['Quantity'].mean():.2f}")
    print(f"Quantity range: {df['Quantity'].min()} to {df['Quantity'].max()}")
    
    return df

# Generate and save the dataset
if __name__ == "__main__":
    simple_data = generate_simple_dataset(5000)
    
    # Save to CSV
    simple_data.to_csv('simple_train.csv', index=False)
    print("\nDataset saved as 'simple_train.csv'")
    
    # Display sample
    print("\nSample data:")
    print(simple_data.head(15))
    
    # Display statistics
    print("\nDataset statistics:")
    print(simple_data.describe())
    
    # Display category distribution
    print("\nCategory distribution:")
    print(simple_data['Category'].value_counts())
    
    # Display product distribution
    print("\nTop 10 products:")
    print(simple_data['Product'].value_counts().head(10))
