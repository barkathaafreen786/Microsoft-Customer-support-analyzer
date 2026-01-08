import pandas as pd
import numpy as np
import random

# Seed for reproducibility
random.seed(42)
np.random.seed(42)

# Define categories and priorities
categories = ['Technical Issue', 'Billing Inquiry', 'Product Feedback', 'Account Access']
priorities = ['Low', 'Medium', 'High']

# Generate synthetic support tickets
ticket_texts = [
    # Technical
    ("My computer crashes when I open Teams.", "Technical Issue", "High"),
    ("Outlook is not syncing emails.", "Technical Issue", "High"),
    ("How do I change my background in a video call?", "Technical Issue", "Low"),
    ("The install failed with error code 505.", "Technical Issue", "Medium"),
    ("Screen sharing is lagging significantly.", "Technical Issue", "Medium"),
    
    # Billing
    ("I was charged twice for my subscription.", "Billing Inquiry", "High"),
    ("Where can I download my latest invoice?", "Billing Inquiry", "Low"),
    ("Update my credit card information.", "Billing Inquiry", "Medium"),
    ("Why did my bill increase this month?", "Billing Inquiry", "Medium"),
    ("Cancel my subscription immediately.", "Billing Inquiry", "High"),
    
    # Product Feedback
    ("It would be great to have a dark mode for this feature.", "Product Feedback", "Low"),
    ("The new update is very confusing to navigate.", "Product Feedback", "Medium"),
    ("Please add support for Linux.", "Product Feedback", "Low"),
    ("I love the new co-pilot features!", "Product Feedback", "Low"),
    ("The search function needs improvement.", "Product Feedback", "Medium"),
    
    # Account Access
    ("I forgot my password and cannot reset it.", "Account Access", "High"),
    ("Unlock my account, it says locked due to attempts.", "Account Access", "High"),
    ("How do I enable 2FA?", "Account Access", "Medium"),
    ("Change my display name.", "Account Access", "Low"),
    ("I can't log in to the portal.", "Account Access", "High")
]

# Generate a larger dataset by resampling and adding slight noise (not real NLP noise, just duplication for demo)
data = []
for _ in range(200): # Create 1000 rows
    t = random.choice(ticket_texts)
    data.append({
        'ticket_id': f'TICKET-{random.randint(1000, 9999)}',
        'text': t[0],
        'category': t[1],
        'priority': t[2]
    })

df = pd.DataFrame(data)

# Save to CSV
df.to_csv('microsoft-support-ticket-ml/data/customer_support_tickets.csv', index=False)
print("Synthetic dataset created at microsoft-support-ticket-ml/data/customer_support_tickets.csv")
