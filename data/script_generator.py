import pandas as pd
import numpy as np
import random

def generate_unemployment_data(num_records):
    """
    Generates a synthetic dataset for individual-level unemployment prediction.
    The data is structured to be a realistic proxy for real-world data,
    with correlations between features and the target variable.
    """
    
    records = []
    
    # Define plausible distributions and relationships
    age_groups = ["15–24", "25–34", "35–44", "45–54", "55–64"]
    genders = ["M", "F"]
    locations = ["Urban", "Rural"]
    
    # Probabilities for education levels based on age group
    education_probs = {
        "15–24": {"Primary": 0.1, "Secondary": 0.5, "Some College": 0.3, "Graduate": 0.1},
        "25–34": {"Primary": 0.05, "Secondary": 0.2, "Some College": 0.3, "Graduate": 0.35, "Postgraduate": 0.1},
        "35–44": {"Primary": 0.05, "Secondary": 0.15, "Some College": 0.25, "Graduate": 0.4, "Postgraduate": 0.15},
        "45–54": {"Primary": 0.05, "Secondary": 0.1, "Some College": 0.2, "Graduate": 0.45, "Postgraduate": 0.2},
        "55–64": {"Primary": 0.1, "Secondary": 0.15, "Some College": 0.25, "Graduate": 0.3, "Postgraduate": 0.2}
    }
    
    # Define an expanded list of skillset and sector pairings
    skill_sector_pairs = {
        "IT and Tech": ["Data Science", "Cybersecurity", "Cloud Computing", "Machine Learning", "Software Development", "Web Development"],
        "Healthcare": ["Nursing", "Medical Assisting", "Pharmacology", "Physical Therapy", "Radiology", "Lab Technician"],
        "Construction": ["Welding", "Carpentry", "Heavy Equipment Operation", "Masonry", "Plumbing", "Electrical Work"],
        "Finance": ["Financial Analysis", "Accounting", "Auditing", "Investment Banking", "Actuarial Science"],
        "Education": ["Teaching", "Curriculum Development", "School Administration", "Corporate Training"],
        "Retail": ["Sales", "Customer Service", "Inventory Management", "Merchandising"],
        "Agriculture": ["Crop Management", "Livestock Farming", "Agribusiness", "Horticulture"],
        "Hospitality": ["Culinary Arts", "Hotel Management", "Event Planning", "Front Desk Services"],
        "Marketing": ["Digital Marketing", "Market Research", "SEO", "Content Creation"],
        "Legal": ["Paralegal", "Legal Assistant", "Corporate Law", "Criminal Law"],
        "Transportation": ["Logistics Management", "Truck Driving", "Warehouse Operations"],
        "Manufacturing": ["Robotics", "Quality Control", "Supply Chain Management"],
        "Creative Arts": ["Graphic Design", "Video Production", "Photography", "Copywriting"]
    }
    
    for i in range(1, num_records + 1):
        # Generate features
        age_group = random.choices(age_groups, weights=[0.2, 0.3, 0.25, 0.15, 0.1], k=1)[0]
        gender = random.choice(genders)
        location = random.choice(locations)
        
        # Select education based on age group
        education = random.choices(
            list(education_probs[age_group].keys()),
            weights=list(education_probs[age_group].values()), k=1
        )[0]
        
        # Select sector and skillset
        sector = random.choice(list(skill_sector_pairs.keys()))
        skillset = random.choice(skill_sector_pairs[sector])
        
        # Determine plausible experience based on age group
        if age_group == "15–24":
            experience = random.randint(0, 5)
        elif age_group == "25–34":
            experience = random.randint(3, 15)
        elif age_group == "35–44":
            experience = random.randint(10, 25)
        elif age_group == "45–54":
            experience = random.randint(15, 30)
        else: # "55–64"
            experience = random.randint(20, 40)
        
        # Create a simplified rule-based system for unemployment probability
        unemployment_risk = 0.0
        
        # Younger and older age groups may have higher risk
        if age_group in ["15–24", "55–64"]:
            unemployment_risk += 0.2
        
        # Lower education levels may increase risk
        if education in ["Primary", "Secondary"]:
            unemployment_risk += 0.3
        
        # Certain sectors may have higher or lower unemployment risk
        high_risk_sectors = ["Construction", "Agriculture", "Manufacturing"]
        low_risk_sectors = ["IT and Tech", "Healthcare", "Legal"]
        if sector in high_risk_sectors:
            unemployment_risk += 0.15
        elif sector in low_risk_sectors:
            unemployment_risk -= 0.1
        
        # Rural locations may have higher risk
        if location == "Rural":
            unemployment_risk += 0.1
        
        # Add experience as a factor. Very low or very high experience adds some risk.
        if experience < 3 or experience > 35:
            unemployment_risk += 0.15
        
        # Add a random noise factor to the risk
        unemployment_risk += random.uniform(-0.1, 0.1)
        
        # Employment history based on a high correlation to current status
        employment_history_status = "Employed" if unemployment_risk < 0.5 else "Unemployed"
        
        # Determine target variable based on the calculated risk
        unemployed_next = 1 if unemployment_risk > random.uniform(0.3, 0.6) else 0
        
        records.append({
            "ID": i,
            "Age_Group": age_group,
            "Gender": gender,
            "Education": education,
            "Skillset": skillset,
            "Sector": sector,
            "Location": location,
            "Experience": experience,
            "Employment_History": employment_history_status,
            "Unemployed_Next (Target)": unemployed_next
        })

    return pd.DataFrame(records)

if __name__ == "__main__":
    # Generate the dataset with 10,000 records
    df = generate_unemployment_data(num_records=10000)
    
    # Save the dataframe to a CSV file
    df.to_csv("unemployment_data.csv", index=False)
    
    print("Dataset generated successfully!")
    print("File saved as unemployment_data.csv")
    print("\nDataset Head:")
    print(df.head())
    print("\nDataset Info:")
    df.info()
