import requests
import json

# The URL of your Flask API's predict endpoint
# This assumes the app is running on localhost at port 5000, as configured in app.py
URL = "http://127.0.0.1:5000/predict"

# Sample data to send to the API. This must match the fields
# expected by the model (Age_Group, Gender, etc.).
sample_data = {
    "Age_Group": "15–24",
    "Gender": "M",
    "Education": "Primary",
    "Skillset": "Supply Chain Management",
    "Sector": "Manufacturing",
    "Location": "Urban",
    "Experience": 2,
    "Employment_History": "Unemployed"
}
 
# Convert the dictionary to a JSON string
json_payload = json.dumps(sample_data)

print("Sending a POST request to the API with the following data:")
print(json.dumps(sample_data, indent=2))
print("-" * 30)

try:
    # Send the POST request with the JSON payload
    response = requests.post(URL, data=json_payload, headers={'Content-Type': 'application/json'})

    # Check if the request was successful
    if response.status_code == 200:
        # Parse the JSON response
        result = response.json()
        print("✅ Success! API Response:")
        print(json.dumps(result, indent=2))
        print("-" * 30)
        
        # Display the predicted probability in a human-readable format
        probability = result.get("predicted_probability")
        if probability is not None:
            formatted_prob = f"{probability:.2%}"
            print(f"Predicted Probability of Unemployment: {formatted_prob}")
            if probability > 0.5:
                print("Risk Level: High")
            else:
                print("Risk Level: Low")
    else:
        # If the request was not successful, print the error details
        print(f"❌ Error: The request failed with status code {response.status_code}")
        print("API Response:")
        print(response.text)

except requests.exceptions.RequestException as e:
    # Handle connection errors
    print(f"❌ Connection Error: {e}")
    print("Please ensure your Flask API is running and accessible at " + URL)
