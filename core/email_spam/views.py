from django.shortcuts import render
from django.http import JsonResponse
from django.conf import settings
import joblib
import numpy as np
import os

# BASE_DIR = os.path.dirname(__file__)
# MODEL_PATH = os.path.join(BASE_DIR, "ml_models/spam_linear_model.pkl")
# VECTORIZER_PATH = os.path.join(BASE_DIR, "ml_models/vectorizer.pkl")
MODEL_PATH = os.path.join(settings.BASE_DIR, "ml_models", "linear_model.pkl")
VECTORIZER_PATH = os.path.join(settings.BASE_DIR, "ml_models", "tfidf_vectorizer.pkl")

# Load model and vectorizer
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)



def home(request):
    if request.method == 'POST':
             
        request_data = request.POST.get('emailContent')
        print(request_data)
        if request_data:
            # Convert input into features
            features = vectorizer.transform([request_data])
            print(features)
            
            result = model.predict(features)
            print(result)
            if result == 1:
                prediction = "Spam"
            else:
                prediction = "Not Spam"
        print(prediction)
    return render(request, 'index.html')
# Create your views here.




# Load the model (only once)


# def predict(request):
#     # Example: take ?num=6 from URL
#     num = float(request.GET.get("num", 0))

#     # Reshape because sklearn expects 2D input
#     prediction = model.predict(np.array([[num]]))

#     return JsonResponse({"input": num, "prediction": prediction[0]})
