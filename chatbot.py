import pandas as pd  
import nltk
import string
    
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download once
nltk.download('punkt')
nltk.download('stopwords')
    
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
    
# Load dataset
data = pd.read_csv("chatbot_data.csv")

questions = data['question'].tolist()
responses = data['response'].tolist()

# Preprocessing setup
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    tokens = nltk.word_tokenize(text.lower())
    tokens = [word for word in tokens if word not in stop_words and word not in string.punctuation]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

# Preprocess dataset
processed_questions = [preprocess(q) for q in questions]

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(processed_questions)

# Chat function
def chatbot(user_input):  
    user_input_processed = preprocess(user_input)
    user_vector = vectorizer.transform([user_input_processed])

    similarities = cosine_similarity(user_vector, X)
    best_match_index = similarities.argmax()
    best_score = similarities[0][best_match_index]

    if best_score < 0.3:
        return "I'm not sure I understand. Can you rephrase?"

    return responses[best_match_index]

# Run chatbot
print("Chatbot is ready! Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")
    
    if user_input.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    response = chatbot(user_input)
    print("Chatbot:", response)
