import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "college_data.json"), "r") as f:
    data = json.load(f)

faqs = data["faqs"]
questions = [item["question"] for item in faqs]
answers = [item["answer"] for item in faqs]

combined = [item["question"] + " " + item["answer"] for item in faqs]

vectorizer = TfidfVectorizer(ngram_range=(1, 2))
tfidf_matrix = vectorizer.fit_transform(combined)

# keyword map for common variations
KEYWORD_MAP = {
    ("course", "courses", "programme", "programs", "offered", "study", "stream"): "Which courses are offered at TIAS?",
    ("fee", "fees", "cost", "charges", "tuition", "structure"): "What is the fee structure at TIAS?",
    ("admission", "apply", "application", "enroll", "join", "process"): "What is the admission process at TIAS?",
    ("hostel", "accommodation", "stay", "room", "boarding"): "Does TIAS provide hostel facilities?",
    ("scholarship", "scholarships", "financial", "aid", "concession"): "Are scholarships available at TIAS?",
    ("placement", "placements", "job", "jobs", "recruit", "company", "companies", "package"): "Does TIAS provide placement assistance?",
    ("location", "address", "where", "located", "place", "rohini"): "Where is TIAS located?",
    ("contact", "phone", "number", "call", "email", "reach"): "How can I contact the college?",
    ("library", "books", "reading"): "Does TIAS have a library?",
    ("wifi", "wi-fi", "internet", "network"): "Does TIAS provide Wi-Fi?",
    ("transport", "bus", "commute", "travel", "provide transport", "transport facility", "transport provided"): "Does TIAS provide transport facilities?",
    ("sports", "cricket", "football", "basketball", "gym", "games"): "Does TIAS have sports facilities?",
    ("mca",): "Does TIAS offer MCA?",
    ("bca",): "Does TIAS offer BCA?",
    ("mba",): "Does TIAS offer MBA?",
    ("bba",): "Does TIAS offer BBA?",
    ("bcom", "b.com", "commerce"): "Does TIAS offer B.Com Honours?",
    ("journalism", "bajmc", "mamc", "mass communication"): "Does TIAS offer journalism courses?",
    ("psychology", "clinical"): "Does TIAS offer Clinical Psychology?",
    ("attendance",): "Is attendance compulsory at TIAS?",
    ("website", "official", "portal", "erp"): "What is the official website of TIAS?",
    ("naac", "accredited", "accreditation"): "Is TIAS NAAC accredited?",
    ("aicte", "approved"): "Is TIAS approved by AICTE?",
    ("ugc", "recognized"): "Is TIAS recognized by UGC?",
    ("ggsipu", "university", "affiliated"): "Is TIAS affiliated with GGSIPU?",
    ("college timing", "college time", "office timing", "office hours", "college hours", "college open", "when does college"): "What are the college office timings?",
    ("cafeteria timing", "canteen timing", "food timing"): "What are the cafeteria timings?",
    ("cafeteria", "canteen", "food", "eat"): "Does TIAS have a cafeteria?",
    ("medical", "doctor", "health", "hospital"): "Does TIAS have a medical facility?",
    ("incubation", "startup", "entrepreneurship"): "Does TIAS have an incubation centre?",
    ("ai", "robotics", "artificial intelligence"): "Does TIAS have an AI and Robotics centre?",
    ("internship", "intern"): "Does TIAS provide internships?",
    ("event", "events", "fest", "cultural"): "Does TIAS organize events?",
}

def keyword_match(user_input):
    user_lower = user_input.lower()
    for keywords, mapped_question in KEYWORD_MAP.items():
        if any(kw in user_lower for kw in keywords):
            for i, q in enumerate(questions):
                if q == mapped_question:
                    return answers[i]
    return None

def get_response(user_input):
    # try keyword match first
    keyword_answer = keyword_match(user_input)
    if keyword_answer:
        return keyword_answer

    # fallback to TF-IDF
    user_vec = vectorizer.transform([user_input])
    similarities = cosine_similarity(user_vec, tfidf_matrix).flatten()
    best_idx = similarities.argmax()
    best_score = similarities[best_idx]

    if best_score < 0.25:
        return "Sorry, I couldn't find an answer to your question. Please contact TIAS at 011-27555122 or visit https://tiastc.tecnia.in/"

    return answers[best_idx]
