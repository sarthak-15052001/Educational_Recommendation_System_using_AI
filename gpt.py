import os
import pandas as pd
from dotenv import load_dotenv
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from flask import Flask, render_template, request

# -----------------------------
# 1. Load Environment Variables
# -----------------------------
load_dotenv()  # this loads values from .env file
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("❌ GROQ_API_KEY not found. Please add it to your .env file.")

# -----------------------------
# 2. Load Dataset
# -----------------------------
file_path = r"C:\Users\sarth\OneDrive\Documents\Python Programes(Sarthak)\Generative AI Tutorial\Educational_Recommendation_Syatem\udemy_courses_dataset.csv"
df = pd.read_csv(file_path)

print("Available columns:", df.columns)

# ✅ Ensure dataset has title + url
if "course_title" in df.columns and "url" in df.columns:
    courses_df = df[["course_title", "url"]].dropna()
else:
    raise ValueError("❌ Dataset must contain 'course_title' and 'url' columns")

# ✅ Limit to top 50 courses
courses_df = courses_df.head(100)

# -----------------------------
# 3. Define LLM
# -----------------------------
llm = ChatGroq(
    groq_api_key=groq_api_key,  # ✅ API key injected here
    model="llama-3.1-8b-instant",
    temperature=0
)

# -----------------------------
# 4. Prompt Template
# -----------------------------
template = """
You are a course recommender.

The user asked: {user_input}

Here are available courses (title + url):
{courses}

From this list, recommend all courses that match the user's query.
Always include the course title and its URL.
"""

prompt = PromptTemplate(
    input_variables=["user_input", "courses"],
    template=template
)

chain = LLMChain(llm=llm, prompt=prompt)




# # -----------------------------
# # 5. Run Example
# # -----------------------------
# user_query = "I want to learn Python for data science"

# # Prepare course list string
# course_list_str = "\n".join(
#     f"- {row['course_title']} → {row['url']}"
#     for _, row in courses_df.iterrows()
# )

# # Run LLM
# result = chain.run({
#     "user_input": user_query,
#     "courses": course_list_str
# })

# print("✅ Recommendations:\n")
# print(result)




# -----------------------------
# 5. Flask App
# -----------------------------
app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = None
    if request.method == "POST":
        user_query = request.form.get("user_query")
        
        # Prepare course list string
        course_list_str = "\n".join(
            f"- {row['course_title']} → {row['url']}" 
            for _, row in courses_df.iterrows()
        )
        
        # Run LLMChain
        recommendations = chain.run({
            "user_input": user_query,
            "courses": course_list_str
        })

    return render_template("index.html", recommendations=recommendations)

if __name__ == "__main__":
    app.run(debug=True)