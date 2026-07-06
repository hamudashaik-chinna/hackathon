import os
import json
import requests
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# ------------------ LOAD KEYS ------------------
load_dotenv()
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
SERPAPI_KEY = os.getenv("SERPAPI_KEY")

client = OpenAI(api_key=OPENAI_KEY)

MAX_ITERATIONS = 4
CONFIDENCE_THRESHOLD = 8

# ------------------ LLM ------------------
def call_llm(prompt):
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"LLM Error: {e}"

# ------------------ WEB SEARCH TOOL ------------------
def web_search(query):
    try:
        url = "https://serpapi.com/search.json"
        params = {
            "q": query,
            "api_key": SERPAPI_KEY
        }
        res = requests.get(url, params=params).json()
        results = []

        if "organic_results" in res:
            for r in res["organic_results"][:3]:
                results.append(f"{r.get('title','')}: {r.get('snippet','')}")
        return "\n".join(results) if results else "No results found."

    except Exception as e:
        return f"Search Error: {e}"

# ------------------ MEMORY ------------------
class Memory:
    def __init__(self):  
        self.history = []

    def add(self, text):
        self.history.append(text)

    def get(self):
        if len(self.history) == 0:
            return "None"
        return "\n".join(self.history)

# ------------------ PLANNER ------------------
def planner(query, memory):
    prompt = f"""
You are an expert planning agent.

User Query: {query}

Previous Iteration Notes:
{memory.get()}

Generate a clear step-by-step plan.
If the plan requires internet info, mention "USE SEARCH".
"""
    return call_llm(prompt)

# ------------------ EXECUTOR ------------------
def executor(plan, query):
    if "use search" in plan.lower():
        search_results = web_search(query)
    else:
        search_results = "No search used."

    prompt = f"""
Execute the plan step-by-step.

PLAN:
{plan}

SEARCH RESULTS:
{search_results}

Now produce the best solution.
"""
    return call_llm(prompt)

# ------------------ CRITIC ------------------
def critic(solution, query):
    prompt = f"""
Critically evaluate the solution.

USER QUERY: {query}

SOLUTION:
{solution}

Return JSON EXACTLY like this:
{{
 "issues": "text",
 "improvements": "text",
 "confidence": number_between_1_and_10
}}
"""

    try:
        return json.loads(call_llm(prompt))
    except:
        return {"issues": "JSON Parse Error", "improvements": "Retry", "confidence": 3}

# ------------------ REFINER ------------------
def refiner(solution, critique):
    prompt = f"""
Improve the solution using the critique.

SOLUTION:
{solution}

CRITIQUE:
{critique}

Return improved solution:
"""
    return call_llm(prompt)

# ------------------ AGENT LOOP ------------------
def run_agent(query):
    memory = Memory()
    best_solution = ""

    for i in range(MAX_ITERATIONS):
        plan = planner(query, memory)
        solution = executor(plan, query)
        critique = critic(solution, query)

        confidence = critique.get("confidence", 3)

        memory.add(f"ITERATION {i+1}\nPLAN:\n{plan}\nSOLUTION:\n{solution}\nCRITIQUE:\n{critique}")

        if confidence >= CONFIDENCE_THRESHOLD:
            return solution, confidence, memory.history

        best_solution = refiner(solution, critique)

    return best_solution, confidence, memory.history

# ------------------ STREAMLIT UI ------------------
st.set_page_config(page_title="Iterative Reasoning Agent", layout="wide")

st.title("🧠 Iterative Reasoning Agent with Self-Reflection")

query = st.text_input("Enter your question:")

if st.button("Run Agent"):
    if query:
        with st.spinner("Thinking..."):
            answer, confidence, history = run_agent(query)

        st.subheader("✔ Final Answer")
        st.write(answer)

        st.subheader("📊 Confidence Score")
        st.write(confidence)

        st.subheader("📝 Reasoning Logs (All Iterations)")
        for h in history:
            st.text(h)