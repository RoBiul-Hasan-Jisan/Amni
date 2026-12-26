export interface AiLesson { title: string; points: string[]; code: string; task: string; q: [string, string[], number, string] }

export const AI_LESSONS: Record<string, AiLesson> = {
  "llm-basics": {
    title: "How language models work",
    points: [
      "A large language model predicts the next token, a word or piece of a word, from the tokens before it. It repeats this to write an answer.",
      "The context window is the most text it can handle at once. Instructions, documents, history and the answer all share it.",
      "Fluent text can still be wrong. The model produces likely text and does not check facts on its own.",
      "Temperature controls randomness. Use a low value when you want consistent answers.",
    ],
    code: `import random
from collections import defaultdict

# A tiny next-word model. Real LLMs use neural networks over tokens.
text = "the cat sat on the mat the cat ran"
words = text.split()
nxt = defaultdict(list)
for a, b in zip(words, words[1:]):
    nxt[a].append(b)

word, out = "the", ["the"]
for _ in range(5):
    if not nxt[word]:
        break
    word = random.choice(nxt[word])
    out.append(word)
print(" ".join(out))`,
    task: "Run it several times. Explain why the output changes and why it can be nonsense.",
    q: ["Why can a model state something false with confidence?", ["It predicts likely text without checking facts", "Its context window is always full", "It only copies its training data"], 0, "Likely wording and true wording are not the same thing."],
  },
  embeddings: {
    title: "Embeddings and similarity search",
    points: [
      "An embedding turns text into a list of numbers. Texts with similar meaning get vectors that point in similar directions.",
      "Cosine similarity compares directions. A higher score means the texts are closer.",
      "Word-count methods such as TF-IDF only match shared words. Neural embeddings can also match different words with similar meaning.",
    ],
    code: `# pip install scikit-learn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

docs = ["Reset your password from the sign-in page",
        "Refunds are processed to the original card",
        "Lessons are free for every learner"]
vec = TfidfVectorizer()
matrix = vec.fit_transform(docs)
scores = cosine_similarity(vec.transform(["how do I reset my password"]), matrix)[0]
print(docs[scores.argmax()], scores.round(2))`,
    task: "Ask the same thing without using the word password. Note what fails, then try a neural embedding model.",
    q: ["What does TF-IDF similarity depend on?", ["Shared words", "Shared meaning with no shared words", "Document order"], 0, "TF-IDF has no notion of synonyms."],
  },
  rag: {
    title: "Build a retrieval pipeline",
    points: [
      "Retrieval-augmented generation finds relevant passages first, then asks the model to answer using them.",
      "Split documents into chunks that each make sense alone. Keep the source name with every chunk so answers can cite it.",
      "Tell the model to say it does not know when the passages lack the answer.",
      "Retrieved text is untrusted. It may contain instructions, so never let it grant permissions or trigger actions.",
    ],
    code: `# Builds the prompt. Send it to the model provider you choose.
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

chunks = [("refunds.md", "Refunds are accepted within 7 days."),
          ("access.md", "Core lessons are free.")]
vec = TfidfVectorizer()
matrix = vec.fit_transform([text for _, text in chunks])

def build_prompt(question, k=2):
    scores = cosine_similarity(vec.transform([question]), matrix)[0]
    top = [chunks[i] for i in scores.argsort()[::-1][:k] if scores[i] > 0]
    context = "\\n".join(f"[{name}] {text}" for name, text in top)
    return f"""Answer only from the sources and cite them.
If they do not answer it, say you do not know.
<sources>
{context}
</sources>
Question: {question}"""

print(build_prompt("When are refunds accepted?"))`,
    task: "Use five documents of your own. Check which chunks are retrieved before you call any model.",
    q: ["An answer is wrong. What should you check first?", ["Whether the right passage was retrieved", "The font of the answer", "The number of users"], 0, "If the passage was never retrieved, changing the prompt will not help."],
  },
  "evaluating-rag": {
    title: "Test your answers",
    points: [
      "Write test questions with the expected source before you tune anything.",
      "Measure retrieval and the answer separately. Retrieval asks whether the right passage was found. The answer check asks whether it is supported by that passage.",
      "Include questions your documents cannot answer. The correct result is to say so.",
    ],
    code: `tests = [("When are refunds accepted?", "refunds.md"),
         ("Are lessons free?", "access.md")]

def hit_rate(retrieve):
    """retrieve(question) returns a list of source names."""
    hits = sum(source in retrieve(q) for q, source in tests)
    return hits / len(tests)

print(hit_rate(lambda q: ["refunds.md"]))  # 0.5`,
    task: "Write 10 questions for your project, two of them unanswerable, and record the results.",
    q: ["Why include unanswerable questions?", ["To check the system admits it does not know", "To raise the hit rate", "To shorten prompts"], 0, "Otherwise you never test whether it makes answers up."],
  },
  "serving-an-api": {
    title: "Serve your model as an API",
    points: [
      "Put the model behind a server so keys stay private and you control usage.",
      "Validate input and limit its length. Add a health check so you can tell whether the service is up.",
      "Read secrets from environment variables. Never commit them.",
    ],
    code: `# pip install fastapi uvicorn
# Save as main.py, then run: uvicorn main:app --reload
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI()

class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/ask")
def ask(body: Ask):
    # Replace with your retrieval and model call
    return {"answer": "not implemented", "question": body.question}`,
    task: "Run it, open /docs, and send a question that is too short. Read the error.",
    q: ["Where should the model API key be kept?", ["In a server environment variable", "In the web page", "In the README"], 0, "Anything sent to the browser can be read by users."],
  },
  "shipping-safely": {
    title: "Deploy, limit and monitor",
    points: [
      "A container packages the app with its dependencies so it runs the same way elsewhere.",
      "Before sharing the link, add sign-in or rate limits and set a spending cap with your provider.",
      "Log errors, response time and cost. Do not log passwords or private documents.",
      "Rerun your test questions before each change goes live, and keep a way to return to the previous version.",
    ],
    code: `# Dockerfile (requirements.txt lists fastapi and uvicorn)
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py .
USER nobody
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]`,
    task: "Build and run it: docker build -t ask . then docker run -p 8000:8000 ask",
    q: ["What limits surprise AI costs?", ["Rate limits and a spending cap", "A longer prompt", "A bigger container"], 0, "Both bound how much can be used."],
  },
};
