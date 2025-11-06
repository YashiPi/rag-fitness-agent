import os, json, time
from dotenv import load_dotenv
from rag_agent_toggle import run_once


TESTS = [
    {"q": "What should I eat post workout?", "expect": ["protein", "carbohydrates", "hydration"]},
    {"q": "How do I detect overtraining?", "expect": ["sleep", "fatigue", "performance"]},
    {"q": "What is progressive overload?", "expect": ["gradually", "intensity", "volume"]},
]

def score(ans: str, expect):
    a = (ans or "").lower()
    return sum(1 for k in expect if k in a) / max(1, len(expect))

def main(provider="gemini", model=None):
    rows = []
    for t in TESTS:
        res = run_once(t["q"], provider=provider, model=model)
        ans = res.get("answer", "")
        rel = res.get("relevant", False)
        s = score(ans, t["expect"])
        rows.append({"q": t["q"], "answer": ans, "relevant": rel, "keyword_score": s, "reflection": res.get("reflection","")})
        time.sleep(0.5)
    print(json.dumps(rows, indent=2))

if __name__ == "__main__":
    load_dotenv()
    main(provider=os.getenv("DEFAULT_PROVIDER","gemini"), model=None)
