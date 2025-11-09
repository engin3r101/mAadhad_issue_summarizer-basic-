import os
import time
import json
import re
import requests
from bs4 import BeautifulSoup
from newspaper import Article
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# Configuration
API_KEY = os.getenv("GOOGLE_CLOUD_API_KEY")
CSE_ID  = os.getenv("GOOGLE_CSE_ID")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

QUERY = "mAadhaar app issues OR complaints OR bugs OR problems"
MAX_RESULTS = 15

# Initialize LLM client
llm = Groq(api_key=GROQ_API_KEY)

# --- Search functions (as before, with 3-year filter) ---
def google_search_api(query, num_results=10):
    search_url = "https://www.googleapis.com/customsearch/v1"
    urls = []
    iterations = (num_results + 9) // 10
    for i in range(iterations):
        start_index = i * 10 + 1
        params = {
            "key": API_KEY,
            "cx": CSE_ID,
            "q": query,
            "num": 10,
            "start": start_index,
            "dateRestrict": "y3",
            "sort": "date:d:s"
        }
        try:
            res = requests.get(search_url, params=params, timeout=15)
            data = res.json()
            if "items" not in data:
                break
            for item in data["items"]:
                urls.append({
                    "url": item.get("link"),
                    "date": (item.get("pagemap", {})
                                .get("metatags", [{}])[0]
                                .get("article:published_time") or None)
                })
            time.sleep(2)
        except Exception as e:
            print(f"⚠️ API request error {i+1}: {e}")
            break
    return urls[:num_results]

def google_search_scrape(query, num_results=10):
    query_enc = query.replace(" ", "+")
    url = f"https://www.google.com/search?q={query_enc}+after:2022"
    headers = {"User-Agent": "Mozilla/5.0"}
    res = requests.get(url, headers=headers, timeout=15)
    soup = BeautifulSoup(res.text, "html.parser")
    links = []
    for a in soup.find_all("a"):
        href = a.get("href")
        if href and href.startswith("/url?q="):
            clean = href.split("/url?q=")[1].split("&")[0]
            if "google.com" not in clean:
                links.append({"url": clean, "date": None})
        if len(links) >= num_results:
            break
    return links

# --- Extraction functions ---
def extract_article_text(url):
    try:
        article = Article(url)
        article.download()
        article.parse()
        text = article.text.strip()
        date = article.publish_date.isoformat() if article.publish_date else None
        return text, date
    except Exception as e:
        print(f"⚠️ Newspaper3k failed for {url}: {e}")
        # fallback:
        try:
            res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
            soup = BeautifulSoup(res.text, "html.parser")
            paragraphs = [p.get_text() for p in soup.find_all("p")]
            text = "\n".join(paragraphs).strip()
            return text, None
        except Exception as e2:
            print(f"⚠️ Fallback extract failed for {url}: {e2}")
            return "", None

def find_issue_sentences(text):
    issue_keywords = [
        "problem","issue","error","bug","crash","fail","not working",
        "cannot","doesn't","stuck","slow","glitch","complaint","fix"
    ]
    sentences = re.split(r'(?<=[.!?]) +', text)
    return [s for s in sentences if any(k in s.lower() for k in issue_keywords)]

# --- LLM analysis function ---
def analyze_with_llm(issues_data):
    # prepare prompt
    prompt = (
        "You are an analyst. Given the following list of URLs and extracted issue sentences "
        "related to the mAadhaar mobile app (within the last 3 years), please summarise "
        "the key recurring problems users have faced, group them into categories (e.g., login issues, biometric failures, performance slowdowns, compatibility problems), "
        "and provide a concise actionable recommendation for each category.\n\n"
    )
    # build data chunk
    for entry in issues_data:
        prompt += f"URL: {entry['url']}\nDate: {entry.get('publish_date')}\nIssues: {entry['issues']}\n\n"

    # send to LLM
    response = llm.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "You are a technical analyst."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_completion_tokens=2048,
        top_p=0.9
    )
    return response.choices[0].message.content

# --- Main pipeline ---
def scrape_and_analyze():
    print(f"🔍 Searching for: {QUERY}")
    if API_KEY and CSE_ID:
        print("✅ Using Google Custom Search API")
        url_entries = google_search_api(QUERY, num_results=MAX_RESULTS)
    else:
        print("⚠️ No API credentials — using fallback scraping")
        url_entries = google_search_scrape(QUERY, num_results=MAX_RESULTS)

    print(f"🌐 Found {len(url_entries)} URLs\n")

    collected = []
    for idx, entry in enumerate(url_entries, start=1):
        url = entry["url"]
        print(f"[{idx}/{len(url_entries)}] Processing: {url}")
        text, date = extract_article_text(url)
        if not text:
            continue
        issues = find_issue_sentences(text)
        if issues:
            collected.append({
                "url": url,
                "publish_date": date or entry.get("date"),
                "issues": issues[:10]
            })
        time.sleep(1)

    # Save intermediate data
    with open("maadhaar_issues_extracted.json", "w", encoding="utf-8") as f:
        json.dump(collected, f, indent=2, ensure_ascii=False)

    print("🧠 Sending to LLM for analysis …")
    analysis = analyze_with_llm(collected)

    # Save final report
    with open("maadhaar_issues_report.txt", "w", encoding="utf-8") as f:
        f.write(analysis)

    print("✅ Pipeline complete. Report saved to maadhaar_issues_report.txt")

if __name__ == "__main__":
    scrape_and_analyze()
