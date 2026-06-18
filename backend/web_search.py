import asyncio
from ddgs import DDGS
from ingest import ingest_url

class AsyncWebSearch:
    def __init__(self, max_results=5):
        self.max_results = max_results

    def _sync_search(self, query: str) -> list[dict]:
        results = []
        try:
            with DDGS() as ddgs:
                search_results = ddgs.text(query, max_results=self.max_results)
                for r in search_results:
                    results.append({
                        "title": r.get("title", ""),
                        "text": r.get("body", ""),
                        "source": r.get("href", ""),
                        "score": "Web"
                    })
        except Exception as e:
            print(f"Web search error: {e}")
        return results

    async def search(self, query: str) -> list[dict]:
        """
        Perform a web search using DDGS (thread-safe).
        """
        return await asyncio.to_thread(self._sync_search, query)

    async def search_and_read(self, query: str, max_read: int = 3) -> list[dict]:
        """
        Perform a search and then 'read' the top RELEVANT websites.
        """
        snippets = await self.search(query)
        if not snippets:
            return []

        # Filter snippets to prioritize reputable domains for facts
        reputable_domains = ['weather.com', 'wikipedia.org', 'reuters.com', 'bloomberg.com', 'investopedia.com', 'finance.yahoo.com', 'xe.com', 'timeanddate.com', 'bbc.com', 'cnn.com', 'forbes.com']
        
        sorted_snippets = sorted(
            snippets, 
            key=lambda x: any(domain in x['source'].lower() for domain in reputable_domains), 
            reverse=True
        )

        deep_results = []
        tasks = []
        # Take the top 3 most reputable results to read
        for s in sorted_snippets[:max_read]:
            tasks.append(ingest_url(s["source"]))
        
        try:
            pages_chunks = await asyncio.gather(*tasks, return_exceptions=True)
            for i, chunks in enumerate(pages_chunks):
                if isinstance(chunks, list) and chunks:
                    # Target data points: look for numbers, units, and time/currency patterns
                    target_patterns = ["°", "celsius", "lkr", "usd", "rs", "rate", "price", "exchange", "date", "time", "day", "month", "year", "today", "now"]
                    keywords = [k for k in query.lower().split() if len(k) > 2] # ignore 'is', 'the', etc.
                    
                    all_targets = keywords + target_patterns
                    
                    relevant_text = ""
                    for c in chunks:
                        text = c["text"].strip()
                        if len(text) < 20: continue 
                        
                        if any(p in text.lower() for p in all_targets):
                            relevant_text += text + " "
                    
                    # If the smart filter found nothing, take the first 1500 chars of the page content
                    if not relevant_text:
                        relevant_text = " ".join([c["text"] for c in chunks])[:1500]

                    content = relevant_text[:2000]
                    deep_results.append({
                        "title": sorted_snippets[i]["title"],
                        "text": f"(VERIFIED CONTENT): {content}",
                        "source": sorted_snippets[i]["source"],
                        "score": "Smart Scrape"
                    })
                else:
                    deep_results.append(sorted_snippets[i])
        except Exception as e:
            print(f"Scrape error: {e}")
            return snippets

        deep_results.extend(sorted_snippets[max_read:])
        return deep_results

if __name__ == "__main__":
    async def test():
        ws = AsyncWebSearch(max_results=3)
        res = await ws.search("python programming")
        for r in res:
            print(f"Source: {r['source']}\nTitle: {r['title']}\nSnippet: {r['text'][:100]}...\n")

    asyncio.run(test())
