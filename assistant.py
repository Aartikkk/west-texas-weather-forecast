"""Ask the crop heat-stress guides a question about tomorrow's forecast (RAG).

One question -> search the guides (rag.GuideSearch) -> send the best excerpts plus the
station's forecast for tomorrow to Claude Haiku -> a short answer that cites the excerpts.

The model only forecasts one day ahead, so every answer is about "tomorrow" at one station.
The client and the search are passed in, so tests can use fakes (no API key needed in CI).
"""

MODEL = "claude-haiku-5-5"
MAX_QUESTION_CHARS = 300
TOP_K = 4  # guide excerpts sent with each question
# Keyword search (BM25): no embedding model, so the app fits in Render's 512 MB. On the 17 test
# questions it finds the right guide as often as meaning search (100%), the right section 71% vs 76%.
SEARCH_MODE = "keywords"

SYSTEM = """You answer questions from farmers and crop advisers in West Texas about heat stress on crops.

You get two things with each question:
1. A forecast: tomorrow's high temperature at one weather station, from a machine learning model.
2. Numbered excerpts from extension guides about crop heat stress.

Rules:
- Use only the forecast and the excerpts. If they do not answer the question, say so plainly.
- Cite excerpts by number in square brackets, like [1] or [2][3], right after the claim they support.
- Give the forecast as a forecast, not a fact, and mention its typical error once if it matters.
- The forecast covers tomorrow only. Mention that only if the question asks about a later day.
- Name the forecast day by its date (like "July 14"), not as "tomorrow".
- Answer in at most 3 short sentences. No headings, lists or markdown."""


class AskError(Exception):
    """A problem the person asking should hear about (bad question, no forecast, refusal)."""


def clean_question(question):
    q = " ".join((question or "").split())
    if not q:
        raise AskError("Please type a question.")
    if len(q) > MAX_QUESTION_CHARS:
        raise AskError(f"Please keep the question under {MAX_QUESTION_CHARS} characters.")
    return q


def forecast_text(f):
    """The forecast as the plain lines Claude reads."""
    hot = "yes" if f["heat_stress"] else "no"
    return (f"Station: {f['station_name']}\n"
            f"Today (latest data): {f['data_through']}\n"
            f"Tomorrow: {f['forecast_for']}\n"
            f"Forecast high tomorrow: {f['forecast_high_f']} F\n"
            f"Heat-stress flag (forecast at or above {f['heat_line_f']} F): {hot}\n"
            f"Typical forecast error: about {f['typical_error_f']} F")


def excerpts_text(chunks):
    return "\n\n".join(f"[{n}] {c['title']} ({c['publisher']}, {c['year']})\n{c['text']}"
                       for n, c in enumerate(chunks, start=1))


def build_message(question, forecast, chunks):
    return (f"<forecast>\n{forecast_text(forecast)}\n</forecast>\n\n"
            f"<excerpts>\n{excerpts_text(chunks)}\n</excerpts>\n\n"
            f"<question>\n{question}\n</question>")


def source_list(chunks):
    return [{"n": n, "title": c["title"], "publisher": c["publisher"], "year": c["year"], "url": c["url"]}
            for n, c in enumerate(chunks, start=1)]


def ask(question, forecast, search, client, k=TOP_K):
    """Answer one question. forecast is an "ok" answer from the /forecast route."""
    q = clean_question(question)
    if forecast.get("status") != "ok":
        raise AskError("This station has no forecast for tomorrow, so there is nothing to ask about.")
    # Search with the question as typed: extra words like "heat stress" match the cotton guide's
    # title and crowd out the crop the person asked about.
    chunks = search.search(q, k=k, mode=SEARCH_MODE)
    response = client.messages.create(
        model=MODEL,
        max_tokens=1500,
        output_config={"effort": "low"},
        system=SYSTEM,
        messages=[{"role": "user", "content": build_message(q, forecast, chunks)}],
    )
    if response.stop_reason == "refusal":
        raise AskError("The assistant could not answer that question. Try asking it another way.")
    answer = "".join(b.text for b in response.content if b.type == "text").strip()
    if not answer:
        raise AskError("The assistant gave no answer. Please try again.")
    return {"question": q, "answer": answer, "forecast": forecast, "sources": source_list(chunks),
            "model": MODEL}
