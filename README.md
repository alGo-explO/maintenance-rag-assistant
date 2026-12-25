# Maintenance Desk

A Streamlit retrieval-augmented assistant for a small workplace maintenance library. Ask about a device or ticket procedure, read the answer with citations, and inspect the passages ChromaDB retrieved for Gemini.

The four original documents are fictional. They cover a label printer, a barcode scanner, a meeting-room display, and maintenance tickets.

## Run locally

Use Python 3.12 and a [Gemini API key](https://aistudio.google.com/apikey). Run these commands from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` with your own key, or supply `GEMINI_API_KEY` as an environment variable.

```toml
GEMINI_API_KEY = "your-key-here"
```

```sh
python -m streamlit run app.py
```

The app first embeds the documents when you submit a question. The local `.chroma/` folder stores the vectors between runs. The app creates a new collection when document content changes. Git ignores both the secrets file and the vector index.

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub. If it is private, grant the reviewer access to the repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and select **Create app**. Choose this repository, branch `main`, and entry point `app.py`.
3. In **Advanced settings**, choose Python 3.12 and add `GEMINI_API_KEY = "your-key-here"` under **Secrets**.
4. Deploy. Ask the blank-label question below and check that the answer includes a citation and shows the **Blank labels** source. Share the GitHub URL for submission and the deployed app URL for the demo.

The app builds its own ChromaDB index on the first question, including after a redeploy that replaces local storage. Only the host needs a Gemini key. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## How it works

| Stage | Implementation |
| --- | --- |
| Chunk | `maintenance_rag/documents.py` reads Markdown and creates one chunk per section. It retains the filename, title, section heading, and normalized paragraphs. |
| Embed | `maintenance_rag/gemini.py` sends titled chunks in batches to `gemini-embedding-2` and creates a 768-dimensional query vector with the question-answering task prefix. |
| Store and retrieve | `maintenance_rag/index.py` persists the vectors, text, and metadata in ChromaDB. It returns the four nearest chunks by cosine distance. |
| Generate and verify | `maintenance_rag/assistant.py` sends only the question and retrieved passages to Gemini. `gemini-3.1-flash-lite` generates an ordered list of verbatim paragraphs and source numbers. The app renders each paragraph directly from ChromaDB after verifying the exact text and cited source. An empty or failed verification produces a fixed insufficient-evidence message. |
| Display | `app.py` shows the cited answer and expandable retrieved passages, including their file names, similarity scores, and whether the answer cited them. |

To extend the library, add a UTF-8 `.md` file under `knowledge_base/` with a `#` title and short `##` sections. Use blank lines between paragraphs. Keep each section at or below 1,600 characters after whitespace normalization. Set `GEMINI_ANSWER_MODEL` if your project uses another Gemini model with JSON structured output support.

## Sample inputs and expected outputs

These examples show the intended answer excerpts. Citation numbers follow retrieval rank for each question.

**What should I check first if the Atlas LP-20 is printing blank labels?**

> If the Atlas LP-20 feeds labels but prints them blank, confirm that the roll is direct-thermal stock and that the coated side faces upward as it exits the printer. Close the lid until it clicks, then print one test label using the Feed button.

[Source for this answer in the label printer guide](knowledge_base/label-printer.md#blank-labels)

**What details are required in a workplace maintenance ticket?**

> Include the asset ID, location, time the problem was observed, symptom or error message, and the checks already performed when opening a workplace maintenance ticket.

[Source for this answer in the ticket guide](knowledge_base/maintenance-tickets.md#required-ticket-details)

**What is the elevator inspection interval?**

> I couldn't find enough information in the maintenance knowledge base to answer that question.

The retrieved passages are still visible so the reviewer can inspect what was considered.

## Verify and review

```sh
python -m unittest discover -s tests -v
```

The tests use real ChromaDB and simulated Gemini HTTP responses, so they run without an API key. They cover index creation and reuse, retrieval, grounded answer verification, abstention, API quota handling, and the Streamlit answer display. With a key configured, use the sample questions above to check the live integration.

Read [Design notes](docs/design-notes.md) for assumptions, trade-offs, and production improvements.
