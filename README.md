# What Would Lee Kuan Yew Do?

A Python retrieval-augmented generation (RAG) chatbot prototype for the 99 Group AI Aptitude Challenge. It produces a disclosed educational simulation inspired by historical perspectives, rather than claiming to be Lee Kuan Yew or to reproduce authentic quotations.

## Features

- Source summaries with document IDs, titles, dates, source types and URLs.
- Token-aware chunking (200 tokens, overlap 40), normalized 384-dimensional all-MiniLM-L6-v2 embeddings and FAISS exact inner-product search.
- Gemini generation with persona and evidence instructions, similarity filtering, abstention without generation, and citation ID checks.
- Streamlit live question answering and a clearly labeled recorded demo available without API credentials.

## Run locally

Use Python 3.11 in a clean environment:

```bash
python -m venv .venv
# Activate the environment (Windows PowerShell: .venv\Scripts\Activate.ps1)
pip install -r requirements.txt
streamlit run app.py
```

Recorded demo is the default and does not need a model download or API key at runtime. For live mode, enter your own Gemini API key in the sidebar, or configure the environment variable `GEMINI_API_KEY` or Streamlit secrets. Select a model ID available to your project. The default is `gemini-3-flash-preview`, used in the successful notebook experiments. Never commit keys. Live retrieval downloads the embedding model on first use. API access and model availability depend on the provider.

## Deploy

Create a Streamlit Community Cloud app from this repository, branch `main`, entry point `app.py`. The recorded demo can operate without a configured secret. For live generation, use a user-supplied key or optionally set `GEMINI_API_KEY` in the hosting secrets (be aware of public usage against shared quotas). Deployment and live execution of this wrapper have not yet been verified.

## Observed notebook results

| Metric | Initial retrieval K=3 | Selected K=2 |
|---|---:|---:|
| Hit Rate | 100% | 100% |
| Mean precision | 50% | 68.75% |
| Mean recall | 100% | 100% |
| MRR | 1.0 | 1.0 |
| Retrieval abstention accuracy | 100% | 100% |

Threshold 0.20; eight in-domain and two out-of-domain manually annotated validation queries. Precision is calculated over returned unique documents, not a fixed K denominator. Twenty-four configurations were compared on this validation set, not a held-out test set. The selected K=2 prioritizes recall; K=1 had higher harmonic aggregate F1 (89.66% vs 81.48%).

On four repeated development questions using K=3, RAG v2 reduced supplied context chunks from 12 to 8 and API calls from 4 to 3. Observed mean latency decreased from 6.479 to 3.999 seconds; single runs are not a reliable speed benchmark. The recipe query abstained without an API call. All v2 citation checks passed (three responses with valid IDs and one citation-free abstention); this is not a factual accuracy score.

## Evidence and reproducibility

- [Development notebook](notebooks/Lee_Kuan_Yew_RAG_Chatbot.ipynb): actual development code, cell outputs cleared for public sharing. Some later API experiments may fail; successful outputs are preserved separately.
- [Initial responses](outputs/initial_chatbot_results.json) and [improved responses](outputs/improved_chatbot_results.json): actual observed notebook answers, not manually rewritten.
- [Final retrieval configuration](evaluation/final_configuration.json), [query results](evaluation/final_retrieval_results.csv), [parameter experiments](evaluation/parameter_experiments.csv).
- [Architecture](docs/architecture.md) and [development reflection](docs/development-reflection.md).
- [Baseline attempt](evaluation/generation_comparison.json): incomplete due to API restrictions; no comparison scores are claimed.

## Limitations

The corpus consists of nine short historical summaries, not complete speeches, articles or memoirs. The memoir entry is bibliographic only. Source links and summaries need further provenance review. The application does not fine-tune a model. Citation checks do not establish factual correctness, similarity thresholds are corpus-specific, and the recorded demo uses the earlier K=3 configuration rather than the selected K=2 live setting. The app is a prototype adapted from the tested notebook; live deployment remains unverified. Development was human–AI assisted.

## Wrapper smoke tests

Four offline unit tests passed: grouped citation parsing, invalid citation detection, API-free abstention, and mocked generation. Python syntax checks passed. These are not live Gemini or Streamlit integration tests. Run with `python -m unittest discover -s tests -v`.
