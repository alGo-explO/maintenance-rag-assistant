# Design notes

## Assumptions

- The assistant answers one English-language maintenance question at a time. The bundled documents describe fictional equipment and are the authoritative source for the demo.
- The library is small, fits on local disk, and changes when the repository is updated. Markdown headings already separate issues and procedures, so a short section is the retrieval unit.
- The deployment owner supplies a Gemini API key. Gemini receives the question for embedding and receives the question and retrieved passages for generation. The project uses synthetic documents so reviewers can inspect all evidence.

## Trade-offs

- Section-based chunking keeps conditions and troubleshooting steps together. It requires short, well-structured documents. Oversized sections fail with an edit instruction so ingestion cannot silently omit text.
- Local ChromaDB keeps deployment to one app and avoids managing a database service. A new or recycled app instance may need to rebuild the index. Versioned collections prevent obsolete passages from appearing after a document edit, but older collections stay on disk.
- Retrieving four candidates keeps the Gemini context small. Cosine similarity ranks candidates and is displayed for inspection. Gemini decides if the passages answer the question because there is no calibrated similarity threshold for this corpus.
- Verbatim full paragraphs keep every displayed claim traceable to a retrieved source. They may be longer than needed and can only combine existing evidence by ordering excerpts. Exact matching verifies provenance, while judging relevance, completeness, and applicability still depends on retrieval and Gemini.

## Production improvements

1. Evaluate paraphrases, equipment-name collisions, multi-section questions, and questions with missing evidence using reviewed expected answers. Track retrieval recall at the chosen depth, answer accuracy, and unsupported answers.
2. Maintain a versioned corpus of approved procedures, with equipment and revision metadata. Evaluate filtering by asset and combining vector retrieval with keyword search for model identifiers and error codes.
3. Move indexing outside the web request path. Use a shared Chroma service or managed vector store, incrementally update changed sources, and make a new index active only after ingestion succeeds.
4. Add user access controls, per-user rate limits, latency and quota monitoring, and an escalation path for cases requiring a technician. Review which content can be sent to the model before using real maintenance records.
