# `rag/` – TF‑IDF Retrieval Layer

This folder contains the code that **reads the markdown docs** and lets the agent
retrieve relevant chunks using TF‑IDF.  
In practice: This is the person responsible for the RAG part in terms of documents.

The main file is:

- `retrieval.py` – defines:
  - a `Chunk` dataclass,
  - a `TFIDFRetriever` class with helper methods.

Below is a **line‑by‑line style walkthrough** of the code.


## 1. Imports & header

```python
1  """TF-IDF based retrieval for RAG."""
2  import re
3  from pathlib import Path
4  from dataclasses import dataclass
5  from typing import Optional
6  import numpy as np
7  from sklearn.feature_extraction.text import TfidfVectorizer
8  from sklearn.metrics.pairwise import cosine_similarity
```

- Line 1: module docstring – simple description of what this file does.
- Line 2: `re` for splitting text by headers/paragraphs.
- Line 3: `Path` to work with filesystem paths nicely.
- Line 4: `dataclass` to define a simple data container (`Chunk`).
- Line 5: `Optional` type hint (may be `None`).
- Line 6: `numpy` for numeric arrays and sorting (`argsort`).
- Lines 7–8: TF‑IDF vectorizer and cosine similarity from scikit‑learn.


## 2. `Chunk` dataclass

```python
11 @dataclass
12 class Chunk:
13     """A document chunk."""
14     id: str
15     content: str
16     source: str
17     score: float = 0.0
```

- `Chunk` represents **one piece of text** that we can return to the agent.
- Fields:
  - `id`: unique identifier (usually `"{source}:{i}"`).
  - `content`: the actual text of the chunk (paragraph / section).
  - `source`: filename stem (e.g. `"product_policy"`).
  - `score`: relevance score (cosine similarity), default `0.0` until we compute it.


## 3. `TFIDFRetriever` class

```python
20 class TFIDFRetriever:
21     """TF-IDF based document retriever."""
```

This class builds a TF‑IDF index over all markdown docs and lets you call `retrieve()`.


### 3.1 `__init__`

```python
23     def __init__(self, docs_dir: str | Path):
24         self.docs_dir = Path(docs_dir)
25         self.chunks: list[Chunk] = []
26         self.vectorizer: Optional[TfidfVectorizer] = None
27         self.tfidf_matrix = None
28         self._load_documents()
29         self._build_index()
```

- Line 23: constructor takes `docs_dir` (string or `Path`).
- Line 24: convert to `Path` for convenience.
- Line 25: initialise an empty list to store all `Chunk` objects.
- Line 26: placeholder for `TfidfVectorizer` (will be created later).
- Line 27: placeholder for the sparse TF‑IDF matrix.
- Line 28: immediately load and chunk all documents.
- Line 29: build the TF‑IDF index from the loaded chunks.


### 3.2 `_load_documents`

```python
31     def _load_documents(self):
32         """Load and chunk documents from docs directory."""
33         if not self.docs_dir.exists():
34             raise FileNotFoundError(f"Docs directory not found: {self.docs_dir}")
```

- Checks if the directory exists.
- If not, raises a clear error – this will help you understand if the path is wrong.

```python
36         for doc_path in self.docs_dir.glob("*.md"):
37             content = doc_path.read_text(encoding="utf-8")
38             source = doc_path.stem  # filename without extension
40             chunks = self._chunk_document(content, source)
41             self.chunks.extend(chunks)
```

- Line 36: loop over all `*.md` files.
- Line 37: read the entire file as text.
- Line 38: `stem` is the filename without `.md`, used as `source`.
- Lines 40–41: split the document into chunks and add them to `self.chunks`.


### 3.3 `_chunk_document`

```python
44     def _chunk_document(self, content: str, source: str) -> list[Chunk]:
45         """Split document into chunks."""
46         chunks = []
48         sections = re.split(r'\n(?=##?\s)', content)
```

- Creates an empty `chunks` list.
- Uses regex to split by markdown headers:
  - a newline followed by `#` or `##` + whitespace.
  - This roughly separates sections.

```python
51         for i, section in enumerate(sections):
52             section = section.strip()
53             if not section:
54                 continue
56             paragraphs = self._split_into_paragraphs(section)
```

- Loop through each section.
- `strip()` to remove whitespace.
- Skip empty sections.
- Split each section further into paragraphs so they don’t become too long.

```python
59             for j, para in enumerate(paragraphs):
60                 para = para.strip()
61                 if not para:
62                     continue
64                 chunk_id = f"{source}:{i}_{j}"
66                 chunks.append(Chunk(
67                     id=chunk_id,
68                     content=para,
69                     source=source
70                 ))
```

- Inner loop over paragraphs.
- Skip empty ones.
- Build a unique `chunk_id` using `source`, outer index `i`, inner index `j`.
- Construct a `Chunk` with `id`, `content`, and `source`.
- Append it to the `chunks` list.

```python
71         return chunks
```

- Return all chunks created from this document.


### 3.4 `_split_into_paragraphs`

```python
73     def _split_into_paragraphs(self, text: str, max_length: int = 500) -> list[str]:
74         """Split text into paragraphs, keeping them under max_length."""
75         parts = re.split(r'\n\n+', text)
77         paragraphs = []
78         current = ""
```

- Splits on **double newlines** (blank lines) to get rough paragraphs.
- `paragraphs` will hold the result.
- `current` accumulates text until it becomes too long.

```python
81         for part in parts:
82             part = part.strip()
83             if not part:
84                 continue
```

- Iterate over each part.
- Trim whitespace and skip empty pieces.

```python
86             if len(current) + len(part) < max_length:
87                 current = current + "\n\n" + part if current else part
88             else:
89                 if current:
90                     paragraphs.append(current)
91                 current = part
```

- If adding `part` would not exceed `max_length`, append it to `current`.
- Otherwise:
  - push `current` as a finished paragraph (if not empty),
  - start a new `current` with `part`.

```python
93         if current:
94             paragraphs.append(current)
96         return paragraphs
```

- After the loop, if there is leftover text in `current`, add it.
- Return the final list of paragraphs.


### 3.5 `_build_index`

```python
98     def _build_index(self):
99         """Build TF-IDF index."""
100        if not self.chunks:
101            return
```

- If there are no chunks (no docs), just return – nothing to index.

```python
103        texts = [chunk.content for chunk in self.chunks]
104        self.vectorizer = TfidfVectorizer(
105            lowercase=True,
106            stop_words="english",
107            ngram_range=(1, 2),
108            max_features=5000
109        )
110        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
```

- Build a list of all chunk texts.
- Create a `TfidfVectorizer`:
  - lowercase everything,
  - remove English stop words,
  - use 1‑grams and 2‑grams,
  - cap features at 5000.
- Fit the vectorizer and store the TF‑IDF matrix.


### 3.6 `retrieve`

```python
112    def retrieve(self, query: str, top_k: int = 3) -> list[Chunk]:
113        """Retrieve top-k relevant chunks for a query."""
114        if not self.chunks or self.vectorizer is None:
115            return []
```

- Public method used by the agent.
- If there is no index, return an empty list.

```python
117        query_vec = self.vectorizer.transform([query])
121        similarities = cosine_similarity(query_vec, self.tfidf_matrix)[0]
```

- Transform the query into TF‑IDF space.
- Compute cosine similarity between query vector and all chunk vectors.

```python
123        top_indices = np.argsort(similarities)[::-1][:top_k]
126        results = []
127        for idx in top_indices:
128            chunk = self.chunks[idx]
129            chunk.score = float(similarities[idx])
130            if chunk.score > 0:  # Only include relevant chunks
131                results.append(Chunk(
132                    id=chunk.id,
133                    content=chunk.content,
134                    source=chunk.source,
135                    score=chunk.score
136                ))
138        return results
```

- Sort similarities descending using `np.argsort(...)[::-1]`.
- Keep only the top `top_k` indices.
- For each index:
  - read the corresponding `Chunk`,
  - set its `score`,
  - if `score > 0`, create a **new `Chunk`** object (immutable style)
    and append it to `results`.
- Return the list of top‑k relevant chunks.


### 3.7 Convenience getters

```python
140    def get_chunk_by_id(self, chunk_id: str) -> Optional[Chunk]:
141        """Get a specific chunk by ID."""
142        for chunk in self.chunks:
143            if chunk.id == chunk_id:
144                return chunk
145        return None
```

- Linear search over `self.chunks` to find a chunk with a given `id`.

```python
147    def get_all_chunks(self) -> list[Chunk]:
148        """Get all chunks."""
149        return self.chunks.copy()
```

- Returns a shallow copy of the list so external code can’t mutate internal state by mistake.

```python
151    def get_chunks_by_source(self, source: str) -> list[Chunk]:
152        """Get all chunks from a specific source."""
153        return [c for c in self.chunks if c.source == source]
```

- Returns all chunks that came from a given markdown file (by `source` name).


## 4. How the agent uses this retriever

In `graph_hybrid.py`:

- The agent initialises:

  ```python
  self.retriever = TFIDFRetriever(docs_dir)
  ```

- The `_retriever_node` calls:

  ```python
  chunks = self.retriever.retrieve(question, top_k=5)
  ```

- Then passes these chunks forward to:
  - the constraint extractor,
  - and the final synthesizer.

So this file is **clean, self‑contained retrieval logic** that a junior dev can easily understand and modify.
