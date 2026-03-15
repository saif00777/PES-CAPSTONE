import json
import os
import re
import threading
import time
from difflib import SequenceMatcher
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv(encoding="utf-8-sig")

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
MISTRAL_CHAT_MODEL = os.getenv("MISTRAL_CHAT_MODEL", "mistral-small-latest")
MISTRAL_EMBED_MODEL = os.getenv("MISTRAL_EMBED_MODEL", "mistral-embed")
DATA_FILE = os.getenv("DATA_FILE", "../Sample - Superstore.xlsx")
SCHEMA_TOP_N = int(os.getenv("SCHEMA_TOP_N", "8"))
SQL_MAX_ROWS = int(os.getenv("SQL_MAX_ROWS", "200"))
RESULT_PREVIEW_ROWS = int(os.getenv("RESULT_PREVIEW_ROWS", "40"))
SQL_CACHE_FILE = os.getenv("SQL_CACHE_FILE", "./sql_cache.json")
SQL_CACHE_MAX_ENTRIES = int(os.getenv("SQL_CACHE_MAX_ENTRIES", "500"))
SQL_CACHE_MIN_SIMILARITY = float(os.getenv("SQL_CACHE_MIN_SIMILARITY", "0.90"))
SQL_CACHE_ENABLED = os.getenv("SQL_CACHE_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
ENTITY_MATCH_MIN_SIMILARITY = float(os.getenv("ENTITY_MATCH_MIN_SIMILARITY", "0.75"))
ENTITY_EMBED_MAX_CANDIDATES = int(os.getenv("ENTITY_EMBED_MAX_CANDIDATES", "32"))
ENTITY_MAX_TARGET_COLS = int(os.getenv("ENTITY_MAX_TARGET_COLS", "6"))
MISTRAL_MAX_RETRIES = int(os.getenv("MISTRAL_MAX_RETRIES", "3"))
MISTRAL_RETRY_BASE_SECONDS = float(os.getenv("MISTRAL_RETRY_BASE_SECONDS", "1.0"))
ENTITY_LEXICAL_MIN_SCORE = float(os.getenv("ENTITY_LEXICAL_MIN_SCORE", "0.25"))

MISTRAL_BASE_URL = "https://api.mistral.ai/v1"


class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None


class ValidateQuestionRequest(BaseModel):
    question: str
    use_cache: bool = False


class ValidateSqlRequest(BaseModel):
    sql: str


class TokenUsage(BaseModel):
    request_prompt_tokens: int
    request_completion_tokens: int
    request_total_tokens: int
    cumulative_prompt_tokens: int
    cumulative_completion_tokens: int
    cumulative_total_tokens: int


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]
    token_usage: TokenUsage
    requires_followup: bool = False
    followup_question: str | None = None
    followup_options: list[str] | None = None


class MistralClient:
    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("MISTRAL_API_KEY is missing. Set it in backend/.env")
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _usage_from_payload(payload: dict[str, Any]) -> dict[str, int]:
        usage = payload.get("usage", {})
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        completion = int(usage.get("completion_tokens", 0) or 0)
        total = int(usage.get("total_tokens", 0) or 0)
        if total == 0 and (prompt or completion):
            total = prompt + completion
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
        }

    def _post_with_retry(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        url = f"{MISTRAL_BASE_URL}/{endpoint}"

        for attempt in range(MISTRAL_MAX_RETRIES + 1):
            try:
                response = requests.post(
                    url,
                    headers=self.headers,
                    json=payload,
                    timeout=90,
                )
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt < MISTRAL_MAX_RETRIES:
                        retry_after = response.headers.get("Retry-After")
                        if retry_after is not None:
                            try:
                                wait_seconds = float(retry_after)
                            except ValueError:
                                wait_seconds = MISTRAL_RETRY_BASE_SECONDS * (2**attempt)
                        else:
                            wait_seconds = MISTRAL_RETRY_BASE_SECONDS * (2**attempt)
                        time.sleep(max(0.1, wait_seconds))
                        continue
                response.raise_for_status()
                return response.json()
            except requests.RequestException as e:
                last_error = e
                if attempt >= MISTRAL_MAX_RETRIES:
                    raise
                time.sleep(max(0.1, MISTRAL_RETRY_BASE_SECONDS * (2**attempt)))

        if last_error is not None:
            raise last_error
        raise RuntimeError("Unexpected error while calling Mistral API")

    def embed(self, texts: list[str], model: str) -> tuple[np.ndarray, dict[str, int]]:
        if not texts:
            return np.empty((0, 0), dtype=np.float32), {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }

        payload = {"model": model, "input": texts}
        body = self._post_with_retry("embeddings", payload)
        rows = body.get("data", [])
        vectors = [item["embedding"] for item in rows]
        if len(vectors) != len(texts):
            raise RuntimeError("Embedding API returned unexpected vector count")

        return np.array(vectors, dtype=np.float32), self._usage_from_payload(body)

    def chat(
        self,
        model: str,
        system: str,
        user: str,
        temperature: float = 0.0,
    ) -> tuple[str, dict[str, int]]:
        payload = {
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }

        body = self._post_with_retry("chat/completions", payload)
        choices = body.get("choices", [])
        if not choices:
            return "No response generated.", self._usage_from_payload(body)

        text = choices[0]["message"]["content"].strip()
        return text, self._usage_from_payload(body)


class TokenTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._totals = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    def add(self, usage: dict[str, int]) -> None:
        with self._lock:
            self._totals["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
            self._totals["completion_tokens"] += int(usage.get("completion_tokens", 0))
            self._totals["total_tokens"] += int(usage.get("total_tokens", 0))

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._totals)


@dataclass
class ConversationState:
    pending_clarification: dict[str, Any] | None = None
    recent_turns: list[dict[str, str]] = field(default_factory=list)
    last_entity_resolutions: list[dict[str, Any]] = field(default_factory=list)
    last_rank_intent: dict[str, Any] | None = None


class ConversationMemory:
    def __init__(self, max_turns: int = 20) -> None:
        self._lock = threading.Lock()
        self._states: dict[str, ConversationState] = {}
        self._max_turns = max_turns

    def _ensure_state(self, session_id: str) -> ConversationState:
        if session_id not in self._states:
            self._states[session_id] = ConversationState()
        return self._states[session_id]

    def get_pending(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            state = self._states.get(session_id)
            if state is None:
                return None
            if state.pending_clarification is None:
                return None
            return dict(state.pending_clarification)

    def set_pending(self, session_id: str, payload: dict[str, Any]) -> None:
        with self._lock:
            state = self._ensure_state(session_id)
            state.pending_clarification = dict(payload)

    def clear_pending(self, session_id: str) -> None:
        with self._lock:
            state = self._states.get(session_id)
            if state is not None:
                state.pending_clarification = None

    def add_turn(self, session_id: str, role: str, text: str) -> None:
        with self._lock:
            state = self._ensure_state(session_id)
            state.recent_turns.append({"role": role, "text": text})
            if len(state.recent_turns) > self._max_turns:
                state.recent_turns = state.recent_turns[-self._max_turns :]

    def get_last_entities(self, session_id: str) -> list[dict[str, Any]] | None:
        with self._lock:
            state = self._states.get(session_id)
            if state is None or not state.last_entity_resolutions:
                return None
            return [dict(item) for item in state.last_entity_resolutions]

    def set_last_entities(self, session_id: str, resolutions: list[dict[str, Any]]) -> None:
        with self._lock:
            state = self._ensure_state(session_id)
            state.last_entity_resolutions = [dict(item) for item in resolutions]

    def clear_last_entities(self, session_id: str) -> None:
        with self._lock:
            state = self._states.get(session_id)
            if state is not None:
                state.last_entity_resolutions = []

    def get_last_rank_intent(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            state = self._states.get(session_id)
            if state is None or state.last_rank_intent is None:
                return None
            return dict(state.last_rank_intent)

    def set_last_rank_intent(self, session_id: str, payload: dict[str, Any]) -> None:
        with self._lock:
            state = self._ensure_state(session_id)
            state.last_rank_intent = dict(payload)

    def clear_last_rank_intent(self, session_id: str) -> None:
        with self._lock:
            state = self._states.get(session_id)
            if state is not None:
                state.last_rank_intent = None


class SqlCache:
    def __init__(self, cache_file: Path, max_entries: int) -> None:
        self._path = cache_file
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return

        try:
            raw = self._path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
        except Exception:
            self._data = {}
            self._vectors = {}
            return

        normalized: dict[str, dict[str, Any]] = {}

        if isinstance(parsed, dict):
            for key, value in parsed.items():
                k = str(key)

                # Backward compatibility: old format {pattern_key: "SQL"}
                if isinstance(value, str):
                    normalized[k] = {
                        "sql": value,
                        "question_pattern": k,
                    }
                    continue

                if isinstance(value, dict):
                    sql = value.get("sql")
                    if not isinstance(sql, str):
                        continue

                    entry: dict[str, Any] = {
                        "sql": sql,
                        "question_pattern": str(value.get("question_pattern", k)),
                    }

                    emb = value.get("question_embedding")
                    if isinstance(emb, list) and emb:
                        cleaned: list[float] = []
                        for x in emb:
                            if isinstance(x, (int, float)):
                                cleaned.append(float(x))
                        if cleaned:
                            entry["question_embedding"] = cleaned

                    normalized[k] = entry

        self._data = normalized
        self._rebuild_vectors()

    def _rebuild_vectors(self) -> None:
        self._vectors = {}
        for key, entry in self._data.items():
            emb = entry.get("question_embedding")
            if isinstance(emb, list) and emb:
                self._vectors[key] = np.array(emb, dtype=np.float32)

    def _persist(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._data, ensure_ascii=True, indent=2), encoding="utf-8")

    def get_exact(self, key: str) -> tuple[str, str] | None:
        with self._lock:
            entry = self._data.get(key)
            if not entry:
                return None
            return key, str(entry["sql"])

    def get_semantic(
        self,
        question_vector: np.ndarray,
        min_similarity: float,
    ) -> tuple[str, str, float] | None:
        with self._lock:
            if not self._vectors:
                return None

            q = question_vector.astype(np.float32)
            q_norm = float(np.linalg.norm(q)) + 1e-12

            best_key = ""
            best_score = -1.0

            for key, vec in self._vectors.items():
                if vec.shape != q.shape:
                    continue

                score = float(np.dot(vec, q) / ((float(np.linalg.norm(vec)) + 1e-12) * q_norm))
                if score > best_score:
                    best_score = score
                    best_key = key

            if best_key and best_score >= min_similarity:
                entry = self._data.get(best_key)
                if entry and isinstance(entry.get("sql"), str):
                    return best_key, str(entry["sql"]), best_score

            return None

    def has_embedding(self, key: str) -> bool:
        with self._lock:
            return key in self._vectors

    def set_embedding(self, key: str, question_embedding: np.ndarray) -> None:
        with self._lock:
            entry = self._data.get(key)
            if not entry:
                return
            vec = question_embedding.astype(np.float32)
            entry["question_embedding"] = [float(x) for x in vec.tolist()]
            self._vectors[key] = vec
            self._persist()

    def set(
        self,
        key: str,
        sql: str,
        question_pattern: str,
        question_embedding: np.ndarray | None,
    ) -> None:
        with self._lock:
            # Refresh insertion order on overwrite.
            if key in self._data:
                self._data.pop(key, None)
                self._vectors.pop(key, None)

            entry: dict[str, Any] = {
                "sql": str(sql),
                "question_pattern": str(question_pattern),
            }

            if question_embedding is not None:
                emb = question_embedding.astype(np.float32).tolist()
                entry["question_embedding"] = [float(x) for x in emb]
                self._vectors[key] = question_embedding.astype(np.float32)

            self._data[key] = entry

            while len(self._data) > self._max_entries:
                oldest = next(iter(self._data))
                self._data.pop(oldest, None)
                self._vectors.pop(oldest, None)

            self._persist()

    def delete(self, key: str) -> None:
        with self._lock:
            removed = self._data.pop(key, None)
            self._vectors.pop(key, None)
            if removed is not None:
                self._persist()


class SalesHybridAnalyzer:
    def __init__(
        self,
        data_path: str,
        mistral: MistralClient,
        token_tracker: TokenTracker,
        sql_cache: SqlCache,
        conversation_memory: ConversationMemory,
    ):
        self.data_path = Path(data_path)
        self.mistral = mistral
        self.token_tracker = token_tracker
        self.sql_cache = sql_cache
        self.conversation_memory = conversation_memory

        self.df = self._load_dataframe(self.data_path)
        self.sql_df, self.sql_to_original = self._build_sql_dataframe(self.df)
        self.numeric_columns = [
            col for col in self.sql_df.columns if pd.api.types.is_numeric_dtype(self.sql_df[col])
        ]
        self.categorical_columns = self._get_categorical_columns()
        (
            self.entity_values_by_col,
            self.entity_lookup_by_col,
        ) = self._build_entity_indices(self.categorical_columns)
        self.entity_entries = self._build_entity_entries()
        self.schema_text_full = self._build_schema_text(self.sql_df.columns.tolist())
        self.column_docs = self._build_column_docs()
        self.column_embeddings = np.empty((0, 0), dtype=np.float32)
        self._column_embeddings_lock = threading.Lock()

        self.conn = duckdb.connect(database=":memory:")
        self.conn.register("sales", self.sql_df)

    def _load_dataframe(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path.resolve()}")

        suffix = path.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(path, encoding="utf-8-sig")
        elif suffix in {".xlsx", ".xlsm", ".xltx", ".xltm"}:
            df = pd.read_excel(path)
        else:
            raise ValueError("Unsupported file type. Use CSV or XLSX.")

        df.columns = [str(c).strip() for c in df.columns]
        return df

    @staticmethod
    def _normalize_identifier(name: str) -> str:
        base = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower())
        base = re.sub(r"_+", "_", base).strip("_")
        if not base:
            base = "col"
        if base[0].isdigit():
            base = f"c_{base}"
        return base

    def _build_sql_dataframe(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
        used: set[str] = set()
        sql_columns: list[str] = []
        sql_to_original: dict[str, str] = {}

        for original in df.columns:
            base = self._normalize_identifier(original)
            candidate = base
            i = 2
            while candidate in used:
                candidate = f"{base}_{i}"
                i += 1
            used.add(candidate)
            sql_columns.append(candidate)
            sql_to_original[candidate] = original

        sql_df = df.copy()
        sql_df.columns = sql_columns

        for col in sql_df.columns:
            if "date" in col:
                sql_df[col] = pd.to_datetime(sql_df[col], errors="coerce")

        return sql_df, sql_to_original

    def _build_schema_text(self, columns: list[str]) -> str:
        lines = []
        for col in columns:
            dtype = str(self.sql_df[col].dtype)
            non_null = int(self.sql_df[col].notna().sum())
            original = self.sql_to_original.get(col, col)
            lines.append(f"- {col} (original: {original}, dtype: {dtype}, non_null: {non_null})")
        return "\n".join(lines)

    def _build_column_docs(self) -> list[str]:
        docs: list[str] = []
        for col in self.sql_df.columns:
            original = self.sql_to_original[col]
            dtype = str(self.sql_df[col].dtype)
            sample_values = [str(v) for v in self.sql_df[col].dropna().head(3).tolist()]
            sample_block = ", ".join(sample_values) if sample_values else "none"
            docs.append(
                f"sql column: {col}; original column: {original}; dtype: {dtype}; samples: {sample_block}"
            )
        return docs

    def _build_column_embeddings(self, docs: list[str]) -> np.ndarray:
        vectors, _ = self.mistral.embed(docs, MISTRAL_EMBED_MODEL)
        return vectors

    def _ensure_column_embeddings(self, request_usage: dict[str, int]) -> np.ndarray:
        if self.column_embeddings.size != 0:
            return self.column_embeddings
        with self._column_embeddings_lock:
            if self.column_embeddings.size == 0:
                vectors, usage = self.mistral.embed(self.column_docs, MISTRAL_EMBED_MODEL)
                self._add_usage(request_usage, usage)
                self.column_embeddings = vectors
        return self.column_embeddings

    def _build_unique_values(self, sql_col: str | None) -> list[str]:
        if sql_col is None or sql_col not in self.sql_df.columns:
            return []
        series = self.sql_df[sql_col].dropna().astype(str).str.strip()
        values = sorted({v for v in series.tolist() if v})
        return values

    def _build_value_embeddings(self, sql_col: str | None) -> tuple[list[str], np.ndarray]:
        if sql_col is None or sql_col not in self.sql_df.columns:
            return [], np.empty((0, 0), dtype=np.float32)

        series = self.sql_df[sql_col].dropna().astype(str).str.strip()
        values = sorted({v for v in series.tolist() if v})
        if not values:
            return [], np.empty((0, 0), dtype=np.float32)

        batch_size = 64
        vectors: list[np.ndarray] = []
        for i in range(0, len(values), batch_size):
            batch = values[i : i + batch_size]
            emb, _ = self.mistral.embed(batch, MISTRAL_EMBED_MODEL)
            vectors.append(emb)
        return values, np.vstack(vectors)

    def _get_categorical_columns(self) -> list[str]:
        categorical: list[str] = []
        for col in self.sql_df.columns:
            if col in self.numeric_columns:
                continue
            if pd.api.types.is_datetime64_any_dtype(self.sql_df[col]):
                continue
            categorical.append(col)
        return categorical

    def _build_entity_indices(
        self,
        categorical_cols: list[str],
    ) -> tuple[dict[str, list[str]], dict[str, dict[str, str]]]:
        values_by_col: dict[str, list[str]] = {}
        lookup_by_col: dict[str, dict[str, str]] = {}

        for col in categorical_cols:
            values = self._build_unique_values(col)
            if not values:
                continue

            values_by_col[col] = values
            lookup_by_col[col] = {self._normalize_match_text(v): v for v in values}

        return values_by_col, lookup_by_col

    def _build_entity_entries(self) -> list[dict[str, str]]:
        entries: list[dict[str, str]] = []
        for col, values in self.entity_values_by_col.items():
            for value in values:
                entries.append(
                    {
                        "column": col,
                        "value": value,
                        "norm": self._normalize_match_text(value),
                    }
                )
        return entries

    @staticmethod
    def _cosine_top_k(matrix: np.ndarray, vector: np.ndarray, k: int) -> list[int]:
        if matrix.size == 0:
            return []
        vec_norm = np.linalg.norm(vector) + 1e-12
        mat_norm = np.linalg.norm(matrix, axis=1) + 1e-12
        sims = (matrix @ vector) / (mat_norm * vec_norm)
        k = max(1, min(k, len(sims)))
        idx = np.argsort(sims)[-k:][::-1]
        return [int(i) for i in idx]

    @staticmethod
    def _pattern_key(question: str) -> str:
        q = question.strip().lower()
        q = re.sub(r"'[^']*'|\"[^\"]*\"", " <str> ", q)
        q = re.sub(r"\b\d+(?:\.\d+)?\b", " <num> ", q)
        q = re.sub(r"[^a-z0-9<> ]+", " ", q)
        q = re.sub(r"\s+", " ", q).strip()
        return q

    @staticmethod
    def _singularize_word(word: str) -> str:
        if len(word) > 4 and word.endswith("ies"):
            return word[:-3] + "y"
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            return word[:-1]
        return word

    def _normalize_singular_phrase(self, text: str) -> str:
        norm = self._normalize_match_text(text)
        words = [self._singularize_word(w) for w in norm.split()]
        return " ".join(words).strip()

    @staticmethod
    def _normalize_match_text(text: str) -> str:
        norm = re.sub(r"[^a-z0-9]+", " ", str(text).strip().lower())
        return re.sub(r"\s+", " ", norm).strip()

    @staticmethod
    def _contains_phrase(haystack: str, phrase: str) -> bool:
        if not phrase:
            return False
        return f" {phrase} " in f" {haystack} "

    @staticmethod
    def _extract_entity_candidates(question: str) -> list[dict[str, str]]:
        candidates: list[dict[str, str]] = []
        cleaned = question.strip().rstrip("?.! ")
        for m in re.finditer(
            r"\b(in|for|from|of|at)\s+([A-Za-z][A-Za-z0-9\s\.\-']{1,80}?)(?=$|[?!.,])",
            question,
            flags=re.IGNORECASE,
        ):
            prep = m.group(1).lower().strip()
            phrase = m.group(2).strip(" '\".-")
            phrase = re.split(
                r"\b(by|with|where|that|which|and|or)\b",
                phrase,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip()
            if not phrase:
                continue
            if len(phrase.split()) > 6:
                continue
            candidates.append({"preposition": prep, "phrase": phrase})

        # Fallback for implicit filters like "profit houston" (missing preposition).
        implicit = re.search(
            r"\b(?:profit|sales|quantity|discount)\s+([A-Za-z][A-Za-z0-9\s\.\-']{1,40})$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if implicit:
            phrase = implicit.group(1).strip(" '\".-")
            if phrase and len(phrase.split()) <= 4:
                candidates.append({"preposition": "implicit", "phrase": phrase})

        # Phrase-level product/category style candidate:
        # e.g. "how many ultra door push plat sold"
        sold_phrase = re.search(
            r"\b(?:how\s+(?:many|much)\s+)?([A-Za-z][A-Za-z0-9\s\.\-']{2,80}?)\s+(?:sold|sales|sale)\b",
            cleaned,
            flags=re.IGNORECASE,
        )
        if sold_phrase:
            phrase = sold_phrase.group(1).strip(" '\".-")
            phrase = re.sub(r"\b(?:in total|total)\b", "", phrase, flags=re.IGNORECASE).strip()
            if phrase and len(phrase.split()) <= 8:
                candidates.append({"preposition": "phrase", "phrase": phrase})

        # Free-text categorical candidates (e.g. "how many binders sold in total").
        # Excludes common intent/metric words to avoid noisy matches.
        stop = {
            "what",
            "whats",
            "which",
            "who",
            "where",
            "when",
            "why",
            "how",
            "many",
            "much",
            "is",
            "are",
            "was",
            "were",
            "be",
            "the",
            "a",
            "an",
            "this",
            "that",
            "these",
            "those",
            "it",
            "its",
            "total",
            "count",
            "show",
            "list",
            "give",
            "me",
            "tell",
            "please",
            "all",
            "top",
            "bottom",
            "highest",
            "lowest",
            "profit",
            "sales",
            "sale",
            "quantity",
            "discount",
            "sold",
            "in",
            "for",
            "from",
            "of",
            "at",
            "by",
            "to",
            "on",
        }
        has_phrase_candidate = any(c.get("preposition") in {"phrase"} for c in candidates)
        if not has_phrase_candidate:
            for w in re.findall(r"[A-Za-z][A-Za-z0-9\-']{2,}", cleaned):
                lw = w.lower().strip()
                if lw in stop:
                    continue
                candidates.append({"preposition": "token", "phrase": w})

        # De-duplicate by normalized phrase.
        dedup: list[dict[str, str]] = []
        seen: set[str] = set()
        for c in candidates:
            key = re.sub(r"\s+", " ", c["phrase"].strip().lower())
            if not key or key in seen:
                continue
            seen.add(key)
            dedup.append(c)

        return dedup

    def _question_mentions_column(self, question: str, sql_col: str, original_col: str) -> bool:
        q_norm = self._normalize_match_text(question)
        sql_phrase = self._normalize_match_text(sql_col.replace("_", " "))
        original_phrase = self._normalize_match_text(original_col)
        q_singular = self._normalize_singular_phrase(question)
        sql_singular = self._normalize_singular_phrase(sql_col.replace("_", " "))
        original_singular = self._normalize_singular_phrase(original_col)
        return (
            self._contains_phrase(q_norm, sql_phrase)
            or self._contains_phrase(q_norm, original_phrase)
            or self._contains_phrase(q_singular, sql_singular)
            or self._contains_phrase(q_singular, original_singular)
        )

    def _required_columns_from_question(self, question: str) -> list[str]:
        required: list[str] = []
        for sql_col, original in self.sql_to_original.items():
            if self._question_mentions_column(question, sql_col, str(original)):
                required.append(sql_col)
        return required

    def _columns_mentioned_in_text(self, text: str) -> list[str]:
        matched: list[str] = []
        for sql_col, original in self.sql_to_original.items():
            if self._question_mentions_column(text, sql_col, str(original)):
                matched.append(sql_col)
        return matched

    def _resolve_metric_column(self, metric_phrase: str) -> str | None:
        phrase = self._normalize_match_text(metric_phrase)

        metric_aliases = [
            ("profit", "profit"),
            ("sales", "sales"),
            ("sale", "sales"),
            ("revenue", "sales"),
            ("quantity", "quantity"),
            ("qty", "quantity"),
            ("discount", "discount"),
        ]
        for alias, target in metric_aliases:
            if alias in phrase and target in self.sql_df.columns and target in self.numeric_columns:
                return target

        explicit = [c for c in self._columns_mentioned_in_text(metric_phrase) if c in self.numeric_columns]
        if explicit:
            return explicit[0]
        return None

    def _candidate_target_columns(self, question: str, preposition: str, phrase: str) -> list[str]:
        def ordered_categorical() -> list[str]:
            preferred = [
                "sub_category",
                "category",
                "product_name",
                "segment",
                "city",
                "state",
                "region",
                "country",
                "ship_mode",
                "customer_name",
            ]
            head = [c for c in preferred if c in self.entity_values_by_col]
            remaining = [
                c for c in self.categorical_columns if c in self.entity_values_by_col and c not in head
            ]

            # De-prioritize opaque identifier columns during fuzzy matching.
            remaining.sort(
                key=lambda c: (
                    1 if c.endswith("_id") else 0,
                    1 if c in {"order_id", "customer_id", "product_id"} else 0,
                )
            )
            return head + remaining

        # Prefer columns explicitly mentioned in the question (or in the phrase itself).
        explicit = [
            c
            for c in self._required_columns_from_question(question)
            if c in self.categorical_columns and c in self.entity_values_by_col
        ]
        if not explicit:
            explicit = [
                c
                for c in self._required_columns_from_question(phrase)
                if c in self.categorical_columns and c in self.entity_values_by_col
            ]
        if explicit:
            return list(dict.fromkeys(explicit))

        # For location-like prepositions, prioritize location columns first.
        location_cols = [
            c
            for c in ["city", "state", "region", "country", "postal_code"]
            if c in self.entity_values_by_col
        ]
        if preposition in {"in", "from", "at", "implicit"} and location_cols:
            remaining = [c for c in ordered_categorical() if c not in location_cols]
            ordered = location_cols + remaining
            return ordered[: max(1, ENTITY_MAX_TARGET_COLS)] if preposition != "token" else ordered

        # Product-like noun phrases (often from "how many <x> sold") should prefer
        # category taxonomy columns before individual product names.
        if preposition == "phrase":
            product_cols = [
                c for c in ["sub_category", "category", "product_name", "product_id"] if c in self.entity_values_by_col
            ]
            remaining = [c for c in ordered_categorical() if c not in product_cols]
            ordered = product_cols + remaining
            cap = max(max(1, ENTITY_MAX_TARGET_COLS), len(product_cols))
            return ordered[:cap]

        ordered = ordered_categorical()
        return ordered[: max(1, ENTITY_MAX_TARGET_COLS)] if preposition != "token" else ordered

    def _column_hint_label(self, sql_col: str) -> str:
        original = str(self.sql_to_original.get(sql_col, sql_col)).strip()
        # Keep hint simple for LLM parsing.
        return re.sub(r"\s+", " ", original).lower()

    @staticmethod
    def _token_overlap_score(a: str, b: str) -> float:
        ta = set(a.split())
        tb = set(b.split())
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def _shortlist_values(self, values: list[str], phrase: str, max_candidates: int) -> list[str]:
        if len(values) <= max_candidates:
            return values

        phrase_norm = self._normalize_match_text(phrase)
        scored: list[tuple[float, str]] = []
        for value in values:
            value_norm = self._normalize_match_text(value)
            ratio = SequenceMatcher(None, phrase_norm, value_norm).ratio()
            overlap = self._token_overlap_score(phrase_norm, value_norm)
            score = (0.7 * ratio) + (0.3 * overlap)
            scored.append((score, value))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [v for _, v in scored[:max_candidates]]

    def _find_best_entity_match(
        self,
        phrase: str,
        target_cols: list[str],
        request_usage: dict[str, int],
    ) -> tuple[str, str, float] | None:
        if not target_cols:
            return None

        phrase_norm = self._normalize_match_text(phrase)
        phrase_singular = self._normalize_singular_phrase(phrase_norm)

        # For single-word nouns, prioritize taxonomy columns to avoid
        # mapping generic terms (e.g. "chair") to a specific product name.
        if len(phrase_norm.split()) == 1:
            taxonomy_cols = [c for c in ["sub_category", "category", "segment"] if c in target_cols]
            for col in taxonomy_cols:
                lookup = self.entity_lookup_by_col.get(col, {})
                exact_taxonomy = lookup.get(phrase_norm)
                if exact_taxonomy is not None:
                    return col, exact_taxonomy, 1.0
                for norm_value, raw_value in lookup.items():
                    if self._normalize_singular_phrase(norm_value) == phrase_singular:
                        return col, raw_value, 0.995

        # Fast exact checks before embeddings.
        for col in target_cols:
            lookup = self.entity_lookup_by_col.get(col, {})
            exact = lookup.get(phrase_norm)
            if exact is not None:
                return col, exact, 1.0

        # Singular/plural tolerant exact pass (e.g. "chair" -> "Chairs").
        if phrase_singular:
            for col in target_cols:
                lookup = self.entity_lookup_by_col.get(col, {})
                for norm_value, raw_value in lookup.items():
                    if self._normalize_singular_phrase(norm_value) == phrase_singular:
                        return col, raw_value, 0.99

        target_set = set(target_cols)
        scoped = [e for e in self.entity_entries if e["column"] in target_set]
        if not scoped:
            return None

        scored_entries: list[tuple[float, dict[str, str]]] = []
        for e in scoped:
            score = (0.7 * SequenceMatcher(None, phrase_norm, e["norm"]).ratio()) + (
                0.3 * self._token_overlap_score(phrase_norm, e["norm"])
            )
            if score >= ENTITY_LEXICAL_MIN_SCORE:
                scored_entries.append((score, e))
        if not scored_entries:
            return None

        scored_entries.sort(key=lambda x: x[0], reverse=True)
        shortlist = [e for _, e in scored_entries[: max(8, ENTITY_EMBED_MAX_CANDIDATES)]]
        candidate_texts = [str(e["value"]) for e in shortlist]

        qvec, usage = self.mistral.embed([phrase], MISTRAL_EMBED_MODEL)
        self._add_usage(request_usage, usage)
        vec = qvec[0]

        cand_matrix, usage = self.mistral.embed(candidate_texts, MISTRAL_EMBED_MODEL)
        self._add_usage(request_usage, usage)
        idx = self._cosine_top_k(cand_matrix, vec, 1)
        if not idx:
            return None

        i = idx[0]
        selected = shortlist[i]
        cand_vec = cand_matrix[i]
        sim = float(np.dot(cand_vec, vec) / ((np.linalg.norm(cand_vec) + 1e-12) * (np.linalg.norm(vec) + 1e-12)))
        if sim >= ENTITY_MATCH_MIN_SIMILARITY:
            return str(selected["column"]), str(selected["value"]), sim
        return None

    def _resolve_entities(
        self,
        question: str,
        request_usage: dict[str, int],
    ) -> tuple[str, dict[str, Any] | None]:
        if not self.entity_values_by_col:
            return question, None

        candidates = self._extract_entity_candidates(question)
        if not candidates:
            return question, None

        rewritten = question
        resolutions: list[dict[str, Any]] = []

        # Prefer longer phrases first so we don't partially rewrite ("ultra")
        # when a better phrase candidate exists ("ultra door push plat").
        candidates_sorted = sorted(candidates, key=lambda x: len(str(x.get("phrase", "")).split()), reverse=True)

        for item in candidates_sorted:
            phrase = str(item.get("phrase", "")).strip()
            preposition = str(item.get("preposition", "")).strip().lower()
            if not phrase:
                continue

            # Skip metric-like tokens; they are not categorical filter values.
            if self._normalize_match_text(phrase) in {"sales", "profit", "quantity", "discount"}:
                continue

            targets = self._candidate_target_columns(rewritten, preposition, phrase)
            match = self._find_best_entity_match(phrase, targets, request_usage)
            if match is None:
                continue

            col, resolved_value, sim = match
            hint = self._column_hint_label(col)

            # Add column-aware rewrite so SQL generation uses the correct categorical column.
            if preposition in {"in", "from", "at", "implicit"}:
                replacement = f"in {hint} {resolved_value}"
            elif preposition in {"for", "of"}:
                replacement = f"{preposition} {hint} {resolved_value}"
            else:
                replacement = f"{hint} {resolved_value}"

            rewritten = re.sub(re.escape(phrase), replacement, rewritten, count=1, flags=re.IGNORECASE)
            resolutions.append(
                {
                    "input_value": phrase,
                    "resolved_value": resolved_value,
                    "column": col,
                    "original_column": str(self.sql_to_original.get(col, col)),
                    "similarity": round(sim, 4),
                }
            )

        if not resolutions:
            return question, None

        return rewritten, {
            "mode": "entity_resolution",
            "resolutions": resolutions,
            "rewritten_question": rewritten,
        }

    def _try_template_sql(self, question: str) -> str | None:
        q_norm = self._normalize_match_text(question)

        # Pattern: top/bottom N <dimension> by <metric>
        match = re.search(r"\b(top|bottom)\s+(\d+)\s+(.+?)\s+by\s+(.+)$", q_norm)
        if not match:
            return None

        direction, n_text, dimension_phrase, metric_phrase = match.groups()
        n = int(n_text)
        if n <= 0:
            return None

        # Keep this template strict: single dimension only.
        if " and " in dimension_phrase or "," in dimension_phrase:
            return None

        dim_cols = [c for c in self._columns_mentioned_in_text(dimension_phrase) if c not in self.numeric_columns]
        dim_cols = list(dict.fromkeys(dim_cols))
        if len(dim_cols) != 1:
            return None
        dim_col = dim_cols[0]

        metric_col = self._resolve_metric_column(metric_phrase)
        if metric_col is None:
            return None

        if re.search(r"\b(avg|average|mean)\b", metric_phrase):
            agg_fn = "AVG"
            metric_alias = f"avg_{metric_col}"
        else:
            agg_fn = "SUM"
            metric_alias = f"total_{metric_col}"

        order = "DESC" if direction == "top" else "ASC"
        return (
            f"SELECT {dim_col}, {agg_fn}({metric_col}) AS {metric_alias}\n"
            f"FROM sales\n"
            f"GROUP BY {dim_col}\n"
            f"ORDER BY {metric_alias} {order}\n"
            f"LIMIT {n}"
        )

    def _clarification_for_question(self, question: str) -> dict[str, Any] | None:
        q_norm = self._normalize_match_text(question)

        # Ambiguous ranking request: "top/bottom N <dimension>" with no metric.
        match = re.search(r"\b(top|bottom)\s+(\d+)\s+(.+)$", q_norm)
        if not match or " by " in q_norm:
            return None

        _direction, n_text, dimension_phrase = match.groups()
        n = int(n_text)
        if n <= 0:
            return None

        dim_cols = [c for c in self._columns_mentioned_in_text(dimension_phrase) if c not in self.numeric_columns]
        dim_cols = list(dict.fromkeys(dim_cols))
        if len(dim_cols) != 1:
            return None

        dim_col = dim_cols[0]
        dim_label = str(self.sql_to_original.get(dim_col, dim_col))

        options = [c for c in ["profit", "sales", "quantity", "discount"] if c in self.numeric_columns]
        if not options:
            options = self.numeric_columns[:4]
        if not options:
            return None

        options_text = ", ".join(options[:-1]) + f", or {options[-1]}" if len(options) > 1 else options[0]
        prompt = f"Do you want top {n} {dim_label} by {options_text}?"
        return {
            "question": prompt,
            "options": options,
            "dimension": dim_col,
            "n": n,
        }

    def _extract_followup_option(self, reply: str, options: list[str]) -> str | None:
        reply_norm = self._normalize_match_text(reply)
        for opt in options:
            opt_norm = self._normalize_match_text(opt)
            if self._contains_phrase(reply_norm, opt_norm):
                return opt
        return None

    @staticmethod
    def _apply_followup_option(original_question: str, option: str) -> str:
        q = original_question.strip()
        if re.search(r"\bby\b", q, flags=re.IGNORECASE):
            return q
        return f"{q} by {option}"

    def _has_context_reference(self, question: str) -> bool:
        q_norm = self._normalize_match_text(question)
        if re.search(r"\bsame\s+day\b", q_norm):
            return False
        return bool(
            re.search(
                r"\b(the\s+same|same\s+one|same\s+as\s+(?:previous|before)|previous\s+one|the\s+previous\s+one|that\s+one|same)\b",
                q_norm,
            )
        )

    def _apply_context_reference(
        self,
        question: str,
        session_id: str,
    ) -> tuple[str, dict[str, Any] | None]:
        if not self._has_context_reference(question):
            return question, None

        last_entities = self.conversation_memory.get_last_entities(session_id)
        if not last_entities:
            return question, None

        chosen: dict[str, Any] | None = None
        for item in reversed(last_entities):
            if item.get("column") and item.get("resolved_value"):
                chosen = item
                break
        if chosen is None:
            return question, None

        col = str(chosen.get("column", "")).strip()
        resolved_value = str(chosen.get("resolved_value", "")).strip()
        if not col or not resolved_value:
            return question, None

        hint = self._column_hint_label(col)
        injected = f"{hint} {resolved_value}"
        rewritten = re.sub(
            r"\b(the\s+same|same\s+one|same\s+as\s+(?:previous|before)|previous\s+one|the\s+previous\s+one|that\s+one|same)\b",
            injected,
            question,
            count=1,
            flags=re.IGNORECASE,
        )
        if rewritten == question:
            return question, None

        return rewritten, {
            "mode": "context_resolution",
            "original_question": question,
            "rewritten_question": rewritten,
            "used_entity": {
                "column": col,
                "original_column": str(self.sql_to_original.get(col, col)),
                "resolved_value": resolved_value,
            },
        }

    def _is_metric_only_followup(self, question: str) -> bool:
        q_norm = self._normalize_match_text(question)
        if not q_norm:
            return False

        has_metric = bool(
            re.search(
                r"\b(profit|sales|sale|revenue|quantity|discount|count|total|sum|avg|average|mean)\b",
                q_norm,
            )
        )
        if not has_metric:
            return False

        # Skip new analytical intents where implicit carryover is risky.
        if re.search(r"\b(top|bottom|by|group|per|each|compare|versus|vs|trend)\b", q_norm):
            return False

        if self._has_context_reference(question):
            return False

        candidates = self._extract_entity_candidates(question)
        meaningful = []
        for c in candidates:
            prep = str(c.get("preposition", "")).strip().lower()
            phrase_norm = self._normalize_match_text(str(c.get("phrase", "")))
            if not phrase_norm:
                continue
            if prep != "token":
                meaningful.append(c)
                continue
            if phrase_norm in {
                "the",
                "a",
                "an",
                "this",
                "that",
                "these",
                "those",
                "it",
                "its",
                "one",
                "same",
            }:
                continue
            meaningful.append(c)
        if meaningful:
            return False

        return True

    def _apply_implicit_context_followup(
        self,
        question: str,
        session_id: str,
    ) -> tuple[str, dict[str, Any] | None]:
        if not self._is_metric_only_followup(question):
            return question, None

        last_entities = self.conversation_memory.get_last_entities(session_id)
        if not last_entities:
            return question, None

        chosen: dict[str, Any] | None = None
        for item in reversed(last_entities):
            if item.get("column") and item.get("resolved_value"):
                chosen = item
                break
        if chosen is None:
            return question, None

        col = str(chosen.get("column", "")).strip()
        resolved_value = str(chosen.get("resolved_value", "")).strip()
        if not col or not resolved_value:
            return question, None

        if self._contains_phrase(
            self._normalize_match_text(question),
            self._normalize_match_text(resolved_value),
        ):
            return question, None

        hint = self._column_hint_label(col)
        q = question.strip()
        q_no_punct = re.sub(r"[?.!]+$", "", q).strip()
        rewritten = f"{q_no_punct} for {hint} {resolved_value}"
        if q.endswith("?"):
            rewritten = f"{rewritten}?"

        return rewritten, {
            "mode": "implicit_context_resolution",
            "original_question": question,
            "rewritten_question": rewritten,
            "used_entity": {
                "column": col,
                "original_column": str(self.sql_to_original.get(col, col)),
                "resolved_value": resolved_value,
            },
        }

    def _extract_rank_intent(self, question: str) -> dict[str, Any] | None:
        q_norm = self._normalize_match_text(question)
        match = re.search(r"\b(top|bottom)\s+(\d+)\s+(.+?)\s+by\s+(.+)$", q_norm)
        if not match:
            return None

        direction, n_text, _dimension_phrase, metric_phrase = match.groups()
        try:
            n = int(n_text)
        except ValueError:
            return None
        if n <= 0:
            return None

        metric_col = self._resolve_metric_column(metric_phrase)
        metric = metric_col if metric_col is not None else metric_phrase.strip()
        if not metric:
            return None

        return {
            "direction": direction,
            "n": n,
            "metric": metric,
        }

    def _choose_followup_dimension(self, question: str, dim_cols: list[str]) -> str:
        q_norm = self._normalize_match_text(question)
        uniq = list(dict.fromkeys(dim_cols))
        if not uniq:
            return ""

        # "customer id", "product id", etc.
        if " id" in f" {q_norm} " or q_norm.endswith("id"):
            id_cols = [c for c in uniq if c.endswith("_id")]
            if id_cols:
                return id_cols[0]

        # Prefer the most specific match by phrase length in original/sql names.
        scored: list[tuple[int, str]] = []
        for col in uniq:
            original = self._normalize_match_text(str(self.sql_to_original.get(col, col)))
            sql_phrase = self._normalize_match_text(col.replace("_", " "))
            best = 0
            for phrase in [original, sql_phrase]:
                if phrase and self._contains_phrase(q_norm, phrase):
                    best = max(best, len(phrase.split()))
            scored.append((best, col))
        scored.sort(key=lambda x: x[0], reverse=True)
        if scored and scored[0][0] > 0:
            return scored[0][1]

        return uniq[0]

    def _apply_rank_dimension_followup(
        self,
        question: str,
        session_id: str,
    ) -> tuple[str, dict[str, Any] | None]:
        q_norm = self._normalize_match_text(question)
        if not q_norm:
            return question, None

        # If user already gave a full ranking query, don't rewrite.
        if re.search(r"\b(top|bottom)\s+\d+\b", q_norm):
            return question, None
        if self._resolve_metric_column(question) is not None:
            return question, None
        if " by " not in f" {q_norm} ":
            return question, None

        rank_intent = self.conversation_memory.get_last_rank_intent(session_id)
        if not rank_intent:
            return question, None

        dim_cols = [
            c
            for c in self._columns_mentioned_in_text(question)
            if c in self.categorical_columns and c in self.entity_values_by_col
        ]
        if not dim_cols:
            return question, None

        dim_col = self._choose_followup_dimension(question, dim_cols)
        if not dim_col:
            return question, None

        direction = str(rank_intent.get("direction", "")).strip().lower()
        metric = str(rank_intent.get("metric", "")).strip().lower()
        n = int(rank_intent.get("n", 0) or 0)
        if direction not in {"top", "bottom"} or n <= 0 or not metric:
            return question, None

        dim_label = self._column_hint_label(dim_col)
        rewritten = f"{direction} {n} {dim_label} by {metric}"
        return rewritten, {
            "mode": "rank_followup_resolution",
            "original_question": question,
            "rewritten_question": rewritten,
            "used_rank_intent": rank_intent,
            "selected_dimension": {
                "column": dim_col,
                "original_column": str(self.sql_to_original.get(dim_col, dim_col)),
            },
        }

    def _extract_sql_context_entities(self, sql: str) -> list[dict[str, Any]]:
        extracted: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()

        # Extract simple equality filters from generated SQL to preserve conversational context
        # even when entity resolution metadata is not present.
        for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*'([^']+)'", sql):
            col_raw = m.group(1).strip()
            val = m.group(2).strip()
            if not col_raw or not val:
                continue
            col = self._normalize_identifier(col_raw)
            if col not in self.categorical_columns:
                continue
            key = (col, val)
            if key in seen:
                continue
            seen.add(key)
            extracted.append(
                {
                    "input_value": val,
                    "resolved_value": val,
                    "column": col,
                    "original_column": str(self.sql_to_original.get(col, col)),
                    "similarity": 1.0,
                }
            )

        return extracted

    @staticmethod
    def _sql_covers_columns(sql: str, required_columns: list[str]) -> bool:
        sql_lower = sql.lower()
        for col in required_columns:
            if not re.search(rf"\b{re.escape(col.lower())}\b", sql_lower):
                return False
        return True

    @staticmethod
    def _extract_sql(raw_text: str) -> str:
        text = raw_text.strip()
        fenced = re.findall(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
        if fenced:
            text = fenced[0].strip()

        match = re.search(r"(?is)\b(with|select)\b.*", text)
        if not match:
            raise ValueError("Could not parse SQL from model response")

        sql = match.group(0).strip()
        if ";" in sql:
            sql = sql.split(";", 1)[0].strip()
        return sql

    @staticmethod
    def _validate_sql(sql: str) -> None:
        lowered = sql.lower().strip()
        if not (lowered.startswith("select") or lowered.startswith("with")):
            raise ValueError("Only SELECT queries are allowed")

        banned = (
            "insert",
            "update",
            "delete",
            "drop",
            "alter",
            "create",
            "replace",
            "truncate",
            "attach",
            "detach",
            "copy",
            "call",
            "pragma",
        )
        for keyword in banned:
            if re.search(rf"\b{keyword}\b", lowered):
                raise ValueError(f"Disallowed SQL keyword: {keyword}")

    def _ensure_limit(self, sql: str) -> str:
        lowered = sql.lower()
        if re.search(r"\blimit\s+\d+", lowered):
            return sql

        is_aggregate = bool(
            re.search(r"\bgroup\s+by\b", lowered)
            or re.search(r"\b(count|sum|avg|mean|min|max|median|stddev)\s*\(", lowered)
        )
        if is_aggregate:
            return sql

        return f"{sql.rstrip()} LIMIT {SQL_MAX_ROWS}"

    @staticmethod
    def _is_sql_error_column_related(error_text: str) -> bool:
        e = error_text.lower()
        return "column" in e and ("not found" in e or "does not exist" in e)

    def _is_sold_quantity_intent(self, question: str) -> bool:
        q_norm = self._normalize_match_text(question)
        if not q_norm:
            return False
        return bool(re.search(r"\b(sold|units?)\b", q_norm))

    def _enforce_quantity_metric_for_sold_intent(self, question: str, sql: str) -> str:
        if "quantity" not in self.sql_df.columns:
            return sql
        if not self._is_sold_quantity_intent(question):
            return sql
        if re.search(r"\bsum\s*\(\s*quantity\s*\)", sql, flags=re.IGNORECASE):
            return sql

        rewritten = re.sub(
            r"\bcount\s*\(\s*\*\s*\)",
            "SUM(quantity)",
            sql,
            count=1,
            flags=re.IGNORECASE,
        )
        rewritten = re.sub(
            r"\bcount\s*\(\s*1\s*\)",
            "SUM(quantity)",
            rewritten,
            count=1,
            flags=re.IGNORECASE,
        )
        rewritten = re.sub(
            r"\bcount\s*\(\s*(?!distinct\b)[A-Za-z_][A-Za-z0-9_]*\s*\)",
            "SUM(quantity)",
            rewritten,
            count=1,
            flags=re.IGNORECASE,
        )
        return rewritten

    def _add_usage(self, request_usage: dict[str, int], usage: dict[str, int]) -> None:
        request_usage["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
        request_usage["completion_tokens"] += int(usage.get("completion_tokens", 0))
        request_usage["total_tokens"] += int(usage.get("total_tokens", 0))
        self.token_tracker.add(usage)

    def _select_columns_for_question(
        self,
        question: str,
        request_usage: dict[str, int],
        question_vector: np.ndarray | None = None,
    ) -> list[str]:
        if question_vector is None:
            qvec, usage = self.mistral.embed([question], MISTRAL_EMBED_MODEL)
            self._add_usage(request_usage, usage)
            vec = qvec[0]
        else:
            vec = question_vector

        column_embeddings = self._ensure_column_embeddings(request_usage)
        top_idx = self._cosine_top_k(column_embeddings, vec, SCHEMA_TOP_N)
        selected = [self.sql_df.columns[i] for i in top_idx]

        # Include explicitly mentioned columns from either SQL or original names.
        for sql_col, original in self.sql_to_original.items():
            if self._question_mentions_column(question, sql_col, str(original)):
                if sql_col not in selected:
                    selected.append(sql_col)

        return selected


    def _question_to_sql(
        self,
        question: str,
        selected_columns: list[str],
        request_usage: dict[str, int],
        previous_error: str | None = None,
        use_full_schema: bool = False,
    ) -> str:
        # Deterministic template for ranking questions to avoid over-grouping noise.
        if previous_error is None:
            template_sql = self._try_template_sql(question)
            if template_sql is not None:
                return self._enforce_quantity_metric_for_sold_intent(question, template_sql)

        if use_full_schema:
            schema_text = self.schema_text_full
        else:
            schema_text = self._build_schema_text(selected_columns)

        columns_block = "\n".join(
            [f"- {col} (original: {self.sql_to_original[col]})" for col in selected_columns]
        )

        system_prompt = (
            "You write DuckDB SQL for table sales. Return only SQL. "
            "Use SELECT/WITH only. No explanation. "
            "For highest/lowest, aggregate before ordering. "
            "For 'how many ... sold' questions, use SUM(quantity), not COUNT(*). "
            "Use the provided SQL column names exactly. "
            "Never include unrelated columns in SELECT/GROUP BY. "
            "For ranking by one dimension, select and group only that dimension plus requested metric aggregate."
        )

        error_text = ""
        if previous_error:
            error_text = f"\nPrevious SQL error:\n{previous_error}\nFix the SQL."

        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Preferred columns:\n{columns_block}\n\n"
            f"Schema:\n{schema_text}\n"
            f"{error_text}"
        )

        raw, usage = self.mistral.chat(
            MISTRAL_CHAT_MODEL,
            system_prompt,
            user_prompt,
            temperature=0.0,
        )
        self._add_usage(request_usage, usage)

        sql = self._extract_sql(raw)
        sql = self._enforce_quantity_metric_for_sold_intent(question, sql)
        self._validate_sql(sql)
        return sql

    def _execute_sql(self, sql: str) -> pd.DataFrame:
        safe_sql = self._ensure_limit(sql)
        return self.conn.execute(safe_sql).df()

    @staticmethod
    def _format_value(value: Any) -> str:
        if pd.isna(value):
            return "null"
        if isinstance(value, pd.Timestamp):
            return value.strftime("%Y-%m-%d")
        if isinstance(value, float):
            return f"{value:.4f}".rstrip("0").rstrip(".")
        return str(value)

    def _direct_answer(self, result: pd.DataFrame) -> str | None:
        if result.empty:
            return "No matching data found in the dataset."

        if result.shape[0] == 1 and result.shape[1] <= 4:
            row = result.iloc[0]
            parts = []
            for col in result.columns:
                label = self.sql_to_original.get(str(col), str(col))
                parts.append(f"{label}: {self._format_value(row[col])}")
            return "Result based on full dataset: " + ", ".join(parts)

        return None

    def _summarize_result(
        self,
        question: str,
        sql: str,
        result: pd.DataFrame,
        request_usage: dict[str, int],
    ) -> str:
        direct = self._direct_answer(result)
        if direct:
            return direct

        preview = result.head(RESULT_PREVIEW_ROWS)
        preview_csv = preview.to_csv(index=False)

        system_prompt = (
            "You are a sales analyst. SQL already ran on the ENTIRE dataset. "
            "Answer strictly from SQL output. Be concise and include key numbers."
        )
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Executed SQL:\n{sql}\n\n"
            f"Rows returned: {len(result)}\n"
            f"Result preview (CSV):\n{preview_csv}"
        )

        text, usage = self.mistral.chat(
            MISTRAL_CHAT_MODEL,
            system_prompt,
            user_prompt,
            temperature=0.1,
        )
        self._add_usage(request_usage, usage)
        return text

    def _generate_sql_with_retry(
        self,
        question: str,
        selected_columns: list[str],
        request_usage: dict[str, int],
    ) -> str:
        last_error: str | None = None
        last_sql: str | None = None
        use_full_schema = False

        for _ in range(3):
            sql = self._question_to_sql(
                question,
                selected_columns,
                request_usage,
                previous_error=last_error,
                use_full_schema=use_full_schema,
            )
            last_sql = sql
            try:
                self._execute_sql(sql)
                return sql
            except Exception as e:  # noqa: BLE001
                last_error = str(e)
                if self._is_sql_error_column_related(last_error):
                    use_full_schema = True

        if last_sql is not None:
            raise RuntimeError(
                f"{last_error or 'Unable to generate runnable SQL'}\nGenerated SQL:\n{self._ensure_limit(last_sql)}"
            )
        raise RuntimeError(last_error or "Unable to generate runnable SQL")

    def _build_token_usage(self, request_usage: dict[str, int]) -> TokenUsage:
        totals = self.token_tracker.snapshot()
        return TokenUsage(
            request_prompt_tokens=request_usage["prompt_tokens"],
            request_completion_tokens=request_usage["completion_tokens"],
            request_total_tokens=request_usage["total_tokens"],
            cumulative_prompt_tokens=totals["prompt_tokens"],
            cumulative_completion_tokens=totals["completion_tokens"],
            cumulative_total_tokens=totals["total_tokens"],
        )

    def _resolve_sql_for_question(
        self,
        question: str,
        request_usage: dict[str, int],
        use_cache: bool = True,
    ) -> tuple[str, dict[str, Any], np.ndarray | None]:
        use_cache = bool(use_cache and SQL_CACHE_ENABLED)
        template_sql = self._try_template_sql(question)
        if template_sql is not None:
            template_sql = self._enforce_quantity_metric_for_sold_intent(question, template_sql)
            return (
                template_sql,
                {
                    "pattern_key": self._pattern_key(question),
                    "cache_key_used": "",
                    "cache_hit": False,
                    "cache_match_type": "template",
                    "cache_similarity": 0.0,
                },
                None,
            )

        pattern_key = self._pattern_key(question)
        question_vector: np.ndarray | None = None

        cache_key_used = pattern_key
        cache_match_type = "miss"
        cache_similarity = 0.0

        sql: str | None = None
        if use_cache:
            exact_hit = self.sql_cache.get_exact(pattern_key)
            if exact_hit is not None:
                cache_key_used, sql = exact_hit
                cache_match_type = "exact"
                cache_similarity = 1.0

                # Backfill missing cache embedding for legacy entries.
                if not self.sql_cache.has_embedding(cache_key_used):
                    qvec, usage = self.mistral.embed([question], MISTRAL_EMBED_MODEL)
                    self._add_usage(request_usage, usage)
                    question_vector = qvec[0]
                    self.sql_cache.set_embedding(cache_key_used, question_vector)

        if sql is None:
            qvec, usage = self.mistral.embed([question], MISTRAL_EMBED_MODEL)
            self._add_usage(request_usage, usage)
            question_vector = qvec[0]

            if use_cache:
                required_columns = self._required_columns_from_question(question)
                semantic_hit = self.sql_cache.get_semantic(question_vector, SQL_CACHE_MIN_SIMILARITY)
                if semantic_hit is not None:
                    cand_key, cand_sql, cand_similarity = semantic_hit
                    if required_columns and not self._sql_covers_columns(cand_sql, required_columns):
                        semantic_hit = None
                    else:
                        cache_key_used, sql, cache_similarity = cand_key, cand_sql, cand_similarity
                        cache_match_type = "semantic"

            if sql is None:
                selected_columns = self._select_columns_for_question(
                    question,
                    request_usage,
                    question_vector=question_vector,
                )
                sql = self._generate_sql_with_retry(question, selected_columns, request_usage)
                if use_cache:
                    self.sql_cache.set(pattern_key, sql, pattern_key, question_vector)

        if sql is None:
            raise RuntimeError("Unable to build SQL")

        meta = {
            "pattern_key": pattern_key,
            "cache_key_used": cache_key_used,
            "cache_hit": cache_match_type in {"exact", "semantic"},
            "cache_match_type": cache_match_type,
            "cache_similarity": round(float(cache_similarity), 4),
        }
        return sql, meta, question_vector

    def _run_sql_preview(self, sql: str) -> dict[str, Any]:
        safe_sql = self._ensure_limit(sql)
        result = self.conn.execute(safe_sql).df()
        preview = result.head(min(RESULT_PREVIEW_ROWS, 20)).to_dict(orient="records")
        return {
            "ok": True,
            "sql": sql,
            "safe_sql": safe_sql,
            "row_count": int(len(result)),
            "columns": [str(c) for c in result.columns.tolist()],
            "preview_rows": preview,
        }

    def validate_sql(self, sql: str) -> dict[str, Any]:
        sql_text = sql.strip()
        self._validate_sql(sql_text)
        return self._run_sql_preview(sql_text)

    def validate_question_sql(self, question: str, use_cache: bool = True) -> dict[str, Any]:
        request_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        rewritten_question, resolution_meta = self._resolve_entities(question, request_usage)

        clarification = self._clarification_for_question(rewritten_question)
        if clarification is not None:
            token_usage = self._build_token_usage(request_usage)
            return {
                "ok": False,
                "needs_clarification": True,
                "clarification_question": clarification["question"],
                "clarification_options": clarification["options"],
                "entity_resolution": resolution_meta,
                "token_usage": token_usage.model_dump(),
            }

        sql, meta, question_vector = self._resolve_sql_for_question(
            rewritten_question,
            request_usage,
            use_cache=use_cache,
        )

        # If cached SQL fails, recover by regenerating once without cache.
        try:
            preview = self._run_sql_preview(sql)
        except Exception as e:  # noqa: BLE001
            if not meta["cache_hit"]:
                raise RuntimeError(f"SQL execution failed: {e}") from e

            self.sql_cache.delete(str(meta["cache_key_used"]))
            regen_sql, regen_meta, _ = self._resolve_sql_for_question(
                rewritten_question,
                request_usage,
                use_cache=False,
            )
            if question_vector is not None:
                self.sql_cache.set(str(meta["pattern_key"]), regen_sql, str(meta["pattern_key"]), question_vector)
            meta = {
                **regen_meta,
                "cache_hit": False,
                "cache_match_type": "miss_after_invalid_cache",
                "cache_similarity": 0.0,
            }
            preview = self._run_sql_preview(regen_sql)

        token_usage = self._build_token_usage(request_usage)
        return {
            **preview,
            **meta,
            "entity_resolution": resolution_meta,
            "effective_question": rewritten_question,
            "token_usage": token_usage.model_dump(),
        }

    def answer(self, question: str, session_id: str | None = None) -> ChatResponse:
        request_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        user_question = question.strip()
        effective_question = user_question
        followup_resolution_source: dict[str, Any] | None = None
        context_resolution_source: dict[str, Any] | None = None
        rank_followup_source: dict[str, Any] | None = None

        if session_id:
            pending = self.conversation_memory.get_pending(session_id)
            if pending is not None:
                chosen = self._extract_followup_option(
                    user_question,
                    [str(x) for x in pending.get("options", [])],
                )
                if chosen is not None:
                    original_question = str(pending.get("original_question", "")).strip()
                    if original_question:
                        effective_question = self._apply_followup_option(original_question, chosen)
                        followup_resolution_source = {
                            "mode": "followup_resolution",
                            "original_question": original_question,
                            "user_reply": user_question,
                            "resolved_question": effective_question,
                            "selected_option": chosen,
                        }
                    self.conversation_memory.clear_pending(session_id)
                else:
                    # Treat it as a new intent and clear stale pending clarification.
                    self.conversation_memory.clear_pending(session_id)

        if session_id:
            effective_question, rank_followup_source = self._apply_rank_dimension_followup(
                effective_question,
                session_id,
            )
            effective_question, context_resolution_source = self._apply_context_reference(
                effective_question,
                session_id,
            )
            if context_resolution_source is None:
                effective_question, context_resolution_source = self._apply_implicit_context_followup(
                    effective_question,
                    session_id,
                )

        effective_question, resolution_meta = self._resolve_entities(effective_question, request_usage)

        clarification = self._clarification_for_question(effective_question)
        if clarification is not None:
            token_usage = self._build_token_usage(request_usage)
            if session_id:
                if resolution_meta is not None:
                    resolutions = resolution_meta.get("resolutions", [])
                    if isinstance(resolutions, list) and resolutions:
                        self.conversation_memory.set_last_entities(session_id, resolutions)
                self.conversation_memory.set_pending(
                    session_id,
                    {
                        "original_question": effective_question,
                        "options": clarification["options"],
                        "dimension": clarification["dimension"],
                        "n": clarification["n"],
                    },
                )
                self.conversation_memory.add_turn(session_id, "user", user_question)
                self.conversation_memory.add_turn(session_id, "assistant", clarification["question"])
            return ChatResponse(
                answer=clarification["question"],
                sources=[
                    {
                        "mode": "clarification",
                        "needs_clarification": True,
                        "question": clarification["question"],
                        "options": clarification["options"],
                        "dimension": clarification["dimension"],
                    }
                ],
                token_usage=token_usage,
                requires_followup=True,
                followup_question=clarification["question"],
                followup_options=clarification["options"],
            )

        sql, meta, question_vector = self._resolve_sql_for_question(
            effective_question,
            request_usage,
            use_cache=True,
        )
        cache_hit = bool(meta["cache_hit"])

        try:
            result = self._execute_sql(sql)
        except Exception as e:  # noqa: BLE001
            if not cache_hit:
                raise RuntimeError(f"SQL execution failed: {e}") from e

            # Cached SQL can become stale after schema/file changes.
            self.sql_cache.delete(str(meta["cache_key_used"]))

            if question_vector is None:
                qvec, usage = self.mistral.embed([effective_question], MISTRAL_EMBED_MODEL)
                self._add_usage(request_usage, usage)
                question_vector = qvec[0]

            selected_columns = self._select_columns_for_question(
                effective_question,
                request_usage,
                question_vector=question_vector,
            )
            sql = self._generate_sql_with_retry(effective_question, selected_columns, request_usage)
            self.sql_cache.set(str(meta["pattern_key"]), sql, str(meta["pattern_key"]), question_vector)
            meta["cache_hit"] = False
            meta["cache_match_type"] = "miss_after_invalid_cache"
            meta["cache_similarity"] = 0.0

            try:
                result = self._execute_sql(sql)
            except Exception as inner:  # noqa: BLE001
                raise RuntimeError(f"SQL execution failed after cache refresh: {inner}") from inner

        answer = self._summarize_result(effective_question, sql, result, request_usage)
        token_usage = self._build_token_usage(request_usage)
        sql_context_entities = self._extract_sql_context_entities(sql)

        sources: list[dict[str, Any]] = []
        if followup_resolution_source is not None:
            sources.append(followup_resolution_source)
        if rank_followup_source is not None:
            sources.append(rank_followup_source)
        if context_resolution_source is not None:
            sources.append(context_resolution_source)
        if resolution_meta is not None:
            sources.append(resolution_meta)
        sources.append(
            {
                "mode": "hybrid_embedding_sql",
                "sql": self._ensure_limit(sql),
                "rows_total": int(len(self.sql_df)),
                "rows_returned": int(len(result)),
                "cache_hit": bool(meta["cache_hit"]),
                "cache_match_type": str(meta["cache_match_type"]),
                "cache_similarity": float(meta["cache_similarity"]),
            }
        )

        if session_id:
            memory_resolutions: list[dict[str, Any]] = []
            if resolution_meta is not None:
                resolutions = resolution_meta.get("resolutions", [])
                if isinstance(resolutions, list):
                    memory_resolutions = [dict(x) for x in resolutions if isinstance(x, dict)]
            if not memory_resolutions and sql_context_entities:
                memory_resolutions = sql_context_entities
            if memory_resolutions:
                self.conversation_memory.set_last_entities(session_id, memory_resolutions)

            rank_intent = self._extract_rank_intent(effective_question)
            if rank_intent is not None:
                self.conversation_memory.set_last_rank_intent(session_id, rank_intent)

            self.conversation_memory.add_turn(session_id, "user", user_question)
            self.conversation_memory.add_turn(session_id, "assistant", answer)

        return ChatResponse(answer=answer, sources=sources, token_usage=token_usage)



app = FastAPI(title="Sales Hybrid RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

analyzer: SalesHybridAnalyzer | None = None
token_tracker: TokenTracker | None = None
conversation_memory: ConversationMemory | None = None


@app.on_event("startup")
def startup_event() -> None:
    global analyzer, token_tracker, conversation_memory
    mistral = MistralClient(MISTRAL_API_KEY)
    token_tracker = TokenTracker()
    conversation_memory = ConversationMemory()
    cache_path = Path(SQL_CACHE_FILE)
    if not cache_path.is_absolute():
        cache_path = Path(__file__).resolve().parent / cache_path
    sql_cache = SqlCache(cache_path, SQL_CACHE_MAX_ENTRIES)
    analyzer = SalesHybridAnalyzer(DATA_FILE, mistral, token_tracker, sql_cache, conversation_memory)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics/tokens")
def token_metrics() -> dict[str, int]:
    if token_tracker is None:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    return token_tracker.snapshot()


@app.post("/debug/validate-question")
def validate_question(req: ValidateQuestionRequest) -> dict[str, Any]:
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Analyzer not initialized")

    q = req.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question is required")

    try:
        return analyzer.validate_question_sql(q, use_cache=req.use_cache)
    except requests.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Mistral API error: {e}") from e
    except RuntimeError as e:
        raise HTTPException(status_code=422, detail=f"Validation failed: {e}") from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Validation failed: {e}") from e


@app.post("/debug/validate-sql")
def validate_sql(req: ValidateSqlRequest) -> dict[str, Any]:
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Analyzer not initialized")

    sql = req.sql.strip()
    if not sql:
        raise HTTPException(status_code=400, detail="SQL is required")

    try:
        return analyzer.validate_sql(sql)
    except RuntimeError as e:
        raise HTTPException(status_code=422, detail=f"Validation failed: {e}") from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Validation failed: {e}") from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"Validation failed: {e}") from e


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Analyzer not initialized")

    q = req.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question is required")

    try:
        return analyzer.answer(q, session_id=req.session_id)
    except requests.HTTPError as e:
        detail = f"Mistral API error: {str(e)}"
        raise HTTPException(status_code=502, detail=detail) from e
    except RuntimeError as e:
        raise HTTPException(status_code=422, detail=f"Could not analyze question: {str(e)}") from e
