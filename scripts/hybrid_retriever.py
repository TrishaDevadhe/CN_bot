import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional

from langchain_core.documents import Document

TOKEN_PATTERN = re.compile(r"[^\W_][\w+#./-]*", re.UNICODE)
STOPWORDS = {
    "a", "all", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "can", "could", "did", "do", "does", "for", "from", "had",
    "has", "have", "he", "her", "here", "hers", "him", "his", "how",
    "each", "every", "find", "i", "if", "in", "into", "is", "it", "its",
    "list", "me", "my", "of", "on", "or", "our", "ours", "please", "s",
    "she", "should", "show", "so", "than", "that", "the", "their",
    "theirs", "them", "there", "these", "they", "this", "those", "to",
    "us", "was", "we", "were", "what", "when", "where", "which", "who",
    "whom", "why", "will", "with", "would", "you", "your",
}


def _normalize_token(token):
    if token in {"series", "species"}:
        return token
    if len(token) > 4:
        if token.endswith("ies"):
            return token[:-3] + "y"
        if token.endswith(("sses", "shes", "ches", "xes", "zes")):
            return token[:-2]
        if token.endswith("s") and not token.endswith(("ss", "us", "is", "ws")):
            return token[:-1]
    return token


def tokenize(text):
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    return [
        _normalize_token(token)
        for token in TOKEN_PATTERN.findall(text.casefold())
        if token not in STOPWORDS
    ]


def document_key(document):
    normalized_text = " ".join(document.page_content.casefold().split())
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


class BM25Index:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(document.page_content) for document in self.documents]
        self.lengths = [len(tokens) for tokens in self.tokens]
        self.average_length = (
            sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        )
        self.document_frequency = Counter()
        self.postings = defaultdict(list)

        for document_index, tokens in enumerate(self.tokens):
            frequencies = Counter(tokens)
            for token, frequency in frequencies.items():
                self.document_frequency[token] += 1
                self.postings[token].append((document_index, frequency))

        count = len(self.documents)
        self.idf = {
            token: math.log1p(
                (count - frequency + 0.5) / (frequency + 0.5)
            )
            for token, frequency in self.document_frequency.items()
        }
        self.average_idf = (
            sum(self.idf.values()) / len(self.idf) if self.idf else 1.0
        )

    def search(self, query, k):
        query_tokens = set(tokenize(query))
        if not query_tokens or not self.documents:
            return []

        scores = defaultdict(float)
        for token in query_tokens:
            token_idf = self.idf.get(token)
            if token_idf is None:
                continue
            for document_index, term_frequency in self.postings[token]:
                document_length = self.lengths[document_index]
                denominator = term_frequency + self.k1 * (
                    1 - self.b + self.b * document_length / max(self.average_length, 1)
                )
                scores[document_index] += token_idf * (
                    term_frequency * (self.k1 + 1) / denominator
                )

        results = [
            (self.documents[index], score)
            for index, score in scores.items()
            if score > 0
        ]
        return sorted(
            results,
            key=lambda result: result[1],
            reverse=True,
        )[:k]

    def match_coverage(self, query, document):
        query_tokens = set(tokenize(query))
        if not query_tokens:
            return 0.0
        document_tokens = set(tokenize(document.page_content))
        total_weight = sum(
            self.idf.get(token, self.average_idf) for token in query_tokens
        )
        matched_weight = sum(
            self.idf.get(token, self.average_idf)
            for token in query_tokens & document_tokens
        )
        return matched_weight / total_weight if total_weight else 0.0


@dataclass
class _Candidate:
    document: Document
    fusion_score: float = 0.0
    dense_score: float = 0.0
    dense_rank: Optional[int] = None
    keyword_score: float = 0.0
    keyword_rank: Optional[int] = None
    keyword_coverage: float = 0.0
    source_quality: float = 1.0
    reranker_score: Optional[float] = None
    reranker_rank: Optional[int] = None
    reranker_query: Optional[str] = None
    sources: set = field(default_factory=set)
    methods: set = field(default_factory=set)


def reciprocal_rank_fusion(rankings, rrf_k=60, weights=None):
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("There must be one RRF weight per ranking.")

    candidates = {}
    for ranking, weight in zip(rankings, weights):
        for rank, (document, score) in enumerate(ranking, start=1):
            key = document_key(document)
            candidate = candidates.get(key)
            if candidate is None:
                candidate = _Candidate(
                    document=document,
                    source_quality=float(document.metadata.get("source_quality", 1.0)),
                )
                candidates[key] = candidate
            elif float(document.metadata.get("source_quality", 1.0)) > candidate.source_quality:
                candidate.document = document
                candidate.source_quality = float(
                    document.metadata.get("source_quality", 1.0)
                )
            candidate.fusion_score += weight / (rrf_k + rank)
            candidate.sources.add(document.metadata.get("source", "unknown"))
            methods = document.metadata.get("_retrieval_methods", [])
            candidate.methods.update(methods)
            if "dense" in methods and score >= candidate.dense_score:
                candidate.dense_score = score
                candidate.dense_rank = rank
            if "bm25" in methods and score >= candidate.keyword_score:
                candidate.keyword_score = score
                candidate.keyword_rank = rank
                candidate.keyword_coverage = max(
                    candidate.keyword_coverage,
                    float(document.metadata.get("_keyword_coverage", 0.0)),
                )

    return sorted(
        candidates.values(),
        key=lambda candidate: candidate.fusion_score,
        reverse=True,
    )


class HybridRetriever:
    def __init__(
        self,
        vector_store,
        embeddings,
        documents,
        top_k=10,
        enumerative_top_k=12,
        fetch_k=30,
        rrf_k=60,
        feedback_documents=4,
        feedback_weight=0.0,
        minimum_dense_score=0.48,
        minimum_keyword_score=0.05,
        minimum_keyword_coverage=0.5,
        minimum_exact_keyword_coverage=0.9,
        minimum_relevance_score=0.0,
        minimum_reranker_score=-1.0,
        reranker=None,
        query_expander=None,
        max_query_expansions=2,
        rerank_candidates=30,
    ):
        self.vector_store = vector_store
        self.embeddings = embeddings
        self.bm25 = BM25Index(documents)
        self.top_k = max(1, top_k)
        self.enumerative_top_k = max(self.top_k, enumerative_top_k)
        self.fetch_k = max(self.top_k, fetch_k)
        self.rrf_k = max(1, rrf_k)
        self.feedback_documents = max(1, feedback_documents)
        if not 0 <= feedback_weight <= 1:
            raise ValueError("feedback_weight must be between 0 and 1.")
        self.feedback_weight = feedback_weight
        if not 0 <= minimum_dense_score <= 1:
            raise ValueError("minimum_dense_score must be between 0 and 1.")
        if not 0 <= minimum_keyword_coverage <= 1:
            raise ValueError("minimum_keyword_coverage must be between 0 and 1.")
        if not 0 <= minimum_exact_keyword_coverage <= 1:
            raise ValueError(
                "minimum_exact_keyword_coverage must be between 0 and 1."
            )
        self.minimum_dense_score = minimum_dense_score
        self.minimum_keyword_score = minimum_keyword_score
        self.minimum_keyword_coverage = minimum_keyword_coverage
        self.minimum_exact_keyword_coverage = minimum_exact_keyword_coverage
        self.minimum_relevance_score = minimum_relevance_score
        self.minimum_reranker_score = minimum_reranker_score
        self.reranker = reranker
        self.query_expander = query_expander
        self.max_query_expansions = max(0, max_query_expansions)
        self.rerank_candidates = max(1, rerank_candidates)

    def _tag_results(self, results, method, query=None):
        tagged = []
        for document, score in results:
            metadata = {
                **document.metadata,
                "_retrieval_methods": [method],
            }
            if method == "bm25" and query is not None:
                metadata["_keyword_coverage"] = self.bm25.match_coverage(
                    query,
                    document,
                )
            tagged_document = Document(
                page_content=document.page_content,
                metadata=metadata,
                id=document.id,
            )
            tagged.append((tagged_document, float(score)))
        return tagged

    @staticmethod
    def _normalize(vector):
        magnitude = math.sqrt(sum(value * value for value in vector))
        if magnitude == 0:
            return vector
        return [value / magnitude for value in vector]

    def _feedback_vector(self, query, candidates):
        query_vector = self.embeddings.embed_query(query)
        documents = [candidate.document.page_content for candidate in candidates]
        document_vectors = self.embeddings.embed_documents(documents)
        weights = [1 / (rank + 1) for rank in range(len(document_vectors))]
        total_weight = sum(weights)
        centroid = [
            sum(weight * vector[dimension] for weight, vector in zip(weights, document_vectors))
            / total_weight
            for dimension in range(len(query_vector))
        ]
        feedback_vector = [
            (1 - self.feedback_weight) * query_value
            + self.feedback_weight * centroid_value
            for query_value, centroid_value in zip(query_vector, centroid)
        ]
        return self._normalize(feedback_vector)

    @staticmethod
    def _query_clauses(query):
        clauses = re.split(
            r"\b(?:and|also|as well as|plus)\b",
            query,
            flags=re.IGNORECASE,
        )
        meaningful_clauses = [
            clause.strip(" ,;:.?!")
            for clause in clauses
            if len(set(tokenize(clause))) >= 2
        ]
        return meaningful_clauses[:3] if len(meaningful_clauses) > 1 else []

    @staticmethod
    def _scale(value, maximum):
        return value / maximum if maximum > 0 else 0.0

    def _search_query(self, query):
        dense_results = self._tag_results(
            self.vector_store.similarity_search_with_score(
                query,
                k=self.fetch_k,
            ),
            "dense",
        )
        keyword_results = self._tag_results(
            self.bm25.search(query, self.fetch_k),
            "bm25",
            query=query,
        )
        rankings = [dense_results, keyword_results]
        weights = [1.0, 1.0]

        normalized_query = " ".join(dict.fromkeys(tokenize(query)))
        if normalized_query and normalized_query.casefold() != query.casefold():
            normalized_dense_results = self._tag_results(
                self.vector_store.similarity_search_with_score(
                    normalized_query,
                    k=self.fetch_k,
                ),
                "dense",
            )
            rankings.append(normalized_dense_results)
            weights.append(0.75)

        feedback_documents = [
            document
            for document, score in dense_results[:self.feedback_documents]
            if score >= self.minimum_dense_score
        ]
        if feedback_documents and self.feedback_weight > 0:
            feedback_vector = self._feedback_vector(
                query,
                [
                    _Candidate(document=document)
                    for document in feedback_documents
                ],
            )
            feedback_results = self._tag_results(
                self.vector_store.similarity_search_with_score_by_vector(
                    embedding=feedback_vector,
                    k=self.fetch_k,
                ),
                "feedback",
            )
            rankings.append(feedback_results)
            weights.append(0.5)
        return rankings, weights

    def _search_rankings(self, query):
        all_rankings = []
        ranking_weights = []
        search_queries = []
        seen_queries = set()

        def add_query(search_query, weight_scale):
            normalized = " ".join(search_query.split())
            query_key = normalized.casefold()
            if not normalized or query_key in seen_queries:
                return
            seen_queries.add(query_key)
            search_queries.append(normalized)
            rankings, weights = self._search_query(normalized)
            all_rankings.extend(rankings)
            ranking_weights.extend(weight * weight_scale for weight in weights)

        add_query(query, 1.0)
        for clause in self._query_clauses(query):
            add_query(clause, 0.75)

        if self.query_expander is not None and self.max_query_expansions:
            initial_candidates = reciprocal_rank_fusion(
                all_rankings,
                rrf_k=self.rrf_k,
                weights=ranking_weights,
            )
            expansion_queries = self.query_expander(
                query,
                [candidate.document for candidate in initial_candidates[:4]],
            )
            if not isinstance(expansion_queries, (list, tuple)):
                raise TypeError("query_expander must return a list of query strings.")
            for expansion in expansion_queries[:self.max_query_expansions]:
                if not isinstance(expansion, str):
                    raise TypeError("query_expander results must be strings.")
                add_query(expansion, 0.75)

        return all_rankings, ranking_weights, search_queries

    def invoke(self, query):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must not be empty.")

        query = query.strip()
        all_rankings, ranking_weights, search_queries = self._search_rankings(query)
        candidates = reciprocal_rank_fusion(
            all_rankings,
            rrf_k=self.rrf_k,
            weights=ranking_weights,
        )
        if self.reranker is not None and candidates:
            rerank_candidates = candidates[:self.rerank_candidates]
            document_texts = [
                candidate.document.page_content for candidate in rerank_candidates
            ]
            for search_query in search_queries:
                reranker_scores = self.reranker(search_query, document_texts)
                if len(reranker_scores) != len(rerank_candidates):
                    raise ValueError(
                        "The reranker must return one score per candidate document."
                    )
                for candidate, score in zip(rerank_candidates, reranker_scores):
                    score = float(score)
                    if not math.isfinite(score):
                        raise ValueError("The reranker returned a non-finite score.")
                    if (
                        candidate.reranker_score is None
                        or score > candidate.reranker_score
                    ):
                        candidate.reranker_score = score
                        candidate.reranker_query = search_query
            reranked = sorted(
                rerank_candidates,
                key=lambda candidate: candidate.reranker_score,
                reverse=True,
            )
            for rank, candidate in enumerate(reranked, start=1):
                candidate.reranker_rank = rank
            candidates = reranked

        max_fusion = candidates[0].fusion_score if candidates else 0.0
        keyword_max = max(
            (candidate.keyword_score for candidate in candidates),
            default=0.0,
        )

        ranked_documents = []
        for candidate in candidates:
            has_dense_evidence = candidate.dense_score >= self.minimum_dense_score
            has_keyword_evidence = (
                candidate.keyword_score >= self.minimum_keyword_score
                and candidate.keyword_coverage >= self.minimum_keyword_coverage
            )
            has_reranker_evidence = (
                candidate.reranker_score is not None
                and candidate.reranker_score >= self.minimum_reranker_score
            )
            has_exact_keyword_evidence = (
                candidate.keyword_score >= self.minimum_keyword_score
                and candidate.keyword_coverage
                >= self.minimum_exact_keyword_coverage
            )
            if self.reranker is not None:
                has_any_evidence = (
                    has_reranker_evidence or has_exact_keyword_evidence
                )
            else:
                has_any_evidence = has_dense_evidence or has_keyword_evidence
            if not has_any_evidence:
                continue

            if candidate.reranker_rank is not None:
                reranker_rank_score = 1.0 - (
                    (candidate.reranker_rank - 1)
                    / max(1, min(len(candidates), self.rerank_candidates) - 1)
                )
                relevance_score = (
                    0.6 * reranker_rank_score
                    + 0.25 * self._scale(candidate.fusion_score, max_fusion)
                    + 0.1 * min(max(candidate.dense_score, 0.0), 1.0)
                    + 0.05 * self._scale(candidate.keyword_score, keyword_max)
                )
            else:
                relevance_score = (
                    0.5 * self._scale(candidate.fusion_score, max_fusion)
                    + 0.3 * min(max(candidate.dense_score, 0.0), 1.0)
                    + 0.2 * self._scale(candidate.keyword_score, keyword_max)
                )
            relevance_score *= candidate.source_quality
            if relevance_score < self.minimum_relevance_score:
                continue

            metadata = {
                key: value
                for key, value in candidate.document.metadata.items()
                if key not in {"_retrieval_methods", "_keyword_coverage"}
            }
            metadata["retrieval_score"] = relevance_score
            metadata["retrieval_debug"] = {
                "dense_score": candidate.dense_score,
                "dense_rank": candidate.dense_rank,
                "bm25_score": candidate.keyword_score,
                "bm25_rank": candidate.keyword_rank,
                "keyword_coverage": candidate.keyword_coverage,
                "rrf_score": candidate.fusion_score,
                "reranker_score": candidate.reranker_score,
                "reranker_rank": candidate.reranker_rank,
                "reranker_query": candidate.reranker_query,
                "methods": sorted(candidate.methods),
                "search_queries": search_queries,
            }
            source_list = sorted(candidate.sources)
            if len(source_list) > 1:
                metadata["duplicate_sources"] = source_list
            ranked_documents.append(
                (
                    relevance_score,
                    Document(
                        page_content=candidate.document.page_content,
                        metadata=metadata,
                        id=candidate.document.id,
                    ),
                )
            )

        ranked_documents.sort(key=lambda result: result[0], reverse=True)
        result_limit = self.top_k
        if re.search(r"\b(?:all|every|each|list|enumerate)\b", query, re.IGNORECASE):
            result_limit = min(self.enumerative_top_k, self.fetch_k)
        return [document for _, document in ranked_documents[:result_limit]]
