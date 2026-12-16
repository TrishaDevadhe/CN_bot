import sys
import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import create_vector_db
from hybrid_retriever import (
    BM25Index,
    HybridRetriever,
    reciprocal_rank_fusion,
    tokenize,
)
from load_company_data import load_company_documents


class HybridRetrieverTests(unittest.TestCase):
    TEST_QUERY_EXPANSIONS = {
        "what is the long-term mission of the organization?": [
            "company mission and vision",
        ],
        "office locations?": ["company office locations"],
        "office location?": ["company office locations"],
        "what is the company's office address?": ["company office locations"],
        "where are cloudnexus offices located?": ["company office locations"],
        "cloudnexus office location": ["company office locations"],
        "what does the internet and email policy say?": [
            "internet and email acceptable use policy",
        ],
        "what limits apply to personal browsing and work messages?": [
            "internet and email acceptable use policy",
        ],
        "what department is the data engineer intern assigned to?": [
            "department assignment Data Engineer Intern",
        ],
    }

    @classmethod
    def setUpClass(cls):
        cls.documents = load_company_documents()
        cls.cross_encoder = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            device="cpu",
        )
        cls.index_directory = tempfile.TemporaryDirectory(
            prefix="cloudnexus-retrieval-tests-"
        )
        create_vector_db.QDRANT_PATH = Path(cls.index_directory.name)
        cls.vector_store = create_vector_db.create_vector_database()
        cls.retriever = HybridRetriever(
            vector_store=cls.vector_store,
            embeddings=cls.vector_store.embeddings,
            documents=cls.documents,
            top_k=10,
            fetch_k=30,
            reranker=cls._rerank,
            query_expander=cls._expand_test_queries,
            minimum_reranker_score=-1.0,
        )

    @classmethod
    def _expand_test_queries(cls, query, candidate_documents):
        return cls.TEST_QUERY_EXPANSIONS.get(query.casefold(), [])

    @classmethod
    def _rerank(cls, query, document_texts):
        return cls.cross_encoder.predict(
            [(query, text) for text in document_texts],
            batch_size=16,
            show_progress_bar=False,
        )

    @classmethod
    def tearDownClass(cls):
        cls.vector_store.client.close()
        cls.index_directory.cleanup()

    def _retrieve(self, query):
        return self.retriever.invoke(query)

    def test_qdrant_contains_every_loaded_corpus_chunk(self):
        stored_count = self.vector_store.client.count(
            collection_name=create_vector_db.COLLECTION_NAME,
            exact=True,
        ).count
        self.assertEqual(stored_count, len(self.documents))

    def test_company_vision_and_mission_wordings(self):
        for query, evidence in (
            ("CloudNexus vision and mission", "global leader"),
            (
                "What is the long-term mission of the organization?",
                "redefine the IT landscape",
            ),
        ):
            with self.subTest(query=query):
                context = "\n".join(
                    document.page_content for document in self._retrieve(query)
                ).casefold()
                self.assertIn(evidence.casefold(), context)

    def test_employee_profile_exact_and_conversational_queries(self):
        for query in (
            "What is Aditya Kumar's designation and joining date?",
            "When did Aditya start working there and what does he do?",
        ):
            with self.subTest(query=query):
                context = "\n".join(
                    document.page_content for document in self._retrieve(query)
                ).casefold()
                self.assertIn("21 sept 2026", context)
                self.assertIn("software development engineer", context)

    def test_office_location_field_is_retrieved(self):
        context = "\n".join(
            document.page_content for document in self._retrieve("office location?")
        ).casefold()
        self.assertIn("office_locations", context)
        self.assertIn("bhopal", context)
        self.assertIn("hyderabad", context)

    def test_company_office_locations_are_found_across_query_wordings(self):
        for query in (
            "office locations?",
            "What is the company's office address?",
            "Where are CloudNexus offices located?",
            "CloudNexus office location",
        ):
            with self.subTest(query=query):
                results = self._retrieve(query)
                location_documents = [
                    document
                    for document in results
                    if document.metadata.get("source")
                    == "data/company_profile.json"
                    and document.metadata.get("section", "").startswith(
                        "office_locations"
                    )
                ]
                self.assertTrue(location_documents)
                context = "\n".join(
                    document.page_content for document in location_documents
                ).casefold()
                self.assertIn("bhopal, mp", context)
                self.assertIn("hyderabad", context)

    def test_scalar_arrays_keep_field_and_parent_identity_context(self):
        location_document = next(
            document
            for document in self.documents
            if document.metadata.get("source") == "data/company_profile.json"
            and document.metadata.get("section") == "office_locations"
        )
        self.assertIn("office_locations", location_document.page_content)
        self.assertIn("cloudnexus", location_document.page_content.casefold())
        self.assertIn("bhopal, mp", location_document.page_content.casefold())
        self.assertIn("hyderabad", location_document.page_content.casefold())

    def test_search_diagnostics_include_hybrid_scores_and_query_variants(self):
        result = self._retrieve("CloudNexus vision and mission")[0]
        debug = result.metadata["retrieval_debug"]
        self.assertIn("dense_score", debug)
        self.assertIn("bm25_score", debug)
        self.assertIn("rrf_score", debug)
        self.assertIn("search_queries", debug)
        self.assertIn("CloudNexus vision and mission", debug["search_queries"])

    def test_query_expansion_and_reranking_are_used_without_category_rules(self):
        def expand_query(query, candidate_documents):
            self.assertEqual(query, "CloudNexus office location")
            self.assertTrue(candidate_documents)
            return ["company office locations"]

        def rerank(query, document_texts):
            return [
                1.0 if "office_locations" in text.casefold() else -1.0
                for text in document_texts
            ]

        retriever = HybridRetriever(
            self.vector_store,
            self.vector_store.embeddings,
            self.documents,
            top_k=5,
            fetch_k=30,
            reranker=rerank,
            query_expander=expand_query,
            minimum_reranker_score=-1.0,
        )
        results = retriever.invoke("CloudNexus office location")
        self.assertTrue(results)
        self.assertTrue(
            results[0].metadata.get("section", "").startswith("office_locations")
        )
        self.assertIn(
            "company office locations",
            results[0].metadata["retrieval_debug"]["search_queries"],
        )
        self.assertEqual(results[0].metadata["retrieval_debug"]["reranker_rank"], 1)

    def test_plural_enumeration_query_finds_singular_job_titles(self):
        context = "\n".join(
            document.page_content for document in self._retrieve("list all leads")
        ).casefold()
        self.assertIn("development lead", context)
        self.assertIn("team lead", context)

    def test_holiday_calendar_exact_and_synonym_queries(self):
        for query in (
            "List mandatory holidays for 2026",
            "Which fixed public holidays are observed in 2026?",
        ):
            with self.subTest(query=query):
                results = self._retrieve(query)
                self.assertTrue(
                    any(
                        document.metadata.get("source")
                        == "data/holiday_calendars.json"
                        and "2026-" in document.page_content
                        for document in results
                    )
                )

    def test_policy_queries_retrieve_the_actual_policy_section(self):
        for query in (
            "What does the internet and email policy say?",
            "What limits apply to personal browsing and work messages?",
        ):
            with self.subTest(query=query):
                results = self._retrieve(query)
                self.assertTrue(
                    any(
                        document.metadata.get("source")
                        == "data/company_profile.json"
                        and "internet_and_email_policy"
                        in document.page_content
                        for document in results
                    )
                )

    def test_employee_project_and_experience_queries(self):
        for query, evidence in (
            ("Which projects has Bhoomi Dubey worked on?", "MediPredict"),
            (
                "What practical applications did Bhoomi Dubey develop?",
                "AI Career Recommender",
            ),
        ):
            with self.subTest(query=query):
                context = "\n".join(
                    document.page_content for document in self._retrieve(query)
                ).casefold()
                self.assertIn(evidence.casefold(), context)

    def test_department_and_designation_queries(self):
        results = self._retrieve(
            "What department is the Data Engineer Intern assigned to?"
        )
        context = "\n".join(document.page_content for document in results).casefold()
        self.assertIn("department", context)
        self.assertIn("data", context)

    def test_work_schedule_exact_and_conversational_queries(self):
        for query in (
            "What is the standard day shift work schedule?",
            "When are typical office hours during the day?",
        ):
            with self.subTest(query=query):
                context = "\n".join(
                    document.page_content for document in self._retrieve(query)
                )
                self.assertIn("10:30 AM to 7:30 PM", context)

    def test_technical_skills_exact_and_semantic_queries(self):
        for query, evidence in (
            ("What technologies are listed under DevOps practices?", "CI/CD Pipelines"),
            (
                "Which tools help automate software deployment and manage containers?",
                "Docker",
            ),
        ):
            with self.subTest(query=query):
                context = "\n".join(
                    document.page_content for document in self._retrieve(query)
                ).casefold()
                self.assertIn(evidence.casefold(), context)

    def test_multi_condition_query_retrieves_both_sections(self):
        context = "\n".join(
            document.page_content
            for document in self._retrieve(
                "Summarize CloudNexus mission and standard day shift hours."
            )
        ).casefold()
        self.assertIn("redefine the it landscape", context)
        self.assertIn("10:30 am to 7:30 pm", context)

    def test_unanswerable_query_is_filtered(self):
        results = self.retriever.invoke(
            "What is the serial number of CloudNexus's spacecraft?"
        )
        self.assertEqual(results, [])

    def test_keyword_coverage_counts_unmatched_terms(self):
        document = Document(
            page_content="CloudNexus provides software development services."
        )
        index = BM25Index([document])
        self.assertLess(
            index.match_coverage(
                "CloudNexus spacecraft serial number",
                document,
            ),
            0.6,
        )

    def test_query_normalization_handles_plural_forms_conservatively(self):
        self.assertEqual(tokenize("list all leads"), ["lead"])
        self.assertEqual(tokenize("office addresses"), ["office", "address"])
        self.assertEqual(
            tokenize("serial number of CloudNexus's spacecraft"),
            ["serial", "number", "cloud", "nexus", "spacecraft"],
        )
        self.assertEqual(tokenize("series and species"), ["series", "species"])
        document = Document(page_content="Job Title: Development Lead")
        index = BM25Index([document])
        self.assertEqual(index.search("list all leads", 1)[0][0], document)

    def test_parent_identity_fields_remain_searchable_and_are_preserved(self):
        document = next(
            item
            for item in self.documents
            if item.metadata.get("source") == "data/company_profile.json"
            and item.metadata.get("section", "").startswith("solutions_and_domains")
        )
        self.assertIn("company_name:", document.page_content)
        self.assertIn("CloudNexus", document.page_content)
        self.assertIn("company_name:", document.metadata["parent_metadata"])

    def test_rrf_deduplicates_content_and_keeps_source_provenance(self):
        first = Document(page_content="Shared fact", metadata={"source": "first.txt"})
        second = Document(page_content="Shared fact", metadata={"source": "second.txt"})
        results = reciprocal_rank_fusion(
            [[(first, 0.8)], [(second, 0.7)]],
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].sources, {"first.txt", "second.txt"})


if __name__ == "__main__":
    unittest.main()
