from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path

from examples import action_queue, batch_records, document_search, service_workflow


class ServiceTests(unittest.TestCase):
    def test_quote_uses_python_and_merges_missing_slot(self):
        service = service_workflow
        with closing(service.demo_database()) as db:
            first = service.route_request(
                service.Request("quote", service="translation"), db=db, customer_id="customer-demo"
            )
            self.assertEqual(first.status, "clarify")
            final = service.route_request(
                service.Request("quote", units=3), db=db, customer_id="customer-demo", pending=first.pending
            )
            self.assertEqual(final, service.Decision("ok", "Quote: USD 120.00"))

    def test_new_intent_does_not_inherit_old_fields(self):
        service = service_workflow
        initial = service.Request("quote", service="review", units=3)
        current = service.Request("order_status", order_id="ORD-001")
        self.assertEqual(service.merge_turn(initial, current), current)

    def test_order_lookup_is_scoped_by_current_customer(self):
        service = service_workflow
        with closing(service.demo_database()) as db:
            order = service.Request("order_status", order_id="ORD-001")
            self.assertEqual(service.route_request(order, db=db, customer_id="customer-demo").status, "ok")
            self.assertEqual(service.route_request(order, db=db, customer_id="customer-other").status, "not_found")
            self.assertIsNone(service.find_order(db, "customer-demo", "ORD-'001"))

    def test_invalid_units_are_rejected(self):
        for value in (0, 101, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    service_workflow.quote_amount("translation", value)


class DocumentTests(unittest.TestCase):
    def test_chunk_windows_keep_offsets_and_stop_at_end(self):
        chunks = document_search.chunk_text("one.txt", "abcdefghij", size=4, overlap=1)
        self.assertEqual([(item.offset, item.text) for item in chunks], [(0, "abcd"), (3, "defg"), (6, "ghij")])
        self.assertEqual(len({item.id for item in chunks}), 3)
        self.assertEqual(document_search.chunk_text("blank.txt", " "), [])
        with self.assertRaises(ValueError):
            document_search.chunk_text("one.txt", "abc", size=2, overlap=2)

    def test_reads_supported_documents_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sub").mkdir()
            (root / "sub" / "rules.md").write_text("receipt", encoding="utf-8")
            (root / "ignore.csv").write_text("receipt", encoding="utf-8")
            chunks = document_search.read_documents(root)
            self.assertEqual(chunks, [document_search.Chunk("sub/rules.md", 0, "receipt")])

    def test_ranking_counts_multiple_chunks_from_one_source_once(self):
        chunk = document_search.Chunk
        hits = document_search.rank_sources(
            "receipt", [chunk("a", 0, "receipt"), chunk("a", 4, "receipt"), chunk("b", 0, "receipt")],
            top_k=2,
        )
        self.assertEqual([hit.source for hit in hits], ["a", "b"])

    def test_metrics_distinguish_hit_recall_mrr_and_no_answer(self):
        case = document_search.EvalCase
        expected = [
            case("partial", frozenset({"a", "b"})),
            case("miss", frozenset({"a"})),
            case("unknown", frozenset()),
        ]
        ranking = {"partial": ["x", "a", "a", "b"], "miss": ["x"], "unknown": []}
        report = document_search.measure(expected, ranking.__getitem__, top_k=2)
        self.assertEqual(report["hit_rate_at_k"], 0.5)
        self.assertEqual(report["recall_at_k"], 0.25)
        self.assertEqual(report["mrr_at_k"], 0.25)
        self.assertEqual(report["empty_result_rate_on_unanswerable"], 1)
        self.assertIsNone(document_search.measure([], ranking.__getitem__)["mrr_at_k"])

    def test_labeled_cases_accept_file_ids_and_reject_string_as_list(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.json"
            path.write_text(json.dumps([{"question": "a", "relevant_sources": ["a.txt"]}]), encoding="utf-8")
            self.assertEqual(document_search.read_eval_cases(path)[0].relevant_sources, {"a.txt"})
            path.write_text(json.dumps([{"question": "a", "relevant_sources": "a.txt"}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                document_search.read_eval_cases(path)


class BatchTests(unittest.TestCase):
    def test_retries_only_temporary_failures(self):
        calls = []
        waits = []

        def fail_then_return():
            calls.append(True)
            if len(calls) < 3:
                raise TimeoutError()
            return "done"

        result = batch_records.call_with_retry(
            fail_then_return, lambda error: isinstance(error, TimeoutError), sleep=waits.append
        )
        self.assertEqual(result, "done")
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(waits), 2)
        with self.assertRaises(ValueError):
            batch_records.call_with_retry(lambda: int("bad"), lambda error: False, sleep=self.fail)

    def test_retry_budget_is_honored(self):
        waits = []

        def fail():
            raise TimeoutError()

        with self.assertRaises(TimeoutError):
            batch_records.call_with_retry(fail, lambda error: True, attempts=2, sleep=waits.append)
        self.assertEqual(len(waits), 1)

    def test_worker_failures_do_not_erase_other_results_or_reorder(self):
        fast_finished = threading.Event()

        def worker(text):
            if text == "slow" and not fast_finished.wait(3):
                raise RuntimeError("The second record should run in parallel")
            if text == "fast":
                fast_finished.set()
            if text == "bad":
                raise LookupError()
            return {"summary": text}

        results = batch_records.process_batch(["slow", "fast", "", "bad"], worker, workers=2)
        self.assertEqual([result.index for result in results], [0, 1, 2, 3])
        self.assertEqual([result.value for result in results[:2]], [{"summary": "slow"}, {"summary": "fast"}])
        self.assertEqual([result.error for result in results[2:]], ["ValueError", "LookupError"])


class ActionTests(unittest.TestCase):
    def test_duplicate_prepare_and_confirm_are_idempotent(self):
        with closing(sqlite3.connect(":memory:")) as db:
            action_queue.initialize(db)
            prepare = lambda: action_queue.prepare_action(db, "me", "req", "review", 2)
            pending = prepare()
            self.assertEqual(pending.state, "pending")
            self.assertEqual(prepare(), pending)
            confirmed = action_queue.transition_action(db, "me", "req", "confirmed")
            self.assertEqual(confirmed.state, "confirmed")
            self.assertEqual(action_queue.transition_action(db, "me", "req", "confirmed"), confirmed)
            self.assertEqual(prepare(), confirmed)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM actions").fetchone()[0], 1)

    def test_different_payload_other_customer_and_conflicting_states(self):
        with closing(sqlite3.connect(":memory:")) as db:
            action_queue.initialize(db)
            action_queue.prepare_action(db, "me", "req", "review", 2)
            with self.assertRaises(ValueError):
                action_queue.prepare_action(db, "me", "req", "review", 3)
            with self.assertRaises(LookupError):
                action_queue.transition_action(db, "other", "req", "confirmed")
            action_queue.transition_action(db, "me", "req", "cancelled")
            with self.assertRaises(ValueError):
                action_queue.transition_action(db, "me", "req", "confirmed")
            self.assertEqual(action_queue.get_action(db, "me", "req").state, "cancelled")

    def test_confirmation_can_be_retried_after_reopening_database(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "actions.sqlite"
            with closing(sqlite3.connect(path)) as db:
                action_queue.initialize(db)
                action_queue.prepare_action(db, "me", "req", "translation", 1)
                confirmed = action_queue.transition_action(db, "me", "req", "confirmed")
            with closing(sqlite3.connect(path)) as reopened:
                self.assertEqual(action_queue.transition_action(reopened, "me", "req", "confirmed"), confirmed)


if __name__ == "__main__":
    unittest.main()
