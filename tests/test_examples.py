from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from datetime import date, datetime, time, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from examples import calendar_cli as calendar
from examples import rag_tools as agent
from examples import starter_rag as rag


class StarterRagTests(unittest.TestCase):
    def test_search_finds_chinese_and_english_matches(self):
        self.assertEqual(rag.search("How do I cancel a booking?")[0].id, "cancel")
        self.assertEqual(rag.search("预约取消要提前多久？")[0].id, "cancel")
        self.assertEqual(rag.search("booking", top_k=0), [])

    def test_empty_retrieval_skips_model(self):
        def unexpected_generator(*args):
            self.fail("The generator should be skipped when retrieval is empty")

        self.assertEqual(
            rag.chat("volcano", rag.search, unexpected_generator),
            {"message": rag.NO_ANSWER, "data_source_ids": []},
        )

    def test_valid_sources_preserve_api_contract(self):
        result = rag.chat("receipt", rag.search, rag.extractive_demo)
        self.assertEqual(set(result), {"message", "data_source_ids"})
        self.assertEqual(result["data_source_ids"], ["receipt"])

    def test_unknown_source_is_rejected(self):
        result = rag.chat("receipt", rag.search, lambda *args: rag.Answer("Unknown", ["invented"]))
        self.assertEqual(result["data_source_ids"], [])
        self.assertEqual(result["message"], rag.NO_ANSWER)

    def test_blank_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "required"):
            rag.chat(" ", rag.search, rag.extractive_demo)


def call(query="receipt", *, call_id="c1", name="search_faq"):
    return SimpleNamespace(
        type="function_call", name=name, arguments=json.dumps({"query": query}), call_id=call_id
    )


class AgentTests(unittest.TestCase):
    def test_dispatch_rejects_unknown_tool_and_invalid_arguments(self):
        self.assertEqual(agent.dispatch(call(name="unexpected"))["error"], "unknown_tool")
        self.assertEqual(agent.dispatch(call(query=123))["error"], "invalid_query")
        broken = SimpleNamespace(name="search_faq", arguments="{")
        self.assertEqual(agent.dispatch(broken)["error"], "invalid_json")

    def test_preserves_reasoning_and_matches_every_tool_result(self):
        reasoning = SimpleNamespace(type="reasoning")
        first_call, second_call = call(call_id="first"), call("cancel", call_id="second")

        def create(**kwargs):
            if len(kwargs["input"]) == 1:
                return SimpleNamespace(status="completed", output=[reasoning, first_call, second_call])
            self.assertIs(kwargs["input"][1], reasoning)
            self.assertEqual([item["call_id"] for item in kwargs["input"][-2:]], ["first", "second"])
            results = [json.loads(item["output"]) for item in kwargs["input"][-2:]]
            self.assertEqual([item["documents"][0]["id"] for item in results], ["receipt", "cancel"])
            return SimpleNamespace(status="completed", output=[], output_text="Grounded answer")

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        self.assertEqual(agent.ask_with_tools(client, "test", "question"), "Grounded answer")

    def test_empty_search_and_model_answer_without_tools_are_rejected(self):
        client = SimpleNamespace(responses=agent.DemoResponses())
        self.assertEqual(agent.ask_with_tools(client, "test", "volcano"), rag.NO_ANSWER)

        def create(**kwargs):
            return SimpleNamespace(status="completed", output=[], output_text="Unsupported")

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        self.assertEqual(agent.ask_with_tools(client, "test", "question"), rag.NO_ANSWER)

    def test_tool_round_limit(self):
        choices = []

        def create(**kwargs):
            choices.append(kwargs["tool_choice"])
            return SimpleNamespace(status="completed", output=[call()])

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with self.assertRaisesRegex(RuntimeError, "round limit"):
            agent.ask_with_tools(client, "test", "question", max_rounds=1)
        self.assertEqual(choices, ["auto", "none"])

    def test_incomplete_model_response_is_reported(self):
        create = lambda **kwargs: SimpleNamespace(status="incomplete")
        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            agent.ask_with_tools(client, "test", "question")


UTC = timezone.utc
NOW = datetime(2030, 1, 7, 8, tzinfo=UTC)
DRAFT = calendar.Draft("create", "Review", "today", "10:00", 30)


class CalendarTests(unittest.TestCase):
    def test_create_round_trips_and_summary_reads_correct_day(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "calendar.json")
            status, event = calendar.apply_draft(DRAFT, path, NOW, UTC)
            self.assertEqual(status, "created")
            self.assertEqual(event.start, "2030-01-07T10:00:00+00:00")
            summary = calendar.Draft("summary", None, None, None, None)
            self.assertEqual(calendar.apply_draft(summary, path, NOW, UTC), ("summary", [event]))

    def test_conflict_and_missing_inputs_leave_calendar_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "calendar.json")
            calendar.apply_draft(DRAFT, path, NOW, UTC)
            original = path.read_bytes()
            invalid_requests = (
                (replace(DRAFT, clock="10:15"), "overlaps"),
                (replace(DRAFT, clock=None), "exact time"),
                (replace(DRAFT, day=None), "date"),
                (replace(DRAFT, clock="08:00"), "future"),
                (replace(DRAFT, minutes=True), "duration"),
            )
            for draft, message in invalid_requests:
                with self.subTest(draft=draft):
                    with self.assertRaisesRegex(ValueError, message):
                        calendar.apply_draft(draft, path, NOW, UTC)
                    self.assertEqual(path.read_bytes(), original)

    def test_adjacent_events_and_relative_date(self):
        first = calendar.build_event(DRAFT, [], NOW, UTC)
        second = calendar.build_event(replace(DRAFT, clock="10:30"), [first], NOW, UTC)
        self.assertEqual(first.end, second.start)
        tomorrow = calendar.build_event(replace(DRAFT, day="tomorrow"), [], NOW, UTC)
        self.assertEqual(tomorrow.start[:10], "2030-01-08")

    def test_invalid_json_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "calendar.json")
            path.write_text("{", encoding="utf-8")
            with self.assertRaises(ValueError):
                calendar.apply_draft(DRAFT, path, NOW, UTC)
            self.assertEqual(path.read_text(encoding="utf-8"), "{")

    def test_available_slots_use_buffer_and_hide_titles(self):
        meeting = calendar.build_event(DRAFT, [], NOW, UTC)
        gaps = calendar.available_slots([meeting], NOW.date(), UTC)
        self.assertEqual([(start.time(), end.time()) for start, end in gaps], [
            (time(9), time(9, 45)),
            (time(10, 45), time(17)),
        ])
        self.assertEqual(calendar.available_slots([meeting], date(2030, 1, 12), UTC), [])

    def test_nonexistent_and_ambiguous_dst_times(self):
        try:
            zone = ZoneInfo("America/New_York")
        except ZoneInfoNotFoundError:
            self.skipTest("Install tzdata for IANA time zone tests")
        for day, clock in [(date(2025, 3, 9), time(2, 30)), (date(2025, 11, 2), time(1, 30))]:
            with self.subTest(day=day, clock=clock):
                with self.assertRaisesRegex(ValueError, "ambiguous or does not exist"):
                    calendar.resolve_local(day, clock, zone)


if __name__ == "__main__":
    unittest.main()
