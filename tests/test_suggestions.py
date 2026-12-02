"""On-demand suggestions: the card shows at once, the suggestion fills in after, and it is never a mark."""
import unittest
from unittest.mock import patch

import app


def context(remote_ok=True, suggestable=True):
    def item(question):
        return dict(question=question, reading="trained on labelled data", key="A type of ML",
                    rubric=[], sources=[], passages=[], action="Check the question number.",
                    reason="uncertain question id", suggestion=None, suggestable=suggestable)
    return {"id": "req-1", "remote_ok": remote_ok, "limits": [(21, 2), (22, 2)],
            "referrals": {21: item("Define supervised learning."), 22: item("Define overfitting.")}}


FOUND = {"mark": 1.5, "feedback": "Identifies labels.",
         "citation": {"title": "Supervised learning", "quote": "Uses labelled examples."}}


class OnDemandSuggestions(unittest.TestCase):
    def setUp(self):
        app._SUGGESTIONS.clear()

    def test_the_card_shows_at_once_with_a_loading_line(self):
        with patch.object(app.pipeline, "suggest_written") as ask:
            card, box, *_ = app.question_view(context(), 21)
        ask.assert_not_called()
        self.assertIn("Define supervised learning.", card)
        self.assertIn("Getting a suggestion", box)

    def test_the_suggestion_fills_in_once_and_is_never_a_mark(self):
        with patch.object(app.pipeline, "suggest_written", return_value=FOUND) as ask:
            app.fetch_suggestion(context(), 21)
            app.fetch_suggestion(context(), 21)
            box = app.suggestion_box(context(), 21)
            shown = app.question_view(context(), 21)
        self.assertEqual(ask.call_count, 1)
        self.assertIn("We suggest 1.5/2", box)
        self.assertIn("Uses labelled examples.", box)
        self.assertEqual(shown[1], box)  # reopening the question shows it straight away
        self.assertIsNone(shown[4]["value"])  # the teacher still chooses the mark

    def test_the_next_held_back_answer_is_asked_for_ahead(self):
        with patch.object(app.pipeline, "suggest_written", return_value=FOUND) as ask:
            app.prefetch_next(context(), 21, [[21, None], [22, None]])
        ask.assert_called_once()
        self.assertEqual(ask.call_args.args[0], 22)
        self.assertIn("We suggest", app.suggestion_box(context(), 22))

    def test_the_look_ahead_skips_questions_without_suggestions(self):
        held = context()
        held["limits"].insert(1, (23, 2))
        held["referrals"][23] = dict(held["referrals"][22], suggestable=False)
        with patch.object(app.pipeline, "suggest_written", return_value=FOUND) as ask:
            app.prefetch_next(held, 21, [[21, None], [23, None], [22, None]])
        self.assertEqual(ask.call_args.args[0], 22)

    def test_no_suggestion_when_the_file_may_not_go_to_gemini(self):
        with patch.object(app.pipeline, "suggest_written") as ask:
            app.fetch_suggestion(context(remote_ok=False), 21)
            box = app.question_view(context(remote_ok=False), 21)[1]
        self.assertEqual(box, "")
        ask.assert_not_called()

    def test_a_failed_suggestion_replaces_the_loading_line_with_a_note(self):
        with patch.object(app.pipeline, "suggest_written", side_effect=RuntimeError("quota")):
            app.fetch_suggestion(context(), 21)
        box = app.suggestion_box(context(), 21)
        self.assertNotIn("Getting a suggestion", box)
        self.assertIn("couldn't get a suggestion", box)

    def test_an_unchecked_suggestion_says_it_is_a_rough_guide(self):
        with patch.object(app.pipeline, "suggest_written", return_value=dict(FOUND, checked=False)):
            app.fetch_suggestion(context(), 21)
        box = app.suggestion_box(context(), 21)
        self.assertIn("We suggest 1.5/2", box)
        self.assertIn("rough guide", box)

    def test_a_low_mark_sent_to_review_shows_its_suggestion_straight_away(self):
        held = context(suggestable=False)
        held["referrals"][21].update(reader_unsure=False, suggestion=dict(
            mark=1, feedback="Names labels only.", source="Notes", quote="", checked=True))
        with patch.object(app.pipeline, "suggest_written") as ask:
            box = app.question_view(held, 21)[1]
        ask.assert_not_called()
        self.assertIn("We suggest 1/2", box)
        self.assertIn("We didn't give this mark ourselves", box)
        self.assertNotIn("rough guide", box)


if __name__ == "__main__":
    unittest.main()
