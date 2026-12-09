import unittest

from match_utils import meme_evenement


class MemeEvenementTests(unittest.TestCase):
    def test_same_event_id_merges_bookmakers(self):
        first = {"sport": "soccer_france_ligue_one", "event_id": "event-1"}
        second = {"sport": "soccer_france_ligue_one", "event_id": "event-1"}

        self.assertTrue(meme_evenement(first, second))

    def test_different_event_ids_do_not_merge_similar_team_names(self):
        first = {
            "sport": "soccer_france_ligue_one",
            "event_id": "event-1",
            "home": "Paris Saint-Germain",
            "away": "Olympique Marseille",
        }
        second = {
            "sport": "soccer_france_ligue_one",
            "event_id": "event-2",
            "home": "Paris Saint-Germain U21",
            "away": "Olympique Marseille U21",
        }

        self.assertFalse(meme_evenement(first, second))

    def test_missing_ids_require_exact_teams_and_kickoff(self):
        first = {
            "sport": "soccer_france_ligue_one",
            "home": "Équipe A",
            "away": "Équipe B",
            "commence_time": "2026-12-09T18:00:00Z",
        }
        same_match = {
            **first,
            "home": "équipe a",
        }
        different_kickoff = {**first, "commence_time": "2026-12-10T18:00:00Z"}

        self.assertTrue(meme_evenement(first, same_match))
        self.assertFalse(meme_evenement(first, different_kickoff))
