import unittest

from caller_details import clean_name


class NameTests(unittest.TestCase):
    def test_spelled_first_name(self):
        for transcript in (
            "M O H A M E D", "M-O-H-A-M-E-D", "M, oh, H, A, M, E, D.",
            "Em oh aitch A em ee dee", "MO H A MED", "M 0 H A M E D",
            "It's spelled M O H A M E D.",
        ):
            with self.subTest(transcript=transcript):
                self.assertEqual(clean_name(transcript), "Mohamed")

    def test_preserve_names(self):
        for name in ("Mohammed", "Alaa", "Khalil", "Omar", "Anne-Marie", "De La Cruz"):
            self.assertEqual(clean_name(name), name)
