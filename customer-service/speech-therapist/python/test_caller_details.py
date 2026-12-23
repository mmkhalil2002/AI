import unittest

from caller_details import clean_name


class NameTests(unittest.TestCase):
    def test_spelled_last_name(self):
        for transcript in (
            "K H A L I L", "K-H-A-L-I-L", "K.H.A.L.I.L.", "KHA LIL",
            "Kay aitch A ell eye ell", "Kay H A L IL", "K H A L I el",
            "My last name is spelled K H A L I L.",
        ):
            with self.subTest(transcript=transcript):
                self.assertEqual(clean_name(transcript), "Khalil")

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
