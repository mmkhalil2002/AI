import unittest

from caller_details import clean_name, first_name_choices, correction_fields


class NameTests(unittest.TestCase):
    def test_select_detail(self):
        for digit, field in enumerate(("first_name", "last_name", "address"), 1):
            self.assertEqual(correction_fields("no, my " + field.replace("_", " ")), (field,))
            self.assertEqual(correction_fields("", str(digit), True), (field,))
            self.assertEqual(correction_fields("", str(digit)), ())
        self.assertEqual(correction_fields("first name and address"), ("first_name", "address"))
        self.assertEqual(correction_fields("two and three", choosing=True), ("last_name", "address"))
        self.assertEqual(correction_fields("both names"), ("first_name", "last_name"))
        self.assertEqual(correction_fields("all three"), ("first_name", "last_name", "address"))
        self.assertEqual(correction_fields("", "313", True), ("first_name", "address"))

    def test_confirm_misheard_vowel(self):
        raw = "M, o h.  E m, e d."
        self.assertEqual(clean_name(raw), "Mohemed")
        self.assertEqual(first_name_choices(raw), ("Mohamed", "Mohemed"))
        for text in ("M O H A M E D", "Mohemed", "M O H A M M E D", "Z E L I A"):
            self.assertIsNone(first_name_choices(text))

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
