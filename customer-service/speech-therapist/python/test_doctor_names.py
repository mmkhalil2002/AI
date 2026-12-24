import unittest

from doctor_names import matching_doctors, doctor_name_hints, spoken_doctor_choice, rank_doctors


class DoctorMatchingTests(unittest.TestCase):
    def test_unfamiliar_roster(self):
        doctors = {1: "Dr. Zélia Morvanno", 2: "Dr. Ren Okazaki", 3: "Dr. Can Özdemir"}
        for speech, expected in (("Zelia", 1), ("Morvano", 1), ("Oka Zaki", 2),
                                 ("R E N", 2), ("Can", 3), ("Ozdemir", 3)):
            with self.subTest(speech=speech):
                self.assertEqual(matching_doctors(speech, doctors), [expected])
        self.assertIn("morvano", doctor_name_hints(doctors.values()).split(", "))
        self.assertEqual(matching_doctors("unrelated", doctors), [])

    def test_clipped_surname_narrows_menu(self):
        doctors = {1: "Dr. Sarah Smith", 2: "Dr. Alaa Khalil", 3: "Dr. Esraa Khalil"}
        hints = doctor_name_hints(doctors.values()).split(", ")
        for hint in ("Cal", "Kal", "Khal"):
            self.assertIn(hint, hints)
        self.assertNotIn("Cal", doctor_name_hints(["Dr. Sarah Smith"]))
        self.assertEqual(matching_doctors("H. No.", doctors), [])
        for speech in ("K.", "Khal", "Cal cal.", "Cal", "Kal", "Khalil", "Khaleel.", "Khaleel. Extra words."):
            self.assertEqual(matching_doctors(speech, doctors), [2, 3])
        self.assertEqual(matching_doctors("Cal cal.", {**doctors, 4: "Cal Smith"}), [4])
        self.assertEqual(matching_doctors("Can.", doctors), [])
        self.assertEqual(matching_doctors("S.", doctors), [])
        choices = {key: doctors[key] for key in (2, 3)}
        self.assertEqual(matching_doctors("Alaa", choices), [2])
        self.assertEqual(matching_doctors("Esraa", choices), [3])

    def test_general_weighted_ranking(self):
        doctors = {1: "Yuki Tanaka", 2: "Yuki Tanabe", 3: "Wei Zhang"}
        ranked = rank_doctors("Yuki Tanaka", doctors)
        self.assertEqual(ranked, [(1, 100), (2, 50), (3, 0)])
        self.assertEqual(matching_doctors("Yuki Tanaka", doctors), [1])
        self.assertEqual(matching_doctors("Yuki Tanakka", doctors), [1])
        self.assertEqual(matching_doctors("Yuki", doctors), [1, 2])
        self.assertEqual(matching_doctors("Wei Jhang", doctors), [3])

    def test_spelling_from_roster(self):
        doctors = {1: "Dr. Wei Zhang", 2: "Dr. Yuki Tanaka", 3: "Dr. Jun Li"}
        for transcript, expected in (("Z H A N G", 1), ("T-A-N-A-K-A", 2),
                                     ("L I", 3), ("Y U K I T A N A K A", 2),
                                     ("Tee A en A kay A", 2)):
            self.assertEqual(matching_doctors(transcript, doctors), [expected])

    def test_esraa_mishearing(self):
        doctors = {1: "Dr. Alaa Khalil", 2: "Dr. Esraa Khalil", 3: "Dr. Sarah Smith"}
        for speech in ("Esraa Khalil", "Esra", "Isra Khalil", "Israa"):
            self.assertEqual(matching_doctors(speech, doctors), [2])
        self.assertEqual(matching_doctors("Israel.", doctors), [2])
        self.assertEqual(matching_doctors("Israel Khalil", doctors), [2])
        doctors[4] = "Dr. Israel Jones"
        self.assertEqual(matching_doctors("Israel.", doctors), [4])

    def test_shared_khalil_and_number_fallback(self):
        doctors = {1: "Dr. Alaa Khalil", 2: "Dr. Esraa Khalil"}
        for phrase in ("Alaa Khalil", "Ala Khalil", "Alaa Khaleel"):
            self.assertIn(phrase.lower(), doctor_name_hints(doctors.values()).lower().split(", "))
            self.assertEqual(matching_doctors(phrase, doctors), [1])
        self.assertEqual(matching_doctors("I like you.", doctors), [])
        self.assertEqual(matching_doctors("Khalil", doctors), [1, 2])
        for phrase in ("Three.", "3", "option three", "number three please"):
            self.assertEqual(spoken_doctor_choice(phrase, {"3": 1}), 1)
        self.assertIsNone(spoken_doctor_choice("three", {"1": 2}))

    def test_partial_doctor_names(self):
        doctors = {1: "Dr. Alaa Khalil", 2: "Omar Smith"}
        for speech in ("Khal", "Doctor Hali", "lil", "Ala Khal"):
            self.assertEqual(matching_doctors(speech, doctors), [1])
        self.assertEqual(matching_doctors("Kh", doctors), [])
        doctors[3] = "Omar Khalid"
        self.assertEqual(matching_doctors("Khal", doctors), [1, 3])
        self.assertEqual(matching_doctors("Ala Khal", doctors), [1])
        self.assertEqual(matching_doctors("Khalid", doctors), [3])

    def test_twilio_ala_for_alaa(self):
        doctors = {1: "Dr. Alaa Khalil", 2: "Omar Smith"}
        self.assertEqual(matching_doctors("Ala", doctors), [1])
        doctors[3] = "Alaa Jones"
        self.assertEqual(matching_doctors("Ala", doctors), [1, 3])
        self.assertEqual(matching_doctors("Doctor Ala Jones", doctors), [3])

    def test_shared_surname(self):
        doctors = {1: "Dr. Mohamed Khalil", 2: "Omar Khalil", 3: "Mohammed Smith"}
        self.assertEqual(matching_doctors("Doctor Mohammed Khalil please", doctors), [1])
        self.assertEqual(matching_doctors("Khalil", doctors), [1, 2])
        self.assertEqual(matching_doctors("Omar", doctors), [2])

    def test_best_approximate_match(self):
        doctors = {1: "Jane Johnson", 2: "Alex Johnston"}
        self.assertEqual(matching_doctors("Jonson", doctors), [1])
        self.assertEqual(matching_doctors("John", doctors), [1])
        self.assertEqual(matching_doctors("Johnston", doctors), [2])

    def test_variants_and_unknown(self):
        doctors = {1: "Sarah Lee", 2: "Sara Lee"}
        self.assertEqual(matching_doctors("Sara Lee", doctors), [2])
        self.assertEqual(matching_doctors("Sara", {1: "Sarah Lee"}), [1])
        for speech in ("", "doctor please", "unrelated"):
            self.assertEqual(matching_doctors(speech, doctors), [])
