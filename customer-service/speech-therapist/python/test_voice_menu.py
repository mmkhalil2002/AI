import unittest

from voice_menu import spoken_menu_choice


class MenuTests(unittest.TestCase):
    def test_booking(self):
        for text in ("Appointment.", "An appointment please", "Schedule",
                     "Make an appointment", "make an appontment", "I want to make an appointment",
                     "Schedule an appointment", "schedule and appointment",
                     "shedule and appointnet", "I want to book an appointment"):
            with self.subTest(text=text):
                self.assertEqual(spoken_menu_choice(text), "1")

    def test_other_requests(self):
        for text, expected in (("Cancel my appointment", "2"),
                               ("Reschedule my appointment", "3"),
                               ("Change my appointment", "3"),
                               ("Don't schedule an appointment", ""),
                               ("When is my appointment?", None)):
            self.assertEqual(spoken_menu_choice(text), expected)
