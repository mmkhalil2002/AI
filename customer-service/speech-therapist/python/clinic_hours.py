"""Clinic scheduling rules shared by both receptionist servers."""

from calendar import isleap
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
import os

import pytz


DEFAULT_HOLIDAYS = "New Year's Day,Memorial Day,Independence Day,Labor Day,Thanksgiving,Christmas"


@lru_cache(maxsize=32)
def holiday_dates(year, holidays):
    thanksgiving = date(year, 11, 22)
    memorial_day = date(year, 5, 31)
    labor_day = date(year, 9, 1)
    named = {
        "new year's day": date(year, 1, 1),
        "memorial day": memorial_day - timedelta(days=memorial_day.weekday()),
        "independence day": date(year, 7, 4),
        "labor day": labor_day + timedelta(days=-labor_day.weekday() % 7),
        "thanksgiving": thanksgiving + timedelta(days=(3 - thanksgiving.weekday()) % 7),
        "christmas": date(year, 12, 25),
    }
    closed = set()
    for holiday in holidays:
        if holiday.casefold() in named:
            day = named[holiday.casefold()]
            closed.add(day)
            if day.weekday() in (5, 6):
                closed.add(day + timedelta(days=-1 if day.weekday() == 5 else 1))
        elif len(holiday) == 5:
            month, day = map(int, holiday.split("-"))
            if (month, day) != (2, 29) or isleap(year):
                closed.add(date(year, month, day))
        else:
            closed.add(date.fromisoformat(holiday))
    return closed


class ClinicHours:
    def __init__(self, timezone_name):
        self.timezone = pytz.timezone(timezone_name)
        self.opens = time(int(os.getenv("WORKING_HOURS_START", "8")))
        self.closes = time(int(os.getenv("WORKING_HOURS_END", "17")))
        self.lunch_start = time(int(os.getenv("LUNCH_BREAK_START_H", "12")), int(os.getenv("LUNCH_BREAK_START_M", "0")))
        self.lunch_end = time(int(os.getenv("LUNCH_BREAK_END_H", "13")), int(os.getenv("LUNCH_BREAK_END_M", "0")))
        if self.lunch_start > self.lunch_end:
            raise ValueError("The lunch break must end at or after its start.")
        self.days = {int(day) for day in os.getenv("WORKING_DAYS", "0,1,2,3,4").split(",") if day.strip()}
        if self.opens >= self.closes or not self.days or not self.days <= set(range(7)):
            raise ValueError("Set valid WORKING_HOURS_START, WORKING_HOURS_END, and WORKING_DAYS.")
        self.holidays = tuple(
            holiday.strip() for holiday in os.getenv("CLINIC_HOLIDAYS", DEFAULT_HOLIDAYS).split(",")
            if holiday.strip()
        )
        try:
            holiday_dates(2000, self.holidays)
        except ValueError as exc:
            raise ValueError("CLINIC_HOLIDAYS must use supported names, MM-DD, or YYYY-MM-DD.") from exc

    def is_holiday(self, day):
        # Observed New Year's Day can fall in December of the preceding year.
        return day in holiday_dates(day.year, self.holidays) or day in holiday_dates(day.year + 1, self.holidays)

    def overlaps_lunch(self, start, end):
        return self.lunch_start < self.lunch_end and start < self.lunch_end and end > self.lunch_start

    def rejection(self, start_iso, end_iso):
        start, end = (
            datetime.fromisoformat(value.replace("Z", "+00:00"))
            for value in (start_iso, end_iso)
        )
        start, end = (
            (stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)).astimezone(self.timezone)
            for stamp in (start, end)
        )
        if self.is_holiday(start.date()):
            return "I'm sorry, the clinic is closed for a holiday that day. What other date and time would work for you?"
        if start.weekday() not in self.days:
            return "I'm sorry, the clinic is closed that day. What other date and time would work for you?"
        if not start < end or start.date() != end.date() or not self.opens <= start.time() < end.time() <= self.closes:
            opens, closes = (value.strftime("%I:%M %p").lstrip("0") for value in (self.opens, self.closes))
            return (
                f"I'm sorry, appointments need to fit within our hours of {opens} to {closes}. "
                "What other date and time would work for you?"
            )
        if self.overlaps_lunch(start.time(), end.time()):
            opens, closes = (
                value.strftime("%I:%M %p").lstrip("0") for value in (self.lunch_start, self.lunch_end)
            )
            return (
                f"I'm sorry, the clinic is closed for lunch from {opens} to {closes}. "
                "What other date and time would work for you?"
            )
        return None
