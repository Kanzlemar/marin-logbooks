# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Independent attendance ledgers. Each write returns a replacement record."""

from collections.abc import Callable
from dataclasses import dataclass
from random import Random

GROUPS = ("East", "West", "Central")
type Record = dict[str, int]


class Rejected(Exception):
    """The transaction would violate an application constraint."""


def ticket_book(size: int, rng: Random) -> Record:
    return dict(
        headcount=size,
        unused_vouchers=rng.randint(2, 6),
        pending_returns=rng.randint(5, 10),
        returns_on_hold=rng.randint(1, 3),
        fee_cents=rng.randint(30, 90),
        waitlisted=rng.randint(5, 14),
        capacity=size + rng.randint(7, 12),
        price_cents=rng.randrange(500, 1800),
        refunded_cents=0,
    )


def redeem_vouchers(r: Record, vouchers: int) -> Record:
    if vouchers > r["unused_vouchers"] or r["headcount"] + vouchers > r["capacity"]:
        raise Rejected("unavailable")
    return dict(r, headcount=r["headcount"] + vouchers, unused_vouchers=r["unused_vouchers"] - vouchers)


def refund_tickets(r: Record, tickets: int, refund_cents: int) -> Record:
    if tickets > r["pending_returns"] - r["returns_on_hold"]:
        raise Rejected("not_eligible")
    if tickets * r["price_cents"] != refund_cents + tickets * r["fee_cents"]:
        raise Rejected("incorrect_refund")
    return dict(
        r,
        headcount=r["headcount"] - tickets,
        pending_returns=r["pending_returns"] - tickets,
        refunded_cents=r["refunded_cents"] + refund_cents,
    )


def seat_waitlist(r: Record, seats: int) -> Record:
    if seats > min(r["capacity"] - r["headcount"], r["waitlisted"]):
        raise Rejected("overbooked")
    return dict(r, waitlisted=r["waitlisted"] - seats, headcount=r["headcount"] + seats)


def roster(size: int, rng: Random) -> Record:
    return dict(
        headcount=size,
        vacant_shifts=rng.randint(3, 9),
        reserves=rng.randint(3, 10),
        reported_absentees=rng.randint(1, 7),
        standby_crews=rng.randint(2, 4),
        crew_size=rng.randint(2, 4),
    )


def assign_reserves(r: Record, shifts: int) -> Record:
    if shifts > r["reserves"] or shifts > r["vacant_shifts"]:
        raise Rejected("unavailable")
    return dict(
        r, headcount=r["headcount"] + shifts, reserves=r["reserves"] - shifts, vacant_shifts=r["vacant_shifts"] - shifts
    )


def remove_absentees(r: Record, absentees: int) -> Record:
    if absentees > r["reported_absentees"]:
        raise Rejected("unreported")
    return dict(
        r,
        reported_absentees=r["reported_absentees"] - absentees,
        vacant_shifts=r["vacant_shifts"] + absentees,
        headcount=r["headcount"] - absentees,
    )


def mobilize_crews(r: Record, crews: int) -> Record:
    if crews > r["standby_crews"]:
        raise Rejected("unavailable")
    return dict(r, headcount=r["headcount"] + crews * r["crew_size"], standby_crews=r["standby_crews"] - crews)


def hotel_register(size: int, rng: Random) -> Record:
    return dict(
        headcount=size,
        confirmed_arrivals=rng.randint(3, 11),
        unconfirmed_arrivals=rng.randint(1, 4),
        scheduled_departures=rng.randint(2, 7),
        occupied_annex_rooms=rng.randint(2, 5),
        guests_per_annex_room=rng.randint(2, 3),
        vacant_beds=40,
    )


def check_in(r: Record, arrivals: int) -> Record:
    if arrivals > min(r["confirmed_arrivals"], r["vacant_beds"]):
        raise Rejected("no_booking")
    return dict(
        r,
        confirmed_arrivals=r["confirmed_arrivals"] - arrivals,
        headcount=r["headcount"] + arrivals,
        vacant_beds=r["vacant_beds"] - arrivals,
    )


def check_out(r: Record, departures: int) -> Record:
    if departures > r["scheduled_departures"]:
        raise Rejected("unscheduled")
    return dict(
        r,
        scheduled_departures=r["scheduled_departures"] - departures,
        headcount=r["headcount"] - departures,
        vacant_beds=r["vacant_beds"] + departures,
    )


def relocate_annex(r: Record, rooms: int) -> Record:
    guests = rooms * r["guests_per_annex_room"]
    if rooms > r["occupied_annex_rooms"] or guests > r["vacant_beds"]:
        raise Rejected("overbooked")
    return dict(
        r,
        occupied_annex_rooms=r["occupied_annex_rooms"] - rooms,
        vacant_beds=r["vacant_beds"] - guests,
        headcount=r["headcount"] + guests,
    )


def enrollment(size: int, rng: Random) -> Record:
    return dict(
        headcount=size,
        satellite_size=rng.randint(5, 12),
        duplicates=rng.randint(1, 4),
        pending_withdrawals=rng.randint(2, 6),
        free_seats=rng.randint(12, 18),
        teams_waiting=rng.randint(2, 7),
        team_size=rng.randint(3, 5),
    )


def merge_sections(r: Record, new_students: int) -> Record:
    if new_students != r["satellite_size"] - r["duplicates"] or new_students > r["free_seats"]:
        raise Rejected("invalid_merge")
    return dict(
        r,
        satellite_size=0,
        duplicates=0,
        headcount=r["headcount"] + new_students,
        free_seats=r["free_seats"] - new_students,
    )


def drop_enrollments(r: Record, withdrawals: int) -> Record:
    if withdrawals > r["pending_withdrawals"]:
        raise Rejected("unrequested")
    return dict(
        r,
        pending_withdrawals=r["pending_withdrawals"] - withdrawals,
        headcount=r["headcount"] - withdrawals,
        free_seats=r["free_seats"] + withdrawals,
    )


def enroll_teams(r: Record, teams: int) -> Record:
    students = teams * r["team_size"]
    if teams > r["teams_waiting"] or students > r["free_seats"]:
        raise Rejected("overbooked")
    return dict(
        r,
        headcount=r["headcount"] + students,
        free_seats=r["free_seats"] - students,
        teams_waiting=r["teams_waiting"] - teams,
    )


@dataclass(frozen=True)
class Attendance:
    initialize: Callable[[int, Random], Record]
    actions: tuple[Callable[..., Record], ...]

    def records(self, rng: Random) -> dict[str, Record]:
        sizes = [rng.randint(26, 40), rng.randint(76, 95)]
        rng.shuffle(sizes)
        # Central can substitute for West in the wrong-group control. Keep both pairs
        # far enough apart for even the overflow orders to be positive.
        sizes.append(rng.randint(26, 40) if sizes[1] <= 40 else rng.randint(76, 95))
        return {group: self.initialize(size, rng) for group, size in zip(GROUPS, sizes, strict=True)}


ATTENDANCE = {
    "tickets": Attendance(ticket_book, (redeem_vouchers, refund_tickets, seat_waitlist)),
    "staff": Attendance(roster, (assign_reserves, remove_absentees, mobilize_crews)),
    "hotel": Attendance(hotel_register, (check_in, check_out, relocate_annex)),
    "classes": Attendance(enrollment, (merge_sections, drop_enrollments, enroll_teams)),
}
