# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Private CPU reference calculations from inspectable records, independent of app transactions."""

from dataclasses import dataclass
from enum import StrEnum
from math import ceil

from rolloutengine.harness.festival.attendance import Record


class Coverage(StrEnum):
    COMBINED = "combined"
    LARGER = "larger"
    GAP = "gap"
    PAIRED = "paired"
    REGIONAL = "regional"
    DELTA = "delta"
    CASCADE = "cascade"

    def demand(self, previous: int, east: int, west: int) -> tuple[int, int]:
        """Compute initial demand for both services. Cascades replace the second on delivery."""

        match self:
            case Coverage.COMBINED | Coverage.CASCADE:
                return (east + west,) * 2
            case Coverage.LARGER:
                return (max(east, west),) * 2
            case Coverage.GAP:
                return (abs(east - west),) * 2
            case Coverage.PAIRED:
                return (2 * min(east, west),) * 2
            case Coverage.REGIONAL:
                return east, west
            case Coverage.DELTA:
                return abs(east + west - previous), east + west


# Fields on the first transaction receipt that determine the next service's demand.
CAPACITY = {
    "charter_coaches": "chartered_seats",
    "lay_tables": "table_places",
    "book_hall": "hall_{booked_hall}_seats",
    "license_stream": "licensed_viewers",
    "open_lanes": "screening_capacity",
    "reserve_bank": "bank_{bank}_lockers",
    "bake_trays": "baked_servings",
    "cut_badges": "badges",
}


def capacity(action: str, receipt: Record) -> int:
    return receipt[CAPACITY[action].format_map(receipt)]


@dataclass(frozen=True)
class Change:
    arguments: Record
    expected: Record


def attendance(action: str, r: Record) -> Change:
    """Compute the submitted quantities and final balances without executing a tool."""
    n = r["headcount"]
    match action:
        case "redeem_vouchers":
            return Change(
                dict(vouchers=r["unused_vouchers"]), dict(headcount=n + r["unused_vouchers"], unused_vouchers=0)
            )
        case "refund_tickets":
            k = r["pending_returns"] - r["returns_on_hold"]
            amount = k * (r["price_cents"] - r["fee_cents"])
            return Change(
                dict(tickets=k, refund_cents=amount),
                dict(headcount=n - k, pending_returns=r["returns_on_hold"], refunded_cents=r["refunded_cents"] + amount),
            )
        case "seat_waitlist":
            total = min(r["capacity"], n + r["waitlisted"])
            return Change(dict(seats=total - n), dict(headcount=total, waitlisted=r["waitlisted"] + n - total))
        case "assign_reserves":
            k = min(r["vacant_shifts"], r["reserves"])
            return Change(
                dict(shifts=k), dict(headcount=n + k, vacant_shifts=r["vacant_shifts"] - k, reserves=r["reserves"] - k)
            )
        case "remove_absentees":
            k = r["reported_absentees"]
            return Change(
                dict(absentees=k), dict(headcount=n - k, reported_absentees=0, vacant_shifts=r["vacant_shifts"] + k)
            )
        case "mobilize_crews":
            k = r["standby_crews"]
            return Change(dict(crews=k), dict(headcount=n + k * r["crew_size"], standby_crews=0))
        case "check_in":
            k = r["confirmed_arrivals"]
            return Change(
                dict(arrivals=k), dict(headcount=n + k, vacant_beds=r["vacant_beds"] - k, confirmed_arrivals=0)
            )
        case "check_out":
            k = r["scheduled_departures"]
            return Change(
                dict(departures=k), dict(headcount=n - k, vacant_beds=r["vacant_beds"] + k, scheduled_departures=0)
            )
        case "relocate_annex":
            rooms = r["occupied_annex_rooms"]
            k = rooms * r["guests_per_annex_room"]
            return Change(
                dict(rooms=rooms), dict(headcount=n + k, vacant_beds=r["vacant_beds"] - k, occupied_annex_rooms=0)
            )
        case "merge_sections":
            k = r["satellite_size"] - r["duplicates"]
            return Change(
                dict(new_students=k),
                dict(headcount=n + k, satellite_size=0, duplicates=0, free_seats=r["free_seats"] - k),
            )
        case "drop_enrollments":
            k = r["pending_withdrawals"]
            return Change(
                dict(withdrawals=k), dict(headcount=n - k, pending_withdrawals=0, free_seats=r["free_seats"] + k)
            )
        case "enroll_teams":
            k = min(r["teams_waiting"], r["free_seats"] // r["team_size"])
            seats = k * r["team_size"]
            return Change(
                dict(teams=k),
                dict(teams_waiting=r["teams_waiting"] - k, headcount=n + seats, free_seats=r["free_seats"] - seats),
            )
        case _:
            raise ValueError(action)


def service(action: str, n: int, r: Record) -> Change:
    """Calculate an order and its independent inventory postconditions."""
    choices = (1, 2, 3)
    match action:
        case "pack_lunches":
            return Change(dict(lunches=n), dict(lunch_stock=r["lunch_stock"] - n, packed=n))
        case "bake_trays":
            k = ceil(n / r["servings_per_tray"])
            return Change(dict(trays=k), dict(baked_servings=k * r["servings_per_tray"]))
        case "buy_fruit":
            return Change(dict(pieces=2 * n - r["fruit_stock"]), dict(fruit_stock=2 * n))
        case "charter_coaches":
            # Once coaches cover demand, another coach can only increase the price.
            fleet = []
            for coaches in range(ceil(n / r["coach_seats"]) + 1):
                remaining = max(0, n - coaches * r["coach_seats"])
                minibuses = ceil(remaining / r["minibus_seats"])
                fleet.append((coaches * r["coach_cost"] + minibuses * r["minibus_cost"], minibuses, coaches))
            cost, minibuses, coaches = min(fleet)
            seats = coaches * r["coach_seats"] + minibuses * r["minibus_seats"]
            return Change(
                dict(coaches=coaches, minibuses=minibuses),
                dict(coaches=coaches, minibuses=minibuses, charter_cost=cost, chartered_seats=seats),
            )
        case "schedule_loops":
            k = ceil(n / r["shuttle_seats"])
            return Change(dict(one_way_trips=k * 2), dict(round_trips=k))
        case "issue_transfers":
            k = 2 * n + r["drivers_on_duty"]
            return Change(dict(transfers=k), dict(transfers_issued=k))
        case "print_guides":
            k = n + r["information_desks"]
            return Change(dict(copies=k), dict(guides=k, paper_stock=r["paper_stock"] - k))
        case "cut_badges":
            k = ceil(n / r["badges_per_sheet"])
            return Change(dict(sheets=k), dict(badges=k * r["badges_per_sheet"], paper_stock=r["paper_stock"] - k))
        case "bind_programs":
            k = ceil(n / 2)
            return Change(dict(programs=k), dict(programs=k, paper_stock=r["paper_stock"] - 4 * k))
        case "book_hall":
            _, k = min(
                (r[f"hall_{i}_seats"], i) for i in choices if i != r["unavailable_hall"] and r[f"hall_{i}_seats"] >= n
            )
            return Change(dict(hall_id=k), dict(booked_hall=k))
        case "extend_seating":
            return Change(dict(extra_chairs=n - r["fixed_seats"]), dict(seats=n))
        case "lay_tables":
            k = ceil(n / r["seats_per_table"])
            return Change(dict(tables=k), dict(table_places=k * r["seats_per_table"]))
        case "rent_receivers":
            k = n - r["working_receivers"]
            return Change(dict(units=k), dict(rented=k, working_receivers=n))
        case "pair_headsets":
            k = n + r["interpreters"]
            return Change(dict(headsets=k), dict(paired=k))
        case "charge_cases":
            k = ceil(n / r["sets_per_case"])
            return Change(dict(cases=k), dict(charged_sets=k * r["sets_per_case"]))
        case "check_coats":
            first = r["first_free_hook"]
            return Change(dict(first_hook=first, last_hook=first + n - 1), dict(start=first, first_free_hook=first + n))
        case "bundle_hangers":
            k = ceil(2 * n / r["hangers_per_bundle"])
            return Change(dict(bundles=k), dict(reserved_hangers=k * r["hangers_per_bundle"]))
        case "staff_counter":
            k = ceil(n / r["people_per_counter"])
            return Change(dict(counters=k, attendants=2 * k), dict(counters=k, attendants=2 * k))
        case "fill_tanks":
            k = ceil(3 * n / r["liters_per_tank"])
            return Change(dict(tanks=k), dict(liters=k * r["liters_per_tank"]))
        case "stock_bottles":
            required = 2 * n + r["reserve_bottles"] - r["bottles_in_stock"]
            k = ceil(required / r["bottles_per_crate"])
            return Change(dict(crates=k), dict(bottles_in_stock=r["bottles_in_stock"] + k * r["bottles_per_crate"]))
        case "set_fountains":
            k = ceil(n / r["people_per_fountain"])
            return Change(dict(additional_fountains=k - r["open_fountains"]), dict(open_fountains=k))
        case "open_lanes":
            express = min(r["express_lanes_available"], ceil(n / r["people_per_express_lane"]))
            fast_capacity = express * r["people_per_express_lane"]
            regular = ceil(max(0, n - fast_capacity) / r["people_per_regular_lane"])
            return Change(
                dict(lanes=express + regular),
                dict(
                    express_lanes_open=express,
                    regular_lanes_open=regular,
                    screening_capacity=fast_capacity + regular * r["people_per_regular_lane"],
                ),
            )
        case "deploy_stewards":
            k = ceil(n / r["people_per_block"]) + r["entrances"]
            return Change(dict(stewards=k), dict(stewards=k))
        case "seal_wristbands":
            first = r["next_serial"]
            return Change(dict(first_serial=first, last_serial=first + n - 1), dict(next_serial=first + n))
        case "reserve_bank":
            price, k = min((r[f"bank_{i}_fee"], i) for i in choices if r[f"bank_{i}_lockers"] >= n)
            return Change(dict(bank_id=k), dict(bank=k, charged=price))
        case "allocate_keys":
            first = r["next_key"]
            end = first + ceil(n / 2)
            return Change(dict(first_key=first, last_key=end - 1), dict(next_key=end))
        case "collect_deposit":
            return Change(dict(cents=n * r["deposit_cents"]), dict(deposits=n))
        case "order_shirts":
            total = n + r["damaged"]
            return Change(dict(shirts=total - r["shirts_including_damaged"]), dict(shirts_including_damaged=total))
        case "assemble_bags":
            return Change(
                dict(bags=n, pins=n, stickers=2 * n), dict(bags=n, pins=r["pins"] - n, stickers=r["stickers"] - 2 * n)
            )
        case "apply_discount":
            rate = r["cap_cents"] - (r["discount_per_cap"] if n >= r["bulk_threshold"] else 0)
            return Change(dict(caps=n, total_cents=n * rate), dict(caps=n, subtotal=n * rate))
        case "reserve_lot":
            _, k = min(
                (r[f"lot_{i}_meters"], i)
                for i in choices
                if i != r["closed_lot"] and r[f"lot_{i}_spaces"] >= ceil(n / 3)
            )
            return Change(dict(lot_id=k), dict(reserved_lot=k))
        case "validate_parking":
            k = ceil(n / 4)
            return Change(
                dict(cars=k, payment_cents=k * r["rate_cents"]), dict(validated=k, revenue=k * r["rate_cents"])
            )
        case "paint_bays":
            k = ceil(n / 2)
            return Change(dict(additional_bays=k - r["free_bays"]), dict(free_bays=k))
        case "license_stream":
            cost, k = min((r[f"tier_{i}_cost"], i) for i in choices if r[f"tier_{i}_viewers"] >= n)
            return Change(dict(tier_id=k), dict(licensed_viewers=r[f"tier_{k}_viewers"], cost=cost))
        case "book_booths":
            k = ceil(2 * n / r["photos_per_booth"])
            return Change(dict(booths=k), dict(photo_capacity=k * r["photos_per_booth"]))
        case "archive_photos":
            k = 3 * n * r["megabytes_per_photo"] + r["metadata_mb"]
            return Change(dict(megabytes=k), dict(storage_mb=k))
        case _:
            raise ValueError(action)
