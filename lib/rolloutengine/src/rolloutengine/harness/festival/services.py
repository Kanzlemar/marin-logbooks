# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Festival service inventories and their transactions. Quantities are integers."""

from collections.abc import Callable
from dataclasses import dataclass
from random import Random

from .attendance import Record, Rejected


def kitchen(rng: Random) -> Record:
    return dict(servings_per_tray=rng.randint(5, 14), fruit_stock=rng.randint(4, 18), lunch_stock=300)


def pack_lunches(r: Record, lunches: int) -> Record:
    if lunches > r["lunch_stock"]:
        raise Rejected("insufficient_stock")
    return dict(r, lunch_stock=r["lunch_stock"] - lunches, packed=lunches)


def bake_trays(r: Record, trays: int) -> Record:
    return dict(r, baked_servings=trays * r["servings_per_tray"])


def buy_fruit(r: Record, pieces: int) -> Record:
    return dict(r, fruit_stock=r["fruit_stock"] + pieces)


def transit(rng: Random) -> Record:
    return dict(
        coach_seats=rng.randint(24, 37),
        coach_cost=rng.randint(140, 225),
        minibus_seats=rng.randint(8, 15),
        minibus_cost=rng.randint(55, 115),
        shuttle_seats=rng.randint(5, 13),
        drivers_on_duty=rng.randint(2, 8),
    )


def charter_coaches(r: Record, coaches: int, minibuses: int) -> Record:
    if coaches + minibuses == 0:
        raise Rejected("empty_charter")
    return dict(
        r,
        coaches=coaches,
        minibuses=minibuses,
        chartered_seats=r["coach_seats"] * coaches + r["minibus_seats"] * minibuses,
        charter_cost=r["coach_cost"] * coaches + r["minibus_cost"] * minibuses,
    )


def schedule_loops(r: Record, one_way_trips: int) -> Record:
    if one_way_trips % 2:
        raise Rejected("missing_return")
    return dict(r, round_trips=one_way_trips // 2)


def issue_transfers(r: Record, transfers: int) -> Record:
    return dict(r, transfers_issued=transfers)


def press(rng: Random) -> Record:
    return dict(information_desks=rng.randint(1, 6), badges_per_sheet=rng.randint(4, 12), paper_stock=500)


def print_guides(r: Record, copies: int) -> Record:
    if copies > r["paper_stock"]:
        raise Rejected("out_of_paper")
    return dict(r, guides=copies, paper_stock=r["paper_stock"] - copies)


def cut_badges(r: Record, sheets: int) -> Record:
    if sheets > r["paper_stock"]:
        raise Rejected("out_of_paper")
    return dict(r, badges=sheets * r["badges_per_sheet"], paper_stock=r["paper_stock"] - sheets)


def bind_programs(r: Record, programs: int) -> Record:
    if programs * 4 > r["paper_stock"]:
        raise Rejected("out_of_paper")
    return dict(r, programs=programs, paper_stock=r["paper_stock"] - 4 * programs)


def venue(rng: Random) -> Record:
    return dict(
        fixed_seats=rng.randint(3, 12),
        seats_per_table=rng.randint(4, 10),
        hall_1_seats=rng.randint(38, 66),
        hall_2_seats=rng.randint(76, 120),
        hall_3_seats=200,
        unavailable_hall=rng.randint(1, 2),
    )


def book_hall(r: Record, hall_id: int) -> Record:
    if hall_id not in (1, 2, 3) or hall_id == r["unavailable_hall"]:
        raise Rejected("unavailable")
    return dict(r, booked_hall=hall_id)


def extend_seating(r: Record, extra_chairs: int) -> Record:
    return dict(r, seats=r["fixed_seats"] + extra_chairs)


def lay_tables(r: Record, tables: int) -> Record:
    return dict(r, table_places=tables * r["seats_per_table"])


def audio(rng: Random) -> Record:
    return dict(
        working_receivers=rng.randint(4, 12),
        broken_receivers=rng.randint(1, 5),
        interpreters=rng.randint(2, 7),
        sets_per_case=rng.randint(5, 13),
    )


def rent_receivers(r: Record, units: int) -> Record:
    return dict(r, working_receivers=r["working_receivers"] + units, rented=units)


def pair_headsets(r: Record, headsets: int) -> Record:
    return dict(r, paired=headsets)


def charge_cases(r: Record, cases: int) -> Record:
    return dict(r, charged_sets=cases * r["sets_per_case"])


def wardrobe(rng: Random) -> Record:
    return dict(
        first_free_hook=rng.randint(10, 61), hangers_per_bundle=rng.randint(7, 14), people_per_counter=rng.randint(9, 22)
    )


def check_coats(r: Record, first_hook: int, last_hook: int) -> Record:
    if first_hook < r["first_free_hook"] or first_hook > last_hook:
        raise Rejected("invalid_range")
    return dict(r, start=first_hook, first_free_hook=last_hook + 1)


def bundle_hangers(r: Record, bundles: int) -> Record:
    return dict(r, reserved_hangers=bundles * r["hangers_per_bundle"])


def staff_counter(r: Record, counters: int, attendants: int) -> Record:
    if attendants < counters:
        raise Rejected("unstaffed")
    return dict(r, counters=counters, attendants=attendants)


def water(rng: Random) -> Record:
    return dict(
        liters_per_tank=rng.randint(17, 31),
        reserve_bottles=rng.randint(12, 24),
        bottles_in_stock=rng.randint(3, 10),
        bottles_per_crate=rng.randint(6, 15),
        people_per_fountain=rng.randint(5, 10),
        open_fountains=1,
    )


def fill_tanks(r: Record, tanks: int) -> Record:
    return dict(r, liters=tanks * r["liters_per_tank"])


def stock_bottles(r: Record, crates: int) -> Record:
    return dict(r, bottles_in_stock=r["bottles_in_stock"] + crates * r["bottles_per_crate"])


def set_fountains(r: Record, additional_fountains: int) -> Record:
    return dict(r, open_fountains=r["open_fountains"] + additional_fountains)


def security(rng: Random) -> Record:
    return dict(
        people_per_regular_lane=rng.randint(8, 15),
        people_per_express_lane=rng.randint(16, 25),
        express_lanes_available=rng.randint(1, 4),
        people_per_block=rng.randint(8, 17),
        entrances=rng.randint(2, 5),
        next_serial=rng.randint(100, 500),
    )


def open_lanes(r: Record, lanes: int) -> Record:
    express = min(lanes, r["express_lanes_available"])
    capacity = express * r["people_per_express_lane"] + (lanes - express) * r["people_per_regular_lane"]
    return dict(r, express_lanes_open=express, regular_lanes_open=lanes - express, screening_capacity=capacity)


def deploy_stewards(r: Record, stewards: int) -> Record:
    return dict(r, stewards=stewards)


def seal_wristbands(r: Record, first_serial: int, last_serial: int) -> Record:
    if first_serial != r["next_serial"] or last_serial < first_serial:
        raise Rejected("invalid_range")
    return dict(r, next_serial=last_serial + 1)


def lockers(rng: Random) -> Record:
    return dict(
        bank_1_lockers=rng.randint(45, 90),
        bank_2_lockers=rng.randint(92, 130),
        bank_3_lockers=200,
        bank_1_fee=rng.choice((12, 19, 27, 29)),
        bank_2_fee=25,
        bank_3_fee=37,
        next_key=rng.randint(12, 55),
        deposit_cents=rng.randint(30, 90),
    )


def reserve_bank(r: Record, bank_id: int) -> Record:
    if bank_id not in (1, 2, 3):
        raise Rejected("unknown_bank")
    return dict(r, bank=bank_id, charged=r[f"bank_{bank_id}_fee"])


def allocate_keys(r: Record, first_key: int, last_key: int) -> Record:
    if first_key != r["next_key"] or last_key < first_key:
        raise Rejected("invalid_range")
    return dict(r, next_key=last_key + 1)


def collect_deposit(r: Record, cents: int) -> Record:
    if cents % r["deposit_cents"]:
        raise Rejected("partial_deposit")
    return dict(r, deposits=cents // r["deposit_cents"])


def merch(rng: Random) -> Record:
    return dict(
        shirts_including_damaged=rng.randint(7, 15),
        damaged=rng.randint(1, 6),
        cap_cents=rng.randint(500, 950),
        bulk_threshold=rng.randint(55, 110),
        discount_per_cap=rng.randint(30, 95),
        pins=200,
        stickers=400,
    )


def order_shirts(r: Record, shirts: int) -> Record:
    return dict(r, shirts_including_damaged=r["shirts_including_damaged"] + shirts)


def assemble_bags(r: Record, bags: int, pins: int, stickers: int) -> Record:
    if pins > r["pins"] or stickers > r["stickers"]:
        raise Rejected("insufficient_stock")
    return dict(r, bags=bags, pins=r["pins"] - pins, stickers=r["stickers"] - stickers)


def apply_discount(r: Record, caps: int, total_cents: int) -> Record:
    if total_cents > caps * r["cap_cents"]:
        raise Rejected("overcharge")
    return dict(r, caps=caps, subtotal=total_cents)


def parking(rng: Random) -> Record:
    return dict(
        lot_1_spaces=rng.randint(10, 32),
        lot_2_spaces=rng.randint(33, 50),
        lot_3_spaces=80,
        lot_1_meters=100,
        lot_2_meters=200,
        lot_3_meters=300,
        closed_lot=rng.randint(1, 2),
        rate_cents=rng.randint(70, 180),
        free_bays=rng.randint(2, 7),
    )


def reserve_lot(r: Record, lot_id: int) -> Record:
    if lot_id not in (1, 2, 3) or lot_id == r["closed_lot"]:
        raise Rejected("closed")
    return dict(r, reserved_lot=lot_id)


def validate_parking(r: Record, cars: int, payment_cents: int) -> Record:
    if cars * r["rate_cents"] != payment_cents:
        raise Rejected("incorrect_payment")
    return dict(r, validated=cars, revenue=payment_cents)


def paint_bays(r: Record, additional_bays: int) -> Record:
    return dict(r, free_bays=r["free_bays"] + additional_bays)


def media(rng: Random) -> Record:
    return dict(
        tier_1_viewers=rng.randint(35, 72),
        tier_2_viewers=rng.randint(80, 130),
        tier_3_viewers=200,
        tier_1_cost=15,
        tier_2_cost=30,
        tier_3_cost=50,
        photos_per_booth=rng.randint(13, 33),
        megabytes_per_photo=rng.randint(2, 7),
        metadata_mb=rng.randint(8, 32),
    )


def license_stream(r: Record, tier_id: int) -> Record:
    if tier_id not in (1, 2, 3):
        raise Rejected("unknown_tier")
    return dict(r, licensed_viewers=r[f"tier_{tier_id}_viewers"], cost=r[f"tier_{tier_id}_cost"])


def book_booths(r: Record, booths: int) -> Record:
    return dict(r, photo_capacity=booths * r["photos_per_booth"])


def archive_photos(r: Record, megabytes: int) -> Record:
    return dict(r, storage_mb=megabytes)


@dataclass(frozen=True)
class Service:
    initialize: Callable[[Random], Record]
    actions: tuple[Callable[..., Record], ...]


SERVICES = {
    factory.__name__: Service(factory, actions)
    for factory, actions in (
        (kitchen, (pack_lunches, bake_trays, buy_fruit)),
        (transit, (charter_coaches, schedule_loops, issue_transfers)),
        (press, (print_guides, cut_badges, bind_programs)),
        (venue, (book_hall, extend_seating, lay_tables)),
        (audio, (rent_receivers, pair_headsets, charge_cases)),
        (wardrobe, (check_coats, bundle_hangers, staff_counter)),
        (water, (fill_tanks, stock_bottles, set_fountains)),
        (security, (open_lanes, deploy_stewards, seal_wristbands)),
        (lockers, (reserve_bank, allocate_keys, collect_deposit)),
        (merch, (order_shirts, assemble_bags, apply_discount)),
        (parking, (reserve_lot, validate_parking, paint_bays)),
        (media, (license_stream, book_booths, archive_photos)),
    )
}
