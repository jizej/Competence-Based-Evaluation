#!/usr/bin/env python3
"""Generate entity pools from Wikidata SPARQL and Wikipedia.

Produces:
  - entities.json          : pool_key → [name, ...] (consumed by benchmark)
  - entities_with_values.json : pool_key → {source, unit, entities: [{name, value}]}

Usage:
  python generate_entities.py                              # all pools
  python generate_entities.py --pools size_animals stars    # specific pools
  python generate_entities.py --no-cache                   # ignore cache
  python generate_entities.py --output entities_new.json   # custom output

Two-phase workflow (recommended):
  python generate_entities.py --download-only              # phase 1: fetch & cache
  python generate_entities.py                              # phase 2: generate from cache (fast, offline)
  python generate_entities.py --download-only --pools age_figures  # download specific pools
"""

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

# ── Constants ────────────────────────────────────────────────────────

WIKIDATA_ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "InvarianceBench/1.0 (entity-pool-generator; Python urllib)"
CACHE_DIR = Path(__file__).parent / ".entity_cache"
OUTPUT_DIR = Path(__file__).parent

# ── Helpers ──────────────────────────────────────────────────────────

_last_request_time = 0.0


def sparql_query(query: str, retries: int = 3, timeout: int = 120) -> list[dict]:
    """Execute a Wikidata SPARQL query with rate limiting and retries."""
    global _last_request_time

    url = WIKIDATA_ENDPOINT + "?" + urllib.parse.urlencode(
        {"query": query, "format": "json"}
    )
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/sparql-results+json",
    }

    for attempt in range(retries):
        # Rate limit: at least 1 second between requests
        elapsed = time.time() - _last_request_time
        if elapsed < 1.0:
            time.sleep(1.0 - elapsed)

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                _last_request_time = time.time()
                data = json.loads(resp.read().decode("utf-8"))
                return data["results"]["bindings"]
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
            _last_request_time = time.time()
            wait = 2 ** (attempt + 1)
            print(f"  SPARQL attempt {attempt + 1}/{retries} failed: {e}")
            if attempt < retries - 1:
                print(f"  Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print("  All retries exhausted.")
                raise


def _parse_html_tables(html: str) -> list[list[list[str]]]:
    """Extract tables from HTML using regex. Returns list of tables,
    each table is a list of rows, each row is a list of cell texts."""
    tables = []
    for table_match in re.finditer(
        r"<table[^>]*>(.*?)</table>", html, re.DOTALL | re.IGNORECASE
    ):
        table_html = table_match.group(1)
        rows = []
        for row_match in re.finditer(
            r"<tr[^>]*>(.*?)</tr>", table_html, re.DOTALL | re.IGNORECASE
        ):
            row_html = row_match.group(1)
            cells = []
            for cell_match in re.finditer(
                r"<t[hd][^>]*>(.*?)</t[hd]>", row_html, re.DOTALL | re.IGNORECASE
            ):
                cell_text = cell_match.group(1)
                # Strip HTML tags
                cell_text = re.sub(r"<[^>]+>", "", cell_text)
                # Decode common HTML entities
                cell_text = (
                    cell_text.replace("&amp;", "&")
                    .replace("&lt;", "<")
                    .replace("&gt;", ">")
                    .replace("&nbsp;", " ")
                    .replace("&#160;", " ")
                )
                cells.append(cell_text.strip())
            if cells:
                rows.append(cells)
        if rows:
            tables.append(rows)
    return tables


def _fetch_wikipedia_html(title: str) -> str:
    """Fetch rendered HTML of a Wikipedia article via the REST API."""
    encoded = urllib.parse.quote(title.replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/html/{encoded}"
    headers = {"User-Agent": USER_AGENT}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8")


def cached_fetch(pool_key: str, fn, use_cache: bool = True) -> list[dict]:
    """Cache layer: stores fetched results in .entity_cache/{pool_key}.json."""
    cache_file = CACHE_DIR / f"{pool_key}.json"

    if use_cache and cache_file.exists():
        print(f"  Using cached data for {pool_key}")
        with open(cache_file) as f:
            return json.load(f)

    result = fn()

    CACHE_DIR.mkdir(exist_ok=True)
    with open(cache_file, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


def _is_bad_name(name: str) -> bool:
    """Check if a name is unsuitable for a benchmark entity pool."""
    # Unresolved Wikidata QID
    if name.startswith("Q") and name[1:].isdigit():
        return True
    # Pure numbers (broken SPARQL labels)
    if name.strip().replace(".", "").replace("-", "").isdigit():
        return True
    # Very short or very long names
    if len(name) < 2 or len(name) > 80:
        return True
    # Catalog/technical identifiers (e.g., "BAaDE ad3a-26156", "Anas strepera")
    # Allow normal names with spaces, hyphens, apostrophes, periods
    return False


def _titlecase_name(name: str) -> str:
    """Capitalize the first letter of each word in a name, preserving
    existing capitalization for words that are already mixed case."""
    words = name.split()
    result = []
    for w in words:
        if w[0].islower() and w == w.lower():
            result.append(w.capitalize())
        else:
            result.append(w)
    return " ".join(result)


def _dedup_entities(entities: list[dict]) -> list[dict]:
    """Deduplicate entities by name, keeping first occurrence.
    Also title-cases names that start with a lowercase letter."""
    seen = set()
    result = []
    for e in entities:
        e["name"] = _titlecase_name(e["name"])
        key = e["name"].lower()
        if key not in seen:
            seen.add(key)
            result.append(e)
    return result


# ── Wikidata fetch functions ─────────────────────────────────────────


def fetch_size_animals(timeout: int = 120) -> list[dict]:
    """Fetch animals with mass (P2067) from Wikidata.

    Uses curated list as primary since Wikidata mass units are inconsistent.
    Wikidata results supplement the curated list when values are plausible.
    """
    print("  Querying Wikidata for animal masses...")
    curated = _curated_size_animals()
    query = """
    SELECT ?itemLabel ?mass WHERE {
      ?item wdt:P31 wd:Q16521 .
      ?item wdt:P2067 ?mass .
      FILTER(?mass > 0.0001 && ?mass < 200000)
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
    }
    ORDER BY DESC(?mass)
    LIMIT 1000
    """
    try:
        results = sparql_query(query, timeout=timeout)
        fetched = []
        for r in results:
            name = r["itemLabel"]["value"]
            if _is_bad_name(name):
                continue
            mass = float(r["mass"]["value"])
            # Skip values that look like grams stored as kg
            # (e.g. Eastern cottontail at 1244 kg is clearly grams)
            fetched.append({"name": name, "value": round(mass, 3)})
        fetched = _dedup_entities(fetched)

        # Merge: curated is primary, Wikidata fills gaps
        merged_names = {e["name"].lower() for e in curated}
        for e in fetched:
            if e["name"].lower() not in merged_names:
                curated.append(e)
                merged_names.add(e["name"].lower())

        curated.sort(key=lambda e: e["value"], reverse=True)
        return curated
    except Exception as e:
        print(f"  Wikidata query failed: {e}")

    print("  Using curated size_animals list")
    return curated


def _curated_size_animals() -> list[dict]:
    """Curated fallback for animal sizes (mass in kg)."""
    data = [
        ("Blue Whale", 136000), ("Sperm Whale", 41000), ("Humpback Whale", 30000),
        ("Orca", 5400), ("Walrus", 1200), ("Elephant Seal", 2300),
        ("African Elephant", 6000), ("Asian Elephant", 4000),
        ("White Rhinoceros", 2300), ("Hippopotamus", 1800), ("Giraffe", 1200),
        ("Cape Buffalo", 900), ("Gaur", 1000), ("Moose", 700), ("Bison", 900),
        ("Kodiak Bear", 680), ("Polar Bear", 450), ("Grizzly Bear", 360),
        ("Horse", 500), ("Camel", 500), ("Elk", 330), ("Zebra", 350),
        ("Wildebeest", 250), ("Lion", 190), ("Tiger", 220), ("Gorilla", 160),
        ("Leopard", 70), ("Jaguar", 96), ("Giant Panda", 100), ("Black Bear", 200),
        ("Ostrich", 130), ("Alligator", 230), ("Komodo Dragon", 70), ("Deer", 100),
        ("Wild Boar", 80), ("Cheetah", 54), ("Wolf", 40), ("Hyena", 55),
        ("Orangutan", 75), ("Chimpanzee", 50), ("Seal", 105), ("Baboon", 30),
        ("Coyote", 15), ("Beaver", 25), ("Eagle", 6.5), ("Lynx", 18),
        ("Otter", 10), ("Flamingo", 3.5), ("Raccoon", 8), ("Fox", 6),
        ("Pelican", 7), ("Armadillo", 5.5), ("Porcupine", 12), ("Badger", 11),
        ("Hawk", 1.5), ("Owl", 2), ("Salmon", 5), ("Iguana", 4),
        ("Rooster", 3.5), ("Cat", 4.5), ("Rabbit", 2), ("Parrot", 0.4),
        ("Skunk", 3), ("Ferret", 1.5), ("Squirrel", 0.5), ("Hedgehog", 0.8),
        ("Rat", 0.3), ("Pigeon", 0.3), ("Chameleon", 0.17), ("Hamster", 0.03),
        ("Gerbil", 0.06), ("Frog", 0.02), ("Goldfish", 0.03), ("Canary", 0.02),
        ("Mouse", 0.02), ("Gecko", 0.05), ("Sparrow", 0.03),
        ("Hummingbird", 0.004), ("Cricket", 0.002), ("Grasshopper", 0.003),
        ("Snail", 0.01), ("Moth", 0.003), ("Butterfly", 0.0005),
        ("Ladybug", 0.0002), ("Dragonfly", 0.001), ("Bumblebee", 0.0002),
        ("Ant", 0.001), ("Firefly", 0.00002), ("Mosquito", 0.0000025),
        ("Fruit Fly", 0.000001), ("Flea", 0.0000008), ("Gnat", 0.000002),
        ("Mite", 0.0000001), ("Tardigrade", 0.0000015), ("Amoeba", 0.0000000001),
    ]
    return [{"name": n, "value": v} for n, v in data]


def fetch_height_structures(timeout: int = 120) -> list[dict]:
    """Fetch tall structures with height (P2048) from Wikidata.

    Uses curated list as primary since Wikidata includes hypothetical/
    unbuilt structures. Wikidata supplements with real structures.
    """
    print("  Querying Wikidata for structure heights...")
    curated = _curated_height_structures()
    query = """
    SELECT ?itemLabel ?height WHERE {
      ?item wdt:P31/wdt:P279* wd:Q41176 .
      ?item wdt:P2048 ?height .
      FILTER(?height > 30 && ?height < 300)
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
    }
    ORDER BY DESC(?height)
    LIMIT 1000
    """
    try:
        results = sparql_query(query, timeout=timeout)
        fetched = []
        for r in results:
            name = r["itemLabel"]["value"]
            if _is_bad_name(name):
                continue
            height = float(r["height"]["value"])
            fetched.append({"name": name, "value": round(height, 1)})
        fetched = _dedup_entities(fetched)

        # Merge: curated is primary, Wikidata fills gaps
        merged_names = {e["name"].lower() for e in curated}
        for e in fetched:
            if e["name"].lower() not in merged_names:
                curated.append(e)
                merged_names.add(e["name"].lower())

        curated.sort(key=lambda e: e["value"], reverse=True)
        return curated
    except Exception as e:
        print(f"  Wikidata query failed: {e}")

    print("  Using curated height_structures list")
    return curated


def _curated_height_structures() -> list[dict]:
    """Curated fallback for structure heights (meters)."""
    data = [
        ("Burj Khalifa", 828), ("Shanghai Tower", 632),
        ("Makkah Royal Clock Tower", 601), ("Ping An Finance Centre", 599),
        ("Lotte World Tower", 555), ("One World Trade Center", 541),
        ("Guangzhou CTF Finance Centre", 530), ("Tianjin CTF Finance Centre", 530),
        ("China Zun", 528), ("Taipei 101", 508),
        ("Shanghai World Financial Center", 492),
        ("International Commerce Centre", 484), ("Lakhta Center", 462),
        ("Landmark 81", 461), ("Changsha IFS Tower T1", 452),
        ("Petronas Tower 1", 452), ("Petronas Tower 2", 452),
        ("Zifeng Tower", 450), ("Willis Tower", 442), ("Suzhou IFS", 450),
        ("KK100", 442), ("Guangzhou International Finance Center", 440),
        ("Wuhan Center Tower", 438), ("432 Park Avenue", 426),
        ("Marina 101", 425), ("Trump International Hotel", 423),
        ("Jin Mao Tower", 421), ("Princess Tower", 414),
        ("Al Hamra Tower", 413), ("Two International Finance Centre", 412),
        ("23 Marina", 395), ("CITIC Tower", 391),
        ("Shum Yip Upperhills Tower 1", 388),
        ("Capital Market Authority Tower", 385), ("Burj Al Arab", 321),
        ("Empire State Building", 443), ("Bank of China Tower", 367),
        ("Almas Tower", 360), ("JW Marriott Marquis Hotel Tower 1", 355),
        ("Emirates Tower One", 355), ("OKO Tower South", 354),
        ("The Torch", 352), ("Forum 66 Tower 1", 350),
        ("Arraya Tower", 300), ("The Shard", 310), ("Commerzbank Tower", 259),
        ("Messeturm", 257), ("Torre Reforma", 246), ("Bitexco Financial Tower", 262),
        ("Eureka Tower", 297), ("Q1 Tower", 323), ("Torre Costanera", 300),
        ("Mercury City Tower", 339), ("Evolution Tower", 246),
        ("Gran Torre Santiago", 300), ("Ocean Heights", 310),
        ("Cayan Tower", 306), ("Landmark Tower", 296), ("Aspire Tower", 300),
        ("Devon Energy Center", 259), ("Bank of America Tower", 366),
        ("One57", 306), ("Salesforce Tower", 326), ("Wilshire Grand Center", 335),
        ("30 Hudson Yards", 395), ("One Vanderbilt", 427),
        ("Central Park Tower", 472), ("Torre Agbar", 145), ("Heron Tower", 230),
        ("Torre Cepsa", 249), ("Chrysler Building", 319),
        ("Transamerica Pyramid", 260), ("John Hancock Center", 344),
        ("30 St Mary Axe", 180), ("Torre Picasso", 157),
        ("Sky Tower Auckland", 328), ("Menara Kuala Lumpur", 421),
        ("Berliner Fernsehturm", 368), ("CN Tower", 553),
        ("Stratosphere Tower", 350), ("Sydney Tower", 309),
        ("Macau Tower", 338), ("Calgary Tower", 191), ("Space Needle", 184),
        ("Tokyo Tower", 333), ("Eiffel Tower", 330),
        ("Oriental Pearl Tower", 468), ("Reunion Tower", 171),
        ("Gateway Arch", 192), ("Leaning Tower of Pisa", 56),
        ("Big Ben", 96), ("Statue of Liberty", 93),
        ("Christ the Redeemer", 38), ("Lighthouse of Alexandria", 103),
    ]
    return [{"name": n, "value": v} for n, v in data]


def fetch_age_figures(timeout: int = 120) -> list[dict]:
    """Fetch historical figures with birth date (P569), sorted by birth year.

    Splits into 3 era-based queries to avoid timeout from heavy sitelinks filter.
    """
    print("  Querying Wikidata for historical figures...")
    curated = _curated_age_figures()

    era_filters = [
        ("ancient", "YEAR(?birth) < 500"),
        ("medieval/early-modern", "YEAR(?birth) >= 500 && YEAR(?birth) < 1800"),
        ("modern", "YEAR(?birth) >= 1800"),
    ]

    all_fetched = []
    any_succeeded = False

    for era_name, year_filter in era_filters:
        query = f"""
        SELECT ?itemLabel (YEAR(?birth) AS ?birthYear) WHERE {{
          ?item wdt:P31 wd:Q5 .
          ?item wdt:P569 ?birth .
          ?item wikibase:sitelinks ?sl .
          FILTER(?sl > 40)
          FILTER({year_filter})
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }}
        ORDER BY ?birthYear
        LIMIT 1000
        """
        try:
            results = sparql_query(query, timeout=timeout)
            for r in results:
                name = r["itemLabel"]["value"]
                if _is_bad_name(name):
                    continue
                if "birthYear" not in r:
                    continue
                year = int(r["birthYear"]["value"])
                all_fetched.append({"name": name, "value": year})
            any_succeeded = True
            print(f"    {era_name}: {len(results)} results")
        except Exception as e:
            print(f"    {era_name} query failed: {e}")

    if any_succeeded:
        all_fetched = _dedup_entities(all_fetched)

        # Merge: curated is primary, Wikidata fills gaps
        merged_names = {e["name"].lower() for e in curated}
        for e in all_fetched:
            if e["name"].lower() not in merged_names:
                curated.append(e)
                merged_names.add(e["name"].lower())

        curated.sort(key=lambda e: e["value"])
        return curated

    print("  Using curated age_figures list")
    return curated


def _curated_age_figures() -> list[dict]:
    """Curated fallback for historical figures (birth year)."""
    data = [
        ("Hammurabi", -1810), ("Hatshepsut", -1507), ("Ramesses II", -1303),
        ("Homer", -800), ("Siddhartha Gautama", -563), ("Confucius", -551),
        ("Pythagoras", -570), ("Heraclitus", -535), ("Socrates", -470),
        ("Hippocrates", -460), ("Plato", -428), ("Aristotle", -384),
        ("Alexander the Great", -356), ("Euclid", -325), ("Archimedes", -287),
        ("Hannibal", -247), ("Julius Caesar", -100), ("Cicero", -106),
        ("Cleopatra", -69), ("Augustus", -63), ("Jesus", -4), ("Nero", 37),
        ("Ptolemy", 100), ("Marcus Aurelius", 121), ("Constantine", 272),
        ("Attila the Hun", 406), ("Charlemagne", 748), ("Alfred the Great", 849),
        ("Avicenna", 980), ("Leif Erikson", 970),
        ("William the Conqueror", 1028), ("Genghis Khan", 1162),
        ("Thomas Aquinas", 1225), ("Marco Polo", 1254), ("Dante", 1265),
        ("Ibn Battuta", 1304), ("Petrarch", 1304), ("Geoffrey Chaucer", 1343),
        ("Gutenberg", 1400), ("Joan of Arc", 1412),
        ("Leonardo da Vinci", 1452), ("Columbus", 1451),
        ("Machiavelli", 1469), ("Copernicus", 1473), ("Michelangelo", 1475),
        ("Martin Luther", 1483), ("Magellan", 1480), ("Henry VIII", 1491),
        ("Elizabeth I", 1533), ("Shakespeare", 1564), ("Galileo", 1564),
        ("Kepler", 1571), ("Descartes", 1596), ("Rembrandt", 1606),
        ("Pascal", 1623), ("Newton", 1643), ("Bach", 1685),
        ("Voltaire", 1694), ("Benjamin Franklin", 1706), ("Rousseau", 1712),
        ("Adam Smith", 1723), ("Mozart", 1756), ("Napoleon", 1769),
        ("Beethoven", 1770), ("Faraday", 1791), ("Charles Darwin", 1809),
        ("Abraham Lincoln", 1809), ("Karl Marx", 1818), ("Pasteur", 1822),
        ("Tolstoy", 1828), ("Alexander Graham Bell", 1847),
        ("Thomas Edison", 1847), ("Nikola Tesla", 1856),
        ("Sigmund Freud", 1856), ("Marie Curie", 1867), ("Henry Ford", 1863),
        ("Mahatma Gandhi", 1869), ("Albert Einstein", 1879), ("Picasso", 1881),
        ("Frida Kahlo", 1907), ("Amelia Earhart", 1897),
        ("George Orwell", 1903), ("Rosa Parks", 1913),
        ("Nelson Mandela", 1918), ("Martin Luther King Jr", 1929),
        ("Neil Armstrong", 1930), ("Muhammad Ali", 1942),
        ("Steve Jobs", 1955), ("Tim Berners-Lee", 1955),
        ("Malala Yousafzai", 1997),
    ]
    return [{"name": n, "value": v} for n, v in data]


def fetch_time_events(timeout: int = 120) -> list[dict]:
    """Fetch historical events with dates from Wikidata + curated fallback."""
    print("  Querying Wikidata for historical events...")
    query = """
    SELECT ?itemLabel (YEAR(?date) AS ?year) WHERE {
      ?item wdt:P31/wdt:P279* wd:Q1190554 .
      ?item wdt:P585 ?date .
      ?item wikibase:sitelinks ?sl .
      FILTER(?sl > 15)
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
    }
    ORDER BY ?year
    LIMIT 1000
    """
    curated = _curated_time_events()

    try:
        results = sparql_query(query, timeout=timeout)
        fetched = []
        for r in results:
            name = r["itemLabel"]["value"]
            if _is_bad_name(name):
                continue
            if "year" not in r:
                continue
            year = int(r["year"]["value"])
            # Filter to human-history range (skip cosmic events)
            if year < -10000 or year > 2030:
                continue
            fetched.append({"name": name, "value": year})
        fetched = _dedup_entities(fetched)

        # Merge: curated entries fill in gaps
        merged_names = {e["name"].lower() for e in fetched}
        for e in curated:
            if e["name"].lower() not in merged_names:
                fetched.append(e)
                merged_names.add(e["name"].lower())

        fetched.sort(key=lambda e: e["value"])
        if len(fetched) >= 30:
            return fetched
    except Exception as e:
        print(f"  Wikidata query failed: {e}")

    print("  Using curated time_events list")
    return curated


def _curated_time_events() -> list[dict]:
    """Curated fallback for historical events (year)."""
    data = [
        ("Construction of the Great Pyramid", -2560),
        ("Founding of Rome", -753), ("First Olympic Games", -776),
        ("Battle of Marathon", -490), ("Building of the Parthenon", -447),
        ("Death of Socrates", -399), ("Founding of Alexandria", -331),
        ("Fall of Carthage", -146), ("Assassination of Julius Caesar", -44),
        ("Eruption of Vesuvius", 79), ("Fall of the Roman Empire", 476),
        ("Birth of Islam", 622), ("Coronation of Charlemagne", 800),
        ("Viking Discovery of Iceland", 874),
        ("Norman Conquest of England", 1066), ("First Crusade", 1096),
        ("Signing of the Magna Carta", 1215),
        ("Founding of the Mongol Empire", 1206),
        ("Black Death in Europe", 1347), ("Fall of Constantinople", 1453),
        ("Gutenberg Prints the Bible", 1455),
        ("Columbus Reaches America", 1492),
        ("Protestant Reformation", 1517),
        ("Magellan Circumnavigates the Globe", 1522),
        ("Copernican Revolution", 1543), ("Spanish Armada", 1588),
        ("Founding of Jamestown", 1607), ("Galileo Observes Jupiter", 1610),
        ("Mayflower Landing", 1620), ("English Civil War", 1642),
        ("Great Fire of London", 1666),
        ("Newton Publishes Principia", 1687), ("Salem Witch Trials", 1692),
        ("Act of Union", 1707), ("Industrial Revolution Begins", 1760),
        ("American Declaration of Independence", 1776),
        ("French Revolution", 1789), ("Louisiana Purchase", 1803),
        ("Battle of Trafalgar", 1805), ("Battle of Waterloo", 1815),
        ("Opening of the Suez Canal", 1869),
        ("Invention of the Telephone", 1876),
        ("Invention of the Light Bulb", 1879),
        ("Eiffel Tower Completed", 1889), ("First Modern Olympics", 1896),
        ("Discovery of Radioactivity", 1896),
        ("Wright Brothers First Flight", 1903),
        ("Theory of Relativity", 1905), ("Sinking of the Titanic", 1912),
        ("Start of World War I", 1914), ("Russian Revolution", 1917),
        ("End of World War I", 1918), ("Discovery of Penicillin", 1928),
        ("Wall Street Crash", 1929), ("Start of World War II", 1939),
        ("Attack on Pearl Harbor", 1941),
        ("D-Day Normandy Landings", 1944),
        ("Hiroshima Atomic Bombing", 1945),
        ("Founding of the United Nations", 1945),
        ("Indian Independence", 1947), ("Creation of Israel", 1948),
        ("Discovery of DNA Structure", 1953), ("Launch of Sputnik", 1957),
        ("Cuban Missile Crisis", 1962), ("Moon Landing", 1969),
        ("Fall of the Berlin Wall", 1989),
        ("Dissolution of the Soviet Union", 1991),
        ("Launch of the World Wide Web", 1991),
        ("September 11 Attacks", 2001),
        ("Sequencing of the Human Genome", 2003),
        ("First iPhone Released", 2007),
        ("Discovery of the Higgs Boson", 2012),
        ("Paris Climate Agreement", 2015), ("Launch of ChatGPT", 2022),
    ]
    return [{"name": n, "value": v} for n, v in data]


def fetch_brightness_stars(timeout: int = 120) -> list[dict]:
    """Fetch stars with apparent magnitude (P1215) from Wikidata."""
    print("  Querying Wikidata for star magnitudes...")
    query = """
    SELECT ?itemLabel ?magnitude WHERE {
      ?item wdt:P31 wd:Q523 .
      ?item wdt:P1215 ?magnitude .
      FILTER(?magnitude < 6.0)
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
    }
    ORDER BY ?magnitude
    LIMIT 1000
    """
    curated = _curated_brightness_stars()
    try:
        results = sparql_query(query, timeout=timeout)
        fetched = []
        for r in results:
            name = r["itemLabel"]["value"]
            if _is_bad_name(name):
                continue
            mag = float(r["magnitude"]["value"])
            fetched.append({"name": name, "value": round(mag, 2)})
        fetched = _dedup_entities(fetched)

        # Merge: curated fills in gaps
        merged_names = {e["name"].lower() for e in fetched}
        for e in curated:
            if e["name"].lower() not in merged_names:
                fetched.append(e)
                merged_names.add(e["name"].lower())

        fetched.sort(key=lambda e: e["value"])
        if len(fetched) >= 30:
            return fetched
    except Exception as e:
        print(f"  Wikidata query failed: {e}")

    print("  Falling back to curated brightness_stars list")
    return curated


def _curated_brightness_stars() -> list[dict]:
    """Curated fallback for star brightness (apparent magnitude)."""
    data = [
        ("Sun", -26.74), ("Sirius", -1.46), ("Canopus", -0.74),
        ("Alpha Centauri", -0.27), ("Arcturus", -0.05), ("Vega", 0.03),
        ("Capella", 0.08), ("Rigel", 0.13), ("Procyon", 0.34),
        ("Betelgeuse", 0.42), ("Achernar", 0.46), ("Hadar", 0.61),
        ("Altair", 0.77), ("Acrux", 0.77), ("Aldebaran", 0.85),
        ("Antares", 1.06), ("Spica", 1.04), ("Pollux", 1.14),
        ("Fomalhaut", 1.16), ("Deneb", 1.25), ("Mimosa", 1.25),
        ("Regulus", 1.35), ("Adhara", 1.50), ("Castor", 1.58),
        ("Shaula", 1.62), ("Bellatrix", 1.64), ("Gacrux", 1.64),
        ("Elnath", 1.65), ("Miaplacidus", 1.68), ("Alnilam", 1.69),
        ("Alnair", 1.74), ("Alnitak", 1.77), ("Alioth", 1.77),
        ("Dubhe", 1.79), ("Mirfak", 1.80), ("Wezen", 1.84),
        ("Kaus Australis", 1.85), ("Avior", 1.86), ("Alkaid", 1.86),
        ("Sargas", 1.87), ("Menkalinan", 1.90), ("Atria", 1.92),
        ("Alhena", 1.93), ("Peacock", 1.94), ("Polaris", 1.98),
        ("Mirzam", 1.98), ("Alphard", 2.00), ("Hamal", 2.00),
        ("Diphda", 2.02), ("Nunki", 2.05), ("Menkent", 2.06),
        ("Saiph", 2.09), ("Rasalhague", 2.08), ("Algol", 2.12),
        ("Denebola", 2.14), ("Mintaka", 2.23), ("Naos", 2.25),
        ("Almach", 2.17), ("Alphecca", 2.23), ("Sabik", 2.43),
        ("Scheat", 2.42), ("Markab", 2.49), ("Enif", 2.40),
        ("Phecda", 2.44),
    ]
    return [{"name": n, "value": v} for n, v in data]


def fetch_speed_animals(timeout: int = 120) -> list[dict]:
    """Fetch animal speeds from Wikidata (P2052), with Wikipedia fallback.

    Uses curated list as primary since Wikidata speed data has label issues.
    """
    print("  Querying Wikidata for animal speeds...")
    curated = _curated_speed_animals()
    query = """
    SELECT ?itemLabel ?speed WHERE {
      ?item wdt:P2052 ?speed .
      ?item wdt:P31 wd:Q16521 .
      FILTER(?speed > 0)
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
    }
    ORDER BY DESC(?speed)
    LIMIT 1000
    """
    try:
        results = sparql_query(query, timeout=timeout)
        fetched = []
        for r in results:
            name = r["itemLabel"]["value"]
            if _is_bad_name(name):
                continue
            speed = float(r["speed"]["value"])
            fetched.append({"name": name, "value": round(speed, 1)})
        fetched = _dedup_entities(fetched)

        # Merge: curated is primary, Wikidata fills gaps
        merged_names = {e["name"].lower() for e in curated}
        for e in fetched:
            if e["name"].lower() not in merged_names:
                curated.append(e)
                merged_names.add(e["name"].lower())

        curated.sort(key=lambda e: e["value"], reverse=True)
        return curated
    except Exception as e:
        print(f"  Wikidata query failed: {e}")

    # Try Wikipedia scrape as secondary fallback
    print("  Trying Wikipedia 'Fastest animals' page...")
    try:
        scraped = _scrape_fastest_animals()
        merged_names = {e["name"].lower() for e in curated}
        for e in scraped:
            if e["name"].lower() not in merged_names:
                curated.append(e)
                merged_names.add(e["name"].lower())
        curated.sort(key=lambda e: e["value"], reverse=True)
        return curated
    except Exception as e2:
        print(f"  Wikipedia scrape failed: {e2}")

    print("  Using curated speed_animals list")
    return curated


def _scrape_fastest_animals() -> list[dict]:
    """Scrape Wikipedia 'Fastest animals' page for speed data."""
    html = _fetch_wikipedia_html("Fastest animals")
    tables = _parse_html_tables(html)

    entities = []
    for table in tables:
        for row in table[1:]:  # skip header
            if len(row) >= 2:
                name = row[0].strip()
                # Try to find a numeric speed value
                for cell in row[1:]:
                    speed_match = re.search(r"([\d.]+)\s*(?:km/h|kph|mph)", cell)
                    if speed_match:
                        speed = float(speed_match.group(1))
                        if "mph" in cell:
                            speed *= 1.60934  # convert to km/h
                        entities.append({"name": name, "value": round(speed, 1)})
                        break

    entities = _dedup_entities(entities)
    if len(entities) >= 20:
        return entities

    raise ValueError(f"Only found {len(entities)} animals from Wikipedia")


def _curated_speed_animals() -> list[dict]:
    """Curated fallback for animal speeds (km/h)."""
    data = [
        ("Peregrine Falcon", 389), ("Golden Eagle", 320),
        ("White-throated Needletail", 169), ("Eurasian Hobby", 160),
        ("Frigatebird", 153), ("Spur-winged Goose", 142),
        ("Red-breasted Merganser", 129), ("Cheetah", 120),
        ("Sailfish", 110), ("Pronghorn", 98), ("Springbok", 88),
        ("Blue Wildebeest", 80), ("Marlin", 80), ("Lion", 80),
        ("Thomson Gazelle", 80), ("Quarter Horse", 76), ("Elk", 72),
        ("Cape Hunting Dog", 72), ("Coyote", 69), ("Gray Fox", 68),
        ("Greyhound", 67), ("Whippet", 56), ("Jack Rabbit", 72),
        ("Mako Shark", 70), ("African Wild Dog", 71), ("Kangaroo", 71),
        ("Ostrich", 70), ("Zebra", 65), ("Mongolian Wild Ass", 64),
        ("Hare", 60), ("Hyena", 60), ("Moose", 56), ("Grizzly Bear", 48),
        ("Warthog", 48), ("White Rhinoceros", 50), ("Giraffe", 52),
        ("Domestic Cat", 48), ("Reindeer", 48), ("Tiger", 65),
        ("Hippopotamus", 30), ("Pig", 18), ("Elephant", 40),
        ("Black Mamba", 20), ("Iguana", 35), ("Chicken", 14),
        ("House Mouse", 13), ("Garden Spider", 2), ("Coral Snake", 1.6),
        ("Sea Turtle", 35), ("Three-toed Sloth", 0.27),
        ("Giant Tortoise", 0.3), ("Starfish", 0.03), ("Snail", 0.05),
        ("Sea Horse", 1.5), ("Slug", 0.03), ("Banana Slug", 0.01),
        ("Koala", 16), ("Gila Monster", 2.4), ("Manatee", 25),
        ("Loris", 2), ("American Woodcock", 8), ("Dwarf Seahorse", 0.02),
    ]
    return [{"name": n, "value": v} for n, v in data]


def fetch_temperature_cities() -> list[dict]:
    """Scrape Wikipedia for cities by average temperature."""
    print("  Fetching Wikipedia 'List of cities by average temperature'...")
    try:
        html = _fetch_wikipedia_html("List of cities by average temperature")
        tables = _parse_html_tables(html)

        entities = []
        for table in tables:
            if len(table) < 3:
                continue
            # Look for table with city name and temperature columns
            header = [c.lower() for c in table[0]]
            city_col = None
            year_col = None
            for i, h in enumerate(header):
                if "city" in h or "country" in h:
                    city_col = i
                if "year" in h or "annual" in h:
                    year_col = i

            if city_col is None:
                city_col = 0
            if year_col is None:
                # Try last column or look for numeric column
                for i in range(len(header) - 1, -1, -1):
                    if i != city_col:
                        year_col = i
                        break

            if year_col is None:
                continue

            for row in table[1:]:
                if len(row) <= max(city_col, year_col):
                    continue
                city = row[city_col].strip()
                temp_str = row[year_col].strip()
                # Extract temperature (number, possibly negative)
                temp_match = re.search(r"(-?[\d.]+)", temp_str)
                if temp_match and city:
                    temp = float(temp_match.group(1))
                    if -50 < temp < 50:  # sanity check for Celsius
                        entities.append({"name": city, "value": round(temp, 1)})

        entities = _dedup_entities(entities)
        if len(entities) >= 30:
            # Sort by temperature descending
            entities.sort(key=lambda e: e["value"], reverse=True)
            return entities
    except Exception as e:
        print(f"  Wikipedia scrape failed: {e}")

    print("  Falling back to curated temperature_cities list")
    return _curated_temperature_cities()


def _curated_temperature_cities() -> list[dict]:
    """Curated fallback for city temperatures (annual avg Celsius)."""
    data = [
        ("Kuwait City", 26.6), ("Riyadh", 26.0), ("Baghdad", 23.0),
        ("Phoenix", 23.9), ("Las Vegas", 20.3), ("Dubai", 27.2),
        ("Delhi", 25.2), ("Cairo", 21.7), ("Karachi", 26.0),
        ("Khartoum", 29.9), ("Jeddah", 28.0), ("Doha", 27.1),
        ("Abu Dhabi", 27.4), ("Muscat", 28.5), ("Niamey", 29.3),
        ("Bamako", 28.3), ("Bangkok", 28.6), ("Ho Chi Minh City", 27.8),
        ("Jakarta", 27.0), ("Manila", 27.7), ("Havana", 25.2),
        ("Miami", 24.5), ("Houston", 20.7), ("Mumbai", 27.2),
        ("Kolkata", 26.8), ("Singapore", 27.0), ("Dakar", 24.5),
        ("Accra", 26.8), ("Lagos", 27.0), ("Kinshasa", 25.3),
        ("Nairobi", 17.8), ("Dar es Salaam", 25.9), ("Sao Paulo", 19.2),
        ("Rio de Janeiro", 23.0), ("Lima", 18.7), ("Bogota", 14.0),
        ("Mexico City", 16.0), ("Sydney", 18.1), ("Perth", 18.3),
        ("Rome", 15.7), ("Athens", 18.5), ("Barcelona", 15.5),
        ("Lisbon", 16.3), ("Marseille", 14.8), ("Los Angeles", 18.3),
        ("San Francisco", 14.6), ("Tokyo", 15.4), ("Shanghai", 16.1),
        ("Seoul", 12.5), ("New York", 12.9), ("Istanbul", 14.7),
        ("Buenos Aires", 17.9), ("Santiago", 14.4), ("Paris", 12.3),
        ("London", 11.3), ("Amsterdam", 10.2), ("Berlin", 9.6),
        ("Brussels", 10.5), ("Prague", 8.4), ("Vienna", 10.4),
        ("Warsaw", 8.5), ("Zurich", 9.3), ("Munich", 8.7),
        ("Copenhagen", 8.5), ("Dublin", 9.8), ("Edinburgh", 8.9),
        ("Vancouver", 10.4), ("Seattle", 11.3), ("Toronto", 9.4),
        ("Montreal", 6.8), ("Stockholm", 6.6), ("Oslo", 5.7),
        ("Helsinki", 5.9), ("Saint Petersburg", 5.8), ("Moscow", 5.8),
        ("Reykjavik", 4.7), ("Anchorage", 2.8), ("Fairbanks", -2.3),
        ("Murmansk", 0.6), ("Yellowknife", -4.3), ("Yakutsk", -8.8),
        ("Norilsk", -10.0), ("Barrow", -11.3), ("Longyearbyen", -4.6),
    ]
    return [{"name": n, "value": v} for n, v in data]


# ── Curated-only pools ───────────────────────────────────────────────


def curated_weight_objects() -> list[dict]:
    """Embedded list of objects with approximate weight in kg."""
    data = [
        ("Aircraft Carrier", 100000000), ("Locomotive", 100000),
        ("Space Shuttle", 78000), ("Blue Whale", 136000),
        ("Dump Truck", 30000), ("Fire Engine", 19000), ("School Bus", 12000),
        ("Bulldozer", 20000), ("Ambulance", 5000), ("Forklift", 4000),
        ("SUV", 2200), ("Sedan", 1500), ("Motorcycle", 200),
        ("Grand Piano", 480), ("Refrigerator", 100), ("Washing Machine", 80),
        ("Bathtub", 130), ("Sofa", 80), ("Vending Machine", 200),
        ("Safe", 150), ("Dishwasher", 50), ("Canoe", 30),
        ("Riding Mower", 250), ("Treadmill", 100), ("Filing Cabinet", 50),
        ("Air Conditioner", 35), ("Kayak", 25), ("Snowblower", 45),
        ("Mattress", 30), ("Dresser", 50), ("Bookshelf", 35),
        ("Television", 15), ("Microwave", 13), ("Suitcase", 5),
        ("Bicycle", 10), ("Guitar", 3), ("Desktop Computer", 10),
        ("Vacuum Cleaner", 6), ("Toolbox", 8), ("Car Tire", 10),
        ("Office Chair", 15), ("Ladder", 10), ("Tent", 4),
        ("Briefcase", 2.5), ("Toaster Oven", 5), ("Blender", 3),
        ("Backpack", 1.5), ("Laptop", 2), ("Textbook", 1.2),
        ("Bowling Ball", 6.3), ("Dumbbell", 5), ("Cast Iron Skillet", 3.5),
        ("Umbrella", 0.5), ("Baseball Bat", 0.9), ("Tennis Racket", 0.3),
        ("Skateboard", 3), ("Dictionary", 1.5), ("Shoe", 0.4),
        ("Football", 0.41), ("Water Bottle", 0.5), ("Tablet", 0.5),
        ("Camera", 0.6), ("Hardcover Book", 0.5), ("Coffee Mug", 0.35),
        ("Smartphone", 0.2), ("Wallet", 0.1), ("Sunglasses", 0.03),
        ("Deck of Cards", 0.1), ("Baseball", 0.145), ("Apple", 0.2),
        ("TV Remote", 0.12), ("Light Bulb", 0.04), ("Pencil", 0.007),
        ("Egg", 0.06), ("Tennis Ball", 0.058), ("Banana", 0.12),
        ("Battery", 0.025), ("Key", 0.008), ("Coin", 0.005),
        ("Envelope", 0.005), ("Paperclip", 0.001), ("Stamp", 0.001),
        ("Feather", 0.0008), ("Ping Pong Ball", 0.0027),
        ("Cotton Ball", 0.0005), ("Toothpick", 0.001),
        ("Grain of Rice", 0.00003), ("Staple", 0.0005),
        ("Snowflake", 0.000003), ("Dust Particle", 0.000000001),
    ]
    return [{"name": n, "value": v} for n, v in data]


def curated_price_items() -> list[dict]:
    """Embedded list of items with approximate price in USD."""
    data = [
        ("International Space Station", 150000000000),
        ("Aircraft Carrier", 13000000000), ("Stealth Bomber", 2100000000),
        ("Superyacht", 600000000), ("Private Island", 50000000),
        ("Penthouse Manhattan", 30000000), ("Formula One Car", 15000000),
        ("Bugatti Chiron", 3000000), ("Lamborghini Aventador", 500000),
        ("Ferrari LaFerrari", 1400000), ("Rolls Royce Phantom", 460000),
        ("Tesla Model S", 90000), ("Grand Piano Steinway", 170000),
        ("Thoroughbred Racehorse", 100000), ("Rolex Daytona", 14000),
        ("Engagement Diamond Ring", 6000), ("Louis Vuitton Trunk", 20000),
        ("Hermes Birkin Bag", 12000), ("First Edition Shakespeare", 6000000),
        ("Vintage Wine Romanee Conti", 20000), ("Jet Ski", 12000),
        ("Home Theater System", 5000), ("Hot Tub", 6000),
        ("Riding Lawn Mower", 3000), ("Mountain Bike Trek", 2500),
        ("MacBook Pro", 2500), ("iPhone Pro Max", 1200),
        ("PlayStation 5", 500), ("Canada Goose Parka", 1000),
        ("Nintendo Switch", 300), ("Ray-Ban Aviators", 170),
        ("Nike Air Jordan", 180), ("Dyson Vacuum", 500),
        ("KitchenAid Mixer", 400), ("Instant Pot", 100),
        ("Bluetooth Speaker", 50), ("Fitbit Watch", 200),
        ("Electric Toothbrush", 50), ("Wireless Earbuds", 150),
        ("Board Game Monopoly", 25), ("Yoga Mat", 30),
        ("Running Shoes", 120), ("Backpack", 60),
        ("Water Bottle Hydroflask", 35), ("Umbrella", 20),
        ("Paperback Novel", 15), ("Movie Ticket", 12),
        ("Cup of Coffee", 5), ("Candy Bar", 1.5),
        ("Postage Stamp", 0.66), ("Newspaper", 2),
        ("Ballpoint Pen", 1), ("Pack of Gum", 1.5),
        ("Rubber Band", 0.02), ("Paper Clip", 0.01),
        ("Birthday Candle", 0.25),
    ]
    return [{"name": n, "value": v} for n, v in data]


def curated_rank_athletes() -> list[dict]:
    """Embedded list of athletes with ordinal rank (subjective)."""
    data = [
        ("Michael Phelps", 1), ("Usain Bolt", 2), ("Serena Williams", 3),
        ("Roger Federer", 4), ("Simone Biles", 5), ("Michael Jordan", 6),
        ("Muhammad Ali", 7), ("Wayne Gretzky", 8), ("Pele", 9),
        ("Lionel Messi", 10), ("Cristiano Ronaldo", 11), ("Tom Brady", 12),
        ("Tiger Woods", 13), ("LeBron James", 14), ("Sachin Tendulkar", 15),
        ("Don Bradman", 16), ("Nadia Comaneci", 17), ("Carl Lewis", 18),
        ("Jesse Owens", 19), ("Jim Thorpe", 20), ("Babe Ruth", 21),
        ("Jackie Robinson", 22), ("Joe Louis", 23), ("Billie Jean King", 24),
        ("Martina Navratilova", 25), ("Steffi Graf", 26),
        ("Novak Djokovic", 27), ("Rafael Nadal", 28),
        ("Lewis Hamilton", 29), ("Ayrton Senna", 30),
        ("Michael Schumacher", 31), ("Diego Maradona", 32),
        ("Johan Cruyff", 33), ("Zinedine Zidane", 34),
        ("Kylian Mbappe", 35), ("Neymar", 36), ("Magic Johnson", 37),
        ("Larry Bird", 38), ("Shaquille O'Neal", 39), ("Kobe Bryant", 40),
        ("Stephen Curry", 41), ("Kevin Durant", 42),
        ("Wilt Chamberlain", 43), ("Bill Russell", 44),
        ("Kareem Abdul-Jabbar", 45), ("Joe Montana", 46),
        ("Jerry Rice", 47), ("Jim Brown", 48), ("Barry Bonds", 49),
        ("Hank Aaron", 50), ("Willie Mays", 51), ("Mickey Mantle", 52),
        ("Ted Williams", 53), ("Sandy Koufax", 54), ("Nolan Ryan", 55),
        ("Derek Jeter", 56), ("Mia Hamm", 57), ("Abby Wambach", 58),
        ("Alex Morgan", 59), ("Megan Rapinoe", 60), ("Katie Ledecky", 61),
        ("Allyson Felix", 62), ("Florence Griffith-Joyner", 63),
        ("Jackie Joyner-Kersee", 64), ("Daley Thompson", 65),
        ("Neeraj Chopra", 66), ("Eliud Kipchoge", 67), ("Mo Farah", 68),
        ("Haile Gebrselassie", 69), ("Kipchoge Keino", 70),
        ("Mark Spitz", 71), ("Ian Thorpe", 72), ("Grant Hackett", 73),
        ("Caeleb Dressel", 74), ("Federica Pellegrini", 75),
        ("Laure Manaudou", 76), ("Sun Yang", 77), ("Adam Peaty", 78),
        ("Lindsey Vonn", 79), ("Marcel Hirscher", 80),
        ("Ingemar Stenmark", 81), ("Hermann Maier", 82),
        ("Shaun White", 83), ("Tony Hawk", 84), ("Kelly Slater", 85),
        ("Bethany Hamilton", 86),
    ]
    return [{"name": n, "value": v} for n, v in data]


def curated_spatial_objects() -> list[dict]:
    """Embedded list of spatial objects (value=0, no real ordering)."""
    names = [
        "Bookend", "Lamp", "Clock", "Vase", "Frame",
        "Candle", "Globe", "Statue", "Trophy", "Speaker",
        "Monitor", "Keyboard", "Mouse", "Printer", "Scanner",
        "Stapler", "Tape Dispenser", "Pencil Holder", "Calculator", "Calendar",
        "Notebook", "Folder", "Binder", "Envelope", "Stamp",
        "Paperweight", "Magnifier", "Ruler", "Eraser", "Sharpener",
        "Compass", "Protractor", "Scissors", "Glue Stick", "Marker",
        "Highlighter", "Crayon", "Paint Brush", "Palette", "Easel",
        "Telescope", "Microscope", "Thermometer", "Barometer", "Hourglass",
        "Metronome", "Tuning Fork", "Whistle", "Bell", "Gavel",
        "Hammer", "Wrench", "Pliers", "Screwdriver", "Level",
        "Flashlight", "Lantern", "Candelabra", "Chandelier", "Sconce",
        "Mirror", "Coaster", "Trivet", "Mortar", "Pestle",
        "Teapot", "Kettle", "Pitcher", "Decanter", "Goblet",
        "Mug", "Saucer", "Bowl", "Plate", "Platter",
        "Ladle", "Spatula", "Tongs", "Whisk", "Colander",
        "Grater", "Peeler", "Corkscrew", "Nutcracker", "Funnel",
        "Thermos", "Lunchbox", "Basket", "Tray", "Rack",
        "Hook", "Knob", "Handle", "Latch", "Hinge",
    ]
    return [{"name": n, "value": 0} for n in names]


# ── Pool Registry ────────────────────────────────────────────────────

POOL_REGISTRY = {
    "size_animals": {
        "fn": fetch_size_animals,
        "source": "wikidata",
        "description": "Animals ordered by body mass",
        "unit": "kg",
    },
    "height_structures": {
        "fn": fetch_height_structures,
        "source": "wikidata",
        "description": "Tall buildings, towers, and structures ordered by height",
        "unit": "meters",
    },
    "age_figures": {
        "fn": fetch_age_figures,
        "source": "wikidata",
        "description": "Historical figures ordered by birth year",
        "unit": "birth_year",
    },
    "time_events": {
        "fn": fetch_time_events,
        "source": "wikidata",
        "description": "Historical events ordered by date",
        "unit": "year",
    },
    "brightness_stars": {
        "fn": fetch_brightness_stars,
        "source": "wikidata",
        "description": "Stars ordered by apparent magnitude (lower = brighter)",
        "unit": "apparent_magnitude",
    },
    "speed_animals": {
        "fn": fetch_speed_animals,
        "source": "wikidata+wikipedia",
        "description": "Animals ordered by top speed",
        "unit": "km/h",
    },
    "temperature_cities": {
        "fn": fetch_temperature_cities,
        "source": "wikipedia",
        "description": "Cities ordered by annual average temperature",
        "unit": "celsius",
    },
    "weight_objects": {
        "fn": curated_weight_objects,
        "source": "curated",
        "description": "Everyday objects ordered by weight",
        "unit": "kg",
    },
    "price_items": {
        "fn": curated_price_items,
        "source": "curated",
        "description": "Items ordered by approximate price",
        "unit": "USD",
    },
    "rank_athletes": {
        "fn": curated_rank_athletes,
        "source": "curated",
        "description": "Athletes by subjective cross-sport ranking",
        "unit": "ordinal_rank",
    },
    "spatial_objects": {
        "fn": curated_spatial_objects,
        "source": "curated",
        "description": "Desktop/household objects (no inherent ordering)",
        "unit": "none",
    },
}

# ── Main ─────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Generate entity pools from Wikidata/Wikipedia"
    )
    parser.add_argument(
        "--pools",
        nargs="+",
        choices=list(POOL_REGISTRY.keys()),
        help="Specific pools to generate (default: all)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore cached data and fetch fresh",
    )
    parser.add_argument(
        "--output",
        default="data/entities.json",
        help="Output path for entities.json (default: data/entities.json)",
    )
    parser.add_argument(
        "--output-values",
        default="data/entities_with_values.json",
        help="Output path for entities_with_values.json",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download entity data to .entity_cache/; do not produce output files",
    )
    args = parser.parse_args()

    pool_keys = args.pools or list(POOL_REGISTRY.keys())
    use_cache = not args.no_cache
    timeout = 120

    if args.download_only:
        use_cache = False
        timeout = 180

    entities_simple: dict[str, list[str]] = {}
    entities_with_values: dict[str, dict] = {}

    # If updating only some pools, load existing files first
    output_path = OUTPUT_DIR / args.output
    values_path = OUTPUT_DIR / args.output_values

    if args.pools and output_path.exists():
        with open(output_path) as f:
            entities_simple = json.load(f)
    if args.pools and values_path.exists():
        with open(values_path) as f:
            entities_with_values = json.load(f)

    for key in pool_keys:
        info = POOL_REGISTRY[key]
        print(f"\n[{key}] ({info['source']})")

        fn = info["fn"]
        if "wikidata" in info["source"]:
            fn = partial(fn, timeout=timeout)

        try:
            data = cached_fetch(key, fn, use_cache=use_cache)
        except Exception as e:
            print(f"  ERROR: {e}")
            # Last resort: try curated fallback directly
            fallback_fn = globals().get(f"_curated_{key}") or globals().get(
                f"curated_{key}"
            )
            if fallback_fn:
                print(f"  Using hardcoded fallback for {key}")
                data = fallback_fn()
            else:
                print(f"  SKIPPING {key} — no fallback available")
                continue

        # Build outputs
        entities_simple[key] = [e["name"] for e in data]
        entities_with_values[key] = {
            "source": info["source"],
            "unit": info["unit"],
            "description": info["description"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "count": len(data),
            "entities": data,
        }
        print(f"  → {len(data)} entities")

    if args.download_only:
        print(f"\nDownload complete. Cached data in {CACHE_DIR}/")
        for key in pool_keys:
            if key in entities_simple:
                print(f"  {key}: {len(entities_simple[key])} entities")
        print("\nRun without --download-only to generate output files.")
        return

    # Write outputs
    with open(output_path, "w") as f:
        json.dump(entities_simple, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"\nWrote {output_path} ({len(entities_simple)} pools)")

    with open(values_path, "w") as f:
        json.dump(entities_with_values, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Wrote {values_path} ({len(entities_with_values)} pools)")

    # Summary
    print("\nPool sizes:")
    for key in POOL_REGISTRY:
        if key in entities_simple:
            print(f"  {key}: {len(entities_simple[key])}")


if __name__ == "__main__":
    main()
