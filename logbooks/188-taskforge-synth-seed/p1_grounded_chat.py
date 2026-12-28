# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from research_briefs import PAPERS, write_papers
from rigging.filesystem.storage_path import StoragePath
from simpleqa_briefs import admit, render_facts

CONTACT = "Marin open research ingestion (https://github.com/marin-community/marin-logbooks/issues/188)"
WIKI_CATEGORIES = (
    "Museums in England",
    "Museums in Scotland",
    "Museums in Wales",
    "Railway museums in England",
    "Archaeological museums in the United Kingdom",
    "Art museums and galleries in England",
    "Local museums in England",
    "Historic house museums in England",
    "Maritime museums in the United Kingdom",
    "Museums in Ireland",
    "Museums in the Netherlands",
    "Museums in New York City",
    "Museums in Boston",
    "Museums in Chicago",
    "Museums in Los Angeles",
    "Museums in San Francisco",
    "Museums in Toronto",
    "Museums in Ontario",
    "Museums in Montreal",
    "Museums in Paris",
    "Museums in Berlin",
    "Museums in Copenhagen",
    "Museums in Stockholm",
    "Museums in Australia",
    "Railway stations in London",
    "Railway stations in Glasgow",
    "Railway stations in Wales",
    "Railway stations in Cornwall",
    "Railway stations in Devon",
    "Railway stations in Norfolk",
    "Railway stations in Kent",
    "Railway stations in Suffolk",
    "Railway stations in Essex",
    "Railway stations in Dorset",
    "Railway stations in Hampshire",
    "Railway stations in Surrey",
    "Bridges in London",
    "Bridges in Scotland",
    "Bridges in Paris",
    "Libraries in England",
    "Libraries in Scotland",
    "Libraries in the Netherlands",
)
FOUNDATION = re.compile(
    r"\b(?:was|were) (founded|established|opened)(?: to (?:the public|traffic|passengers))?"
    r" (?:in|on) (?:\d{1,2} )?(?:(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December)[ ,]+(?:\d{1,2},? )?)?((?:1[5-9]|20)\d{2})\b",
    re.I,
)
INFOBOX_DATE = re.compile(r"(?im)^\s*\|\s*(established|opened)\s*=(?P<value>[^\n]+)")
YEAR = re.compile(r"\b(?:1[5-9]|20)\d{2}\b")
LIMIT = 80


def fetch(endpoint, params):
    request = Request(endpoint + "?" + urlencode(params), headers={"User-Agent": CONTACT})
    with urlopen(request, timeout=45) as response:
        return response.read()


def wiki_query(params):
    data = json.loads(
        fetch(
            "https://en.wikipedia.org/w/api.php",
            {
                "action": "query",
                "format": "json",
                "formatversion": 2,
                **params,
            },
        )
    )
    if error := data.get("error"):
        raise ValueError(f"MediaWiki rejected the query: {error['code']}")
    time.sleep(1)
    return data


def wikipedia_facts():
    found = {}
    seen = set()
    for category in WIKI_CATEGORIES:
        members = wiki_query(
            {
                "list": "categorymembers",
                "cmtitle": "Category:" + category,
                "cmnamespace": "0",
                "cmlimit": "500",
            }
        )["query"]["categorymembers"]
        ids = [item["pageid"] for item in members if item["pageid"] not in seen]
        seen.update(ids)
        for start in range(0, len(ids), 20):
            data = wiki_query(
                {
                    "pageids": "|".join(map(str, ids[start : start + 20])),
                    "prop": "extracts|revisions",
                    "explaintext": "1",
                    "exintro": "1",
                    "exlimit": "20",
                    "rvprop": "ids|content",
                    "rvslots": "main",
                }
            )
            for item in data["query"]["pages"]:
                key = item["pageid"]
                if not item.get("revisions"):
                    continue
                revision = item["revisions"][0]
                passage = item.get("extract", "")
                for sentence in re.split(r"(?<=[.!?])\s+", passage)[:4]:
                    match = FOUNDATION.search(sentence)
                    if not match or len(sentence.split()) > 35:
                        continue
                    if not any(
                        token.casefold() in sentence.casefold() for token in item["title"].split()[:2] if len(token) > 3
                    ):
                        continue
                    verb, year = match.groups()
                    other = {
                        value
                        for observed, value in FOUNDATION.findall(passage)
                        if observed.casefold() == verb.casefold()
                    }
                    if other != {year}:
                        continue
                    found[key] = {
                        "page": item["title"],
                        "entity": item["title"],
                        "question": f"In what year was {item['title']} {verb.lower()}?",
                        "answer": year,
                        "quote": sentence,
                        "url": f"https://en.wikipedia.org/w/index.php?oldid={revision['revid']}",
                    }
                    break
                if key not in found:
                    content = revision["slots"]["main"]["content"]
                    infobox = content.split("==", 1)[0]
                    for match in INFOBOX_DATE.finditer(infobox):
                        quote = match.group().strip()
                        years = set(YEAR.findall(match["value"]))
                        if len(years) != 1 or len(quote.split()) > 25:
                            continue
                        verb = match[1].lower()
                        found[key] = {
                            "page": item["title"],
                            "entity": item["title"],
                            "question": f"In what year was {item['title']} {verb}?",
                            "answer": years.pop(),
                            "quote": quote,
                            "url": f"https://en.wikipedia.org/w/index.php?oldid={revision['revid']}",
                        }
                        break
                if len(found) >= LIMIT:
                    return tuple(found.values())
        print("P1_SIMPLEQA_SOURCE_PROGRESS", category, len(found), flush=True)
    return tuple(found.values())


def research_papers(*, limit=LIMIT, subject="physics:astro-ph", exclude=()):
    recent = date.today() - timedelta(days=42)
    if recent < date(2026, 7, 1):
        recent = date(2026, 7, 1)
    base = {"verb": "ListRecords", "metadataPrefix": "arXiv", "set": subject, "from": recent.isoformat()}
    papers = {}
    used = {paper[0].split("v")[0] for paper in PAPERS} | set(exclude)
    for _ in range(18):
        tree = ET.fromstring(fetch("https://oaipmh.arxiv.org/oai", base))
        if (error := tree.find("{*}error")) is not None:
            raise ValueError(f"arXiv rejected the metadata query: {error.get('code')}")
        for record in tree.findall(".//{*}metadata/{*}arXiv"):
            identifier = record.findtext("{*}id", "")
            created = record.findtext("{*}created", "")
            license_id = record.findtext("{*}license", "")
            if not identifier or identifier in used or not created or date.fromisoformat(created) < date(2026, 7, 1):
                continue
            if "creativecommons.org/licenses/by/" not in license_id:
                continue
            abstract = " ".join(record.findtext("{*}abstract", "").split())
            sentences = re.split(r"(?<=[.!?])\s+", abstract)
            evidence = next(
                (sentence for sentence in sentences if re.search(r"\d", sentence) and 12 <= len(sentence.split()) <= 35),
                "",
            )
            if not evidence:
                continue
            title = " ".join(record.findtext("{*}title", "").split())
            authors = ", ".join(
                " ".join(filter(None, (author.findtext("{*}forenames"), author.findtext("{*}keyname"))))
                for author in record.findall("{*}authors/{*}author")
            )
            doi = "10.48550/arXiv." + identifier
            papers[identifier] = (
                identifier,
                doi,
                authors,
                title,
                evidence,
                "Interpret one stated numerical result in its measurement context "
                "and identify what the evidence cannot determine.",
            )
            if len(papers) >= limit:
                return tuple(papers.values())
        token = tree.findtext(".//{*}resumptionToken")
        if not token:
            break
        time.sleep(3)
        base = {"verb": "ListRecords", "resumptionToken": token}
    return tuple(papers.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=("simpleqa-verified", "frontierscience-research"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--references", required=True)
    args = parser.parse_args()
    out, refs = StoragePath(args.output), StoragePath(args.references)
    if args.family == "simpleqa-verified":
        facts = wikipedia_facts()
        print("P1_GROUNDED_SOURCE_COUNT", args.family, len(facts), flush=True)
        render_facts(out, facts, start_rank=101)
        admit(out, refs, facts)
    else:
        papers = research_papers()
        print("P1_GROUNDED_SOURCE_COUNT", args.family, len(papers), flush=True)
        write_papers(out / args.family, refs, papers, start_rank=101)


if __name__ == "__main__":
    main()
