"""Listing sources. Only the offline seed is implemented; real scrapers plug in behind `ListingSource`."""

from typing import Protocol

import pandas as pd

from prv.schema import validate


class ListingSource(Protocol):
    def fetch(self) -> pd.DataFrame:
        """Return raw listings with the columns of `prv.schema.ListingFrame`."""


class CsvSource:
    def __init__(self, path):
        self.path = path

    def fetch(self) -> pd.DataFrame:
        return validate(pd.read_csv(self.path, parse_dates=["listing_date"]))


class PortalScraper:
    """Stub for a real portal scraper. Not implemented: respect each site's ToS/robots before adding."""

    def fetch(self) -> pd.DataFrame:
        raise NotImplementedError("Real scraping is out of scope for stage 1; use CsvSource.")
