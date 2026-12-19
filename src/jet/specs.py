"""
Instrument specs (tick, lot, minimum size, minimum notional) as they were at a time, from the versions Qubx's
instrument service keeps for each listing: load(..., specs_at="2026-12-10") runs on the specs a Qubx run made then read.
"""

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd


class Specs:
    """
    Each listing's version valid at a time, from the instrument service's /snapshot: the listing's versions with
    `valid_from` and `valid_to`, each with its own tick, lot, minimum size and minimum notional. Qubx's lookup builds an
    instrument from the current version only (`valid_to` None), so a run made today reads today's specs.
    """

    FIELDS = ("tick_size", "lot_size", "min_size", "min_notional")

    @staticmethod
    def listings(exchanges: list[str]) -> dict[str, dict]:
        """
        The instrument service's listings of `exchanges`, by listing id, read as Qubx's lookup reads them (the URL and
        token of Qubx's settings.instrument_lookup).
        """
        import httpx
        from qubx.config import settings

        cfg = settings.instrument_lookup
        if cfg.type != "service" or not cfg.url:
            raise ValueError(f"load(..., specs_at=...) reads the specs' versions from Qubx's instrument service; Qubx's instrument_lookup is {cfg.type!r}")  # fmt: skip
        headers = {"Authorization": f"Bearer {cfg.token}"} if cfg.token else {}
        with httpx.Client(headers=headers, timeout=httpx.Timeout(connect=5.0, read=120.0, write=5.0, pool=5.0)) as client:  # fmt: skip
            r = client.get(f"{cfg.url.rstrip('/')}/snapshot", params=[("exchange", e) for e in exchanges])
            r.raise_for_status()
        return {listing["id"]: listing for listing in r.json()["listings"]}

    @staticmethod
    def at(instruments: list[Any], listings: dict[str, dict], when: Any) -> tuple[list[Any], int]:
        """
        `instruments` with the specs of their listing's version valid at `when` (valid_from <= when < valid_to). Before
        a listing's first version, its earliest one; an instrument with no listing id, or one the listings lack, as it
        is. Returns them and the number of rows given their earliest version for lack of an older one.
        """
        when = pd.Timestamp(when)
        when = when.tz_localize("UTC") if when.tzinfo is None else when.tz_convert("UTC")
        out, earlier = [], 0
        for i in instruments:
            listing = None if i is None or i.listing_id is None else listings.get(i.listing_id)
            if listing is None or not listing.get("versions"):
                out.append(i)
                continue
            versions = sorted(listing["versions"], key=lambda v: pd.Timestamp(v["valid_from"]))
            valid = [v for v in versions if pd.Timestamp(v["valid_from"]) <= when and (v.get("valid_to") is None or when < pd.Timestamp(v["valid_to"]))]  # fmt: skip
            if not valid:
                earlier += when < pd.Timestamp(versions[0]["valid_from"])
                v = versions[0] if when < pd.Timestamp(versions[0]["valid_from"]) else versions[-1]
            else:
                v = valid[0]
            out.append(replace(i, **{f: float(v[f] or 0.0) for f in Specs.FIELDS}))
        return out, earlier

    @staticmethod
    def pinned(instruments: list[Any], exchanges: list[str], when: Any) -> tuple[list[Any], np.ndarray]:
        """
        `instruments` pinned to `when` (Specs.at, listings read from the service), and their (rows, 4) tick, lot,
        minimum size and minimum notional; NaN for a row with no instrument. Warns when some rows have no version as
        early as `when`.
        """
        out, earlier = Specs.at(instruments, Specs.listings(exchanges), when)
        if earlier:
            warnings.warn(f"specs_at={str(when)!r}: {earlier} rows have no version that early (the service records from each listing's first version on); their earliest version is used", stacklevel=3)  # fmt: skip
        sizes = np.array([[np.nan] * 4 if i is None else [getattr(i, f) for f in Specs.FIELDS] for i in out], dtype=np.float64)  # fmt: skip
        return out, sizes.reshape(len(out), 4)
