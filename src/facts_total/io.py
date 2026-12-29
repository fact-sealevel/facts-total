from dataclasses import dataclass
from typing import Tuple

import xarray as xr
import logging

logger = logging.getLogger(__name__)


@dataclass
class ComponentFile:
    """One input file."""

    path: str
    ds: xr.Dataset
    # (budget_term, source_region) pairs of a new-layout GMSL file, recorded
    # by facts_total.core.to_internal_layout before it sums them away.
    budget_terms: Tuple[Tuple[str, str], ...] = ()


def read_component(path: str) -> ComponentFile:
    """
    Reads one component-level projection file. Doesn't check, reorder or
    subset it: see `facts_total.checks.check_inputs` and
    `facts_total.core.select_common_coords`.
    """
    return ComponentFile(path=path, ds=xr.open_dataset(path, chunks="auto"))


def write_totaled_projections(
    outpath: str,
    totaled_ds: xr.Dataset,
) -> None:
    encoding = {"sea_level_change": {"zlib": True, "complevel": 4, "dtype": "f4"}}
    totaled_ds.to_netcdf(outpath, encoding=encoding)
    logger.info("Totaled projections written to %s", outpath)
