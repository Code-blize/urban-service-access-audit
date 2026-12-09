import argparse
import logging
import time

from src import ingest, grid, network, accessibility, optimize, visualize

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def run_pipeline(skip_ingest: bool = False) -> None:
    start = time.time()
    stages = [
        ("Stage 1: Spatial Data Ingestion & CRS Standardization", ingest.main, not skip_ingest),
        ("Stage 2: H3 Tessellation & WorldPop Demand Surface", grid.main, True),
        ("Stage 3: Road Friction Graph & OD Travel-Time Matrix", network.main, True),
        ("Stage 4: E2SFCA Accessibility & Vulnerability Audit", accessibility.main, True),
        ("Stage 5: MCLP Location-Allocation Optimization (p=3)", optimize.main, True),
        ("Stage 6: Publication Cartography Export", visualize.main, True),
    ]

    for title, fn, should_run in stages:
        if not should_run:
            logger.info(f"Skipping {title} (--skip-ingest enabled)")
            continue
        stage_start = time.time()
        logger.info(f"=== Starting {title} ===")
        fn()
        logger.info(f"=== Finished {title} in {time.time() - stage_start:.1f}s ===\n")

    logger.info(f"Full spatial pipeline completed in {time.time() - start:.1f}s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Urban Service Accessibility Gap Audit pipeline.")
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Reuse cached data/interim/ boundaries, raster, facilities, and road graph.",
    )
    args = parser.parse_args()
    run_pipeline(skip_ingest=args.skip_ingest)