import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    force=True,
)
logger = logging.getLogger("veco.test")
logging.getLogger("veco").setLevel(logging.DEBUG)

# Ensure the repository root is on sys.path when running without installation
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger.debug("Starting veco import")
from veco_ai import Vectorize
logger.debug("Finished veco import")

def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    db_path = project_root / "test" / "vector_db.json"
    test_data_directory = project_root / "test_data"

    logger.debug("Project root: %s", project_root)
    logger.debug("JSON DB: %s", db_path)
    logger.debug("Test data directory: %s", test_data_directory)

    db_path.parent.mkdir(parents=True, exist_ok=True)

    veco = Vectorize(preload_json_path=str(db_path))

    try:
        veco.load_database(str(db_path))
        logger.info("Database loaded (or initialized empty).")

        if test_data_directory.is_dir():
            for file in sorted(test_data_directory.iterdir()):
                logger.debug("Starting veco import for file: %s", file.name)
                if file.is_file():
                    try:
                        logger.debug("Vectorizing file: %s", file.name)
                        veco.vectorize(str(file), use_compression=False)
                        logger.info("OK: %s vectorized", file.name)
                    except Exception as e:
                        logger.error("ERROR: %s: %s", file.name, e)
        else:
            logger.warning("Missing test_data directory: %s", test_data_directory)

        veco.save_database(str(db_path))
        logger.info("Database updated and saved -> %s", db_path)
    finally:
        logger.debug("Closing veco instance")
        veco.close()


if __name__ == "__main__":
    main()
