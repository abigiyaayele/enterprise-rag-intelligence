"""Delete every document, passage and conversation. Needed after changing the index settings."""

import sys

from app.core.config import get_settings
from app.storage.database import drop_schema, open_pool


def main() -> None:
    if "--yes" not in sys.argv:
        reply = input("This deletes all documents and conversations. Type 'yes' to continue: ")
        if reply.strip().lower() != "yes":
            sys.exit("Nothing was deleted.")
    pool = open_pool(get_settings().database_url)
    drop_schema(pool)
    pool.close()
    print("The index is empty. Restart the API and upload the documents again.")


if __name__ == "__main__":
    main()
