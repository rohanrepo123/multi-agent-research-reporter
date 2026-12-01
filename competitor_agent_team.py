"""Compatibility launcher: the previous Streamlit app has migrated to the CLI."""
from main import main

if __name__ == "__main__":
    raise SystemExit(main())
