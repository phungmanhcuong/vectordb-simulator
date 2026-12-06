"""python -m vectordb_simulator serve --kind qdrant|chroma ..."""
import sys

from .server import main

sys.exit(main())
