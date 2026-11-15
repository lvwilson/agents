"""Allow running the package with ``python -m agents``."""
import sys

from .agents import main

sys.exit(main())
