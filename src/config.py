"""Study constants.

Every value here is part of the dataset's identity. Changing one changes which
rows the rules are scored against, so each is recorded in data/manifest.json at
generation time and printed by every script that reads the data.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
VENDOR = ROOT / "vendor"
DB_PATH = DATA / "fraud.db"
MANIFEST_PATH = DATA / "manifest.json"

# The upstream generator. MIT licensed, Copyright (c) 2016-2022 Brandon Harris.
# Pinned to a commit so the dataset cannot drift under us: the repository has
# had no pushes since June 2022, but a pin costs nothing and removes the risk.
GENERATOR_REPO = "https://github.com/namebrandon/Sparkov_Data_Generation.git"
GENERATOR_COMMIT = "b5eb45c89d36f2aa4ef16044a42945bed8b96d93"

# The generator pins Faker 13.12.0 and numpy 1.21.6, neither of which builds on
# current Python. It runs unmodified against these instead, which is what the
# version numbers below record -- they are observations, not preferences.
GENERATOR_DEPS = ["Faker", "numpy"]

# Study dataset. The seed is deliberately not the one used for the scouting
# sample in docs/PRIOR-KNOWLEDGE.md (that was 11, over calendar 2020), so no
# threshold in this repository is fitted to rows it is later scored against.
SEED = 20261221
N_CUSTOMERS = 1000
START_DATE = "01-01-2023"  # the generator parses MM-DD-YYYY
END_DATE = "12-31-2024"
