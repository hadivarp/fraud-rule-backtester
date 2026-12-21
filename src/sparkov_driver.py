"""Deterministic driver for the upstream generator.

The only file in this project that imports a third-party package, and it never
runs under the project's interpreter -- sparkov.py invokes it with the
generator's own virtualenv under vendor/.

Why it exists. The generator ships `datagen.py`, which spreads work over a
process pool. Its `-seed` flag reaches only `Faker.seed()` inside
`datagen_customer`; the stdlib `random` and `numpy.random` streams that decide
how many transactions each customer makes, what they spend, when, and whether
they are defrauded are never seeded at all. Two runs with the same seed
produce different datasets -- in testing, 1,740,062 rows and then 1,751,181.

No upstream file is modified. This driver calls exactly the two functions
`datagen.py` calls, in one process, in a fixed order, with all three random
streams seeded before each stage. Three consecutive runs then produce
byte-identical output.
"""

import json
import os
import pathlib
import random
import sys

import numpy as np
from faker import Faker


def seed_everything(seed):
    """All three streams. Faker.seed() does not touch the other two."""
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    Faker.seed(seed)


def main():
    gen_dir = pathlib.Path(sys.argv[1]).resolve()
    out_dir = pathlib.Path(sys.argv[2]).resolve()
    seed = int(sys.argv[3])
    n_customers = int(sys.argv[4])
    start_date, end_date = sys.argv[5], sys.argv[6]

    os.chdir(gen_dir)
    sys.path.insert(0, str(gen_dir))
    import datagen_customer
    import datagen_transaction

    out_dir.mkdir(parents=True, exist_ok=True)
    config = gen_dir / "profiles" / "main_config.json"
    customers = out_dir / "customers.csv"

    seed_everything(seed)
    datagen_customer.main(n_customers, seed, config, str(customers))

    start = datagen_transaction.valid_date(start_date)
    end = datagen_transaction.valid_date(end_date)

    # Sorted, so the order profiles are generated in does not depend on dict
    # ordering in the config file.
    for i, profile in enumerate(sorted(json.loads(config.read_text()))):
        seed_everything(seed + 1 + i)
        datagen_transaction.main(
            customers,
            gen_dir / "profiles" / profile,
            start, end,
            out_dir / profile.replace(".json", ".csv"),
        )
        print(f"  {profile[:-5]}", flush=True)


if __name__ == "__main__":
    main()
