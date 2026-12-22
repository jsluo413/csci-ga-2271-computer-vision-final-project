from pathlib import Path


def select(table, pilot_bodies=None):
    if (
        not table.part.eq("review").all()
        or not table.key.is_unique
        or not all(
            k.startswith(b + "_") and Path(k).name == k for k, b in zip(table.key, table.body)
        )
    ):
        raise ValueError("Expected unique review events only")
    chosen = table.loc[table.references > 0, ["body", "key"]]
    if pilot_bodies is not None:
        chosen = chosen.drop_duplicates("body").head(pilot_bodies)
    if chosen.empty:
        raise ValueError("No observed review inputs")
    return chosen
