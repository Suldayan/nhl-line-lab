from pathlib import Path
import pandas as pd
from schemas import SHIFTS_SCHEMA, PBP_SCHEMA, PLAYERS_SCHEMA

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# name -> (csv filename, schema, date columns)
TABLES = {
    "players": ("NHL_Players.csv", PLAYERS_SCHEMA, ["Birthday"]),
    "pbp":     ("Play-By-Play_NHL.csv", PBP_SCHEMA, []),
    "shifts":  ("NHL_Shifts.csv", SHIFTS_SCHEMA, []),
}


def convert(name, csv_name, schema, date_cols):
    csv_path = DATA_DIR / csv_name
    out_path = DATA_DIR / f"{name}.parquet"

    df = pd.read_csv(
        csv_path,
        dtype=schema,
        parse_dates=date_cols or False,
        date_format="%Y-%m-%d" if date_cols else None,
    )

    if df.empty:
        raise ValueError(f"{csv_name} parsed but has no rows")

    expected = set(schema) | set(date_cols)
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"{csv_name} is missing columns: {missing}")
    extra = set(df.columns) - expected
    if extra:
        raise ValueError(f"{csv_name} has columns not in the schema: {extra}")

    df.to_parquet(out_path, index=False)

    check = pd.read_parquet(out_path)
    if check.shape != df.shape:
        raise ValueError(f"{name}: shape changed on round trip: {df.shape} -> {check.shape}")

    changed = {
        c: (str(df[c].dtype), str(check[c].dtype))
        for c in df.columns
        if str(df[c].dtype) != str(check[c].dtype)
    }
    if changed:
        details = "\n".join(f"  {c}: {before} -> {after}" for c, (before, after) in changed.items())
        raise ValueError(f"{name}: dtypes changed on round trip:\n{details}")

    print(f"{name}: {df.shape[0]:,} rows, {df.shape[1]} cols -> {out_path.name}")


if __name__ == "__main__":
    for name, (csv_name, schema, date_cols) in TABLES.items():
        convert(name, csv_name, schema, date_cols)