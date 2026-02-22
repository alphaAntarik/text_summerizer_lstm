# push_data.py

import os
import sys
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.dialects.mysql import LONGTEXT, MEDIUMTEXT, VARCHAR
from dotenv import load_dotenv
from typing import Optional, Tuple, List, Dict  # <- added for 3.9

# Keep custom exception if available
try:
    from text_summerizer.exception.exception import SummeryException
except Exception:
    class SummeryException(RuntimeError):
        pass

load_dotenv()

SQL_URL = os.getenv('sql_connection_string')
TRAIN_TABLE = os.getenv('train_table')
TEST_TABLE = os.getenv('test_table')
VALIDATION_TABLE = os.getenv('validation_table')

TRAIN_CSV_PATH = 'data/train_data.csv'
TEST_CSV_PATH = 'data/test_data.csv'
VALIDATION_CSV_PATH = 'data/validation_data.csv'


def create_engine_mysql():
    """Create a robust SQLAlchemy engine for MySQL."""
    if not SQL_URL:
        raise SummeryException("sql_connection_string is missing in .env", sys)
    engine = create_engine(
        SQL_URL,
        pool_pre_ping=True,
        pool_recycle=1800,
        pool_size=5,
        max_overflow=10,
        connect_args={
            "connection_timeout": 600,   # mysql-connector-python
            "compress": True,
            "allow_local_infile": True,
        },
    )
    return engine


def read_csvs() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read train/test/validation CSVs."""
    try:
        train_df = pd.read_csv(TRAIN_CSV_PATH)
        test_df = pd.read_csv(TEST_CSV_PATH)
        val_df = pd.read_csv(VALIDATION_CSV_PATH)
    except FileNotFoundError as e:
        raise SummeryException(e, sys)
    except Exception as e:
        raise SummeryException(e, sys)

    if train_df.empty or test_df.empty or val_df.empty:
        raise SummeryException("One or more CSVs are empty.", sys)

    return train_df, test_df, val_df


def build_dtype_map(columns: List[str]) -> Dict[str, object]:
    """
    Force big columns to LONGTEXT/MEDIUMTEXT, keep others inferred.
    """
    dtype: Dict[str, object] = {}
    if "article" in columns:
        dtype["article"] = LONGTEXT()
    if "abstract" in columns:
        dtype["abstract"] = MEDIUMTEXT()
    if "id" in columns:
        dtype["id"] = VARCHAR(64)  # adjust if needed
    return dtype


def create_table_with_schema(engine, table_name: str, columns: List[str], dtype_map: Dict[str, object]) -> None:
    """
    Create an empty table with the right schema using to_sql(if_exists='replace' + dtype).
    """
    empty_df = pd.DataFrame(columns=columns)
    with engine.begin() as conn:
        empty_df.to_sql(
            name=table_name,
            con=conn,
            if_exists="replace",   # (re)create with correct types
            index=False,
            dtype=dtype_map,       # partial map; others inferred (usually TEXT)
        )


def append_dataframe(engine, table_name: str, df: pd.DataFrame, chunksize: int = 1000, method: Optional[str] = "multi") -> None:
    """Append data safely in a single transaction per call."""
    with engine.begin() as conn:
        df.to_sql(
            name=table_name,
            con=conn,
            if_exists="append",
            index=False,
            chunksize=chunksize,
            method=method,  # set to None if you hit connector limits
        )


def main() -> None:
    print(f"[i] SQL URL: {SQL_URL}")
    engine = create_engine_mysql()
    print("[i] SQLAlchemy engine created.")

    train_df, test_df, val_df = read_csvs()
    print("[i] CSVs loaded:")
    print(f"    train: {train_df.shape}, test: {test_df.shape}, validation: {val_df.shape}")

    # Use superset of columns so all three tables share schema
    all_columns = list(pd.Index(train_df.columns).union(test_df.columns).union(val_df.columns))

    dtype_map = build_dtype_map(all_columns)
    if "article" not in all_columns:
        print("[!] Warning: 'article' column not found; LONGTEXT won't be applied.")
    if "abstract" not in all_columns:
        print("[!] Warning: 'abstract' column not found; MEDIUMTEXT won't be applied.")

    # 1) Create tables with correct MySQL types
    print("[i] Creating tables with correct MySQL types...")
    create_table_with_schema(engine, TRAIN_TABLE, all_columns, dtype_map)
    create_table_with_schema(engine, TEST_TABLE, all_columns, dtype_map)
    create_table_with_schema(engine, VALIDATION_TABLE, all_columns, dtype_map)
    print("[i] Tables created (or replaced).")

    # 2) Append real data in chunks
    print("[i] Appending data (chunked inserts)...")
    append_dataframe(engine, TRAIN_TABLE, train_df, chunksize=1000, method="multi")
    append_dataframe(engine, TEST_TABLE, test_df, chunksize=1000, method="multi")
    append_dataframe(engine, VALIDATION_TABLE, val_df, chunksize=1000, method="multi")

    print("[✓] Data successfully exported to MySQL tables.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        raise SummeryException(e, sys)
