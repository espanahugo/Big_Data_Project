
import duckdb
from pathlib import Path

# STEP 1: Define our project paths

PROJECT_FOLDER = Path(__file__).resolve().parent

CSV_PATH = PROJECT_FOLDER / "data" / "nasa_planets.csv"

DB_PATH = PROJECT_FOLDER / "data" / "exolab.duckdb"


# STEP 2: Create or update our database from the NASA CSV

def build_database():

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"NASA catalog not found: {CSV_PATH}"
        )

    con = duckdb.connect(str(DB_PATH))

    try:
        con.execute(
            """
            CREATE OR REPLACE TABLE planets AS
            SELECT *
            FROM read_csv(?, header=true, sample_size=-1)
            """,
            [str(CSV_PATH)]
        )

        count = con.execute(
            "SELECT COUNT(*) FROM planets"
        ).fetchone()[0]

    finally:
        con.close()

    return count


# STEP 3: Retrieve catalog data as a Pandas DataFrame

def load_catalog():

    if not DB_PATH.exists():
        raise FileNotFoundError(
            "Database missing. Run python database.py first."
        )

    con = duckdb.connect(str(DB_PATH), read_only=True)

    try:
        df = con.execute(
            "SELECT * FROM planets"
        ).df()

    finally:
        con.close()

    return df


# STEP 4: Query one planet directly in DuckDB

def fetch_planet_by_name(planet_name: str):

    if not DB_PATH.exists():
        raise FileNotFoundError(
            "Database missing. Run python database.py first."
        )

    con = duckdb.connect(str(DB_PATH), read_only=True)

    try:
        df = con.execute(
            """
            SELECT *
            FROM planets
            WHERE LOWER(pl_name) = LOWER(?)
            LIMIT 1
            """,
            [planet_name.strip()]
        ).df()

    finally:
        con.close()

    return df



def get_catalog_summary():

    if not DB_PATH.exists():
        raise FileNotFoundError(
            "Database missing. Run python database.py first."
        )

    con = duckdb.connect(str(DB_PATH), read_only=True)

    try:
        result = con.execute("""
            SELECT
                COUNT(*) AS total_planets,
                COUNT(DISTINCT pl_name) AS unique_planets,
                COUNT(*) FILTER (
                    WHERE pl_orbper IS NULL
                ) AS missing_orbital_periods,
                COUNT(*) FILTER (
                    WHERE pl_bmasse IS NULL
                ) AS missing_masses
            FROM planets
        """).fetchone()

    finally:
        con.close()

    return {
        "total_planets": result[0],
        "unique_planets": result[1],
        "missing_orbital_periods": result[2],
        "missing_masses": result[3]
    }



def get_top_dense_planets(limit: int = 10):

    if not DB_PATH.exists():
        raise FileNotFoundError(
            "Database missing. Run python database.py first."
        )

    if not 1 <= limit <= 100:
        raise ValueError("Limit must be between 1 and 100.")

    con = duckdb.connect(str(DB_PATH), read_only=True)

    try:
        results = con.execute("""
            SELECT
                pl_name,
                pl_bmasse,
                pl_rade,
                ROUND(
                    5.51 * pl_bmasse / POWER(pl_rade, 3),
                    3
                ) AS density_g_cm3

            FROM planets

            WHERE pl_bmasse IS NOT NULL
            AND pl_rade IS NOT NULL
            AND pl_bmasse > 0
            AND pl_rade > 0
            AND pl_bmassprov = 'Mass'

            ORDER BY density_g_cm3 DESC

            LIMIT ?
        """, [limit]).fetchall()

    finally:
        con.close()

    return [
        {
            "planet": row[0],
            "mass_earth": row[1],
            "radius_earth": row[2],
            "density_g_cm3": row[3]
        }
        for row in results
    ]



def get_planet_density(planet_name: str):

    if not DB_PATH.exists():
        raise FileNotFoundError(
            "Database missing. Run python database.py first."
        )

    con = duckdb.connect(str(DB_PATH), read_only=True)

    try:
        result = con.execute("""
            SELECT
                pl_name,
                pl_bmasse,
                pl_rade,
                pl_bmassprov,

                CASE
                    WHEN pl_bmasse > 0
                     AND pl_rade > 0
                     AND pl_bmassprov = 'Mass'
                    THEN ROUND(
                        5.51 * pl_bmasse / POWER(pl_rade, 3),
                        3
                    )
                    ELSE NULL
                END AS density_g_cm3

            FROM planets
            WHERE LOWER(pl_name) = LOWER(?)
            LIMIT 1

        """, [planet_name.strip()]).fetchone()

    finally:
        con.close()

    if result is None:
        return None

    return {
        "planet": result[0],
        "mass_earth": result[1],
        "radius_earth": result[2],
        "mass_provenance": result[3],
        "density_g_cm3": result[4]
    }



# STEP 5: Run database initialization

if __name__ == "__main__":

    count = build_database()

    print("Database created:", DB_PATH)
    print("Number of planets:", count)

    example = fetch_planet_by_name("Kepler-22 b")

    print("\nExample query:")
    print(example.to_string(index=False))
