
import pandas as pd
from pathlib import Path
from urllib.parse import urlencode

# STEP 1: Locate our project and data folder

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"
data_folder.mkdir(exist_ok=True)

# STEP 2: Define the information we want from NASA

query = """
SELECT
    pl_name,
    hostname,
    discoverymethod,
    disc_year,
    pl_orbper,
    pl_orbpererr1,
    pl_orbpererr2,
    pl_rade,
    pl_radeerr1,
    pl_radeerr2,
    pl_bmasse,
    pl_bmassprov,
    pl_orbsmax,
    st_mass,
    st_rad,
    tran_flag
FROM ps
WHERE default_flag = 1
ORDER BY pl_name
"""

# STEP 3: Build the URL for NASA's API

base_url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

url = base_url + "?" + urlencode({
    "query": query,
    "format": "csv"
})

# STEP 4: Download the data

print("Downloading NASA exoplanet catalog...")

planets = pd.read_csv(url)

# STEP 5: Save the dataset

output_file = data_folder / "nasa_planets.csv"
planets.to_csv(output_file, index=False)

# STEP 6: Inspect the results

print("\nDownload complete!")
print("Number of planets:", len(planets))
print("Number of columns:", len(planets.columns))

print("\nFirst five planets:")
print(planets[["pl_name", "pl_orbper", "pl_rade"]].head())

print("\nMissing orbital periods:",
      planets["pl_orbper"].isna().sum())

print("\nMissing planetary masses:",
      planets["pl_bmasse"].isna().sum())

print("\nSaved to:", output_file)
