
import pandas as pd
from pathlib import Path

# STEP 1: Open our NASA dataset
project_folder = Path(__file__).resolve().parent
file_path = project_folder / "data" / "nasa_planets.csv"

planets = pd.read_csv(file_path)

print("Total planets:", len(planets))

# STEP 2: Select planets with usable measurements
# We use masses identified as 'Mass', not minimum masses M*sin(i).

valid = planets[
    (planets["pl_bmassprov"] == "Mass") &
    (planets["pl_bmasse"] > 0) &
    (planets["pl_rade"] > 0)
].copy()

print("Planets usable for density calculation:", len(valid))

# STEP 3: Calculate planetary density
# NASA masses and radii are expressed in Earth units.

earth_density = 5.51  # g/cm^3

valid["density"] = (
    earth_density
    * valid["pl_bmasse"]
    / valid["pl_rade"] ** 3
)

# STEP 4: Rank the planets by calculated density

ranking = valid.sort_values(
    by="density",
    ascending=False
)

# STEP 5: Display the 10 highest calculated densities

print("\nTop 10 planets by calculated density:")

print(
    ranking[
        ["pl_name", "pl_bmasse", "pl_rade", "density"]
    ].head(10).to_string(index=False)
)

# STEP 6: Save the results

output = project_folder / "data" / "planet_densities.csv"

ranking.to_csv(output, index=False)

print("\nResults saved to:", output)
