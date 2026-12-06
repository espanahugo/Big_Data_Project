
import pandas as pd
from urllib.parse import urlencode

# 1. Define what information we want from NASA
query = """
SELECT TOP 10 pl_name, pl_orbper, pl_rade
FROM ps
WHERE default_flag = 1 AND pl_orbper IS NOT NULL
ORDER BY pl_orbper ASC
"""

# 2. Construct the NASA API URL
base_url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

url = base_url + "?" + urlencode({
    "query": query,
    "format": "csv"
})

# 3. Download the data
print("Connecting to NASA Exoplanet Archive...")

planets = pd.read_csv(url)

# 4. Display the results
print("\nExoplanets with the shortest orbital periods:")
print(planets.to_string(index=False))

# 5. Save the data locally
planets.to_csv("first_planets.csv", index=False)

print("\nData saved successfully!")
