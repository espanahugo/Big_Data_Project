"""Deterministic smoke checks for the Streamlit app and its science adapters."""

import io
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import requests
from astropy.constants import R_earth, R_sun
from astropy.io import fits
from langchain_core.messages import AIMessage, ToolMessage
from streamlit.testing.v1 import AppTest

import database


ROOT = Path(__file__).resolve().parents[1]
PAGES = (
    "Mission Control",
    "AI Research Assistant",
    "Exoplanet Explorer",
    "Transit Laboratory",
    "Research Results",
    "About / Methodology",
)
CATALOG_CSV = """pl_name,hostname,discoverymethod,disc_year,pl_orbper,pl_orbpererr1,pl_orbpererr2,pl_rade,pl_radeerr1,pl_radeerr2,pl_bmasse,pl_bmassprov,pl_orbsmax,st_mass,st_rad,tran_flag
Fixture Alpha b,Fixture Alpha,Transit,2011,2.4,0.01,-0.01,2.0,0.2,-0.2,8.0,Mass,0.03,0.9,0.8,1
Fixture Beta b,Fixture Beta,Radial Velocity,2003,270.0,,,1.5,,,16.0,Msini,0.8,1.1,1.2,0
Fixture Gamma b,Fixture Gamma,Transit,2025,,,,1.2,,,,,0.1,1.0,1.0,1
"""


def open_page(page):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    if page != PAGES[0]:
        app.radio(key="workspace").set_value(page).run()
    return app


def messages(elements):
    return "\n".join(str(element.value) for element in elements)


class WebPageSmokeTests(unittest.TestCase):
    def setUp(self):
        temporary_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_dir.cleanup)
        self.temp = Path(temporary_dir.name)
        self.db_path = self.temp / "exolab.duckdb"

    def test_six_pages_without_generated_catalog_or_network(self):
        with (
            patch.object(database, "DB_PATH", self.db_path),
            patch.dict("os.environ", {"EXOLAB_ENABLE_ASSISTANT": "0"}),
            patch.object(
                requests.Session, "request", side_effect=requests.ConnectionError("Offline smoke test")
            ),
        ):
            app = open_page(PAGES[0])
            for page in PAGES:
                with self.subTest(page=page):
                    app.radio(key="workspace").set_value(page).run()
                    self.assertFalse(app.exception, messages(app.exception))
                    self.assertEqual(app.radio(key="workspace").value, page)

    def test_assistant_disabled_status(self):
        with patch.dict("os.environ", {"EXOLAB_ENABLE_ASSISTANT": "0"}):
            app = open_page("AI Research Assistant")
        self.assertFalse(app.exception, messages(app.exception))
        self.assertIn(
            "disabled", messages([*app.info, *app.warning, *app.markdown]).lower()
        )

    def test_assistant_handles_unreachable_ollama(self):
        from exolab_web import assistant

        with (
            patch.dict("os.environ", {"EXOLAB_ENABLE_ASSISTANT": "1", "OLLAMA_HOST": "http://127.0.0.1:1"}),
            patch.object(assistant, "PROJECT", self.temp),
            patch.object(requests.Session, "request", side_effect=requests.ConnectionError("Offline smoke test")),
        ):
            app = open_page("AI Research Assistant")
        self.assertFalse(app.exception, messages(app.exception))
        status = messages(app.warning)
        self.assertIn("Ollama is unreachable", status)
        self.assertIn("Prepare the NASA catalog and DuckDB database", status)
        self.assertIn("Build the scientific-document index", status)

    def test_catalog_page_with_database_built_by_existing_setup(self):
        from exolab_web.catalog import load_catalog

        csv_path = self.temp / "nasa_planets.csv"
        csv_path.write_text(CATALOG_CSV, encoding="utf-8")
        with (
            patch.object(database, "DB_PATH", self.db_path),
            patch.object(database, "CSV_PATH", csv_path),
        ):
            self.assertEqual(database.build_database(), 3)
            catalog = load_catalog()
            self.assertCountEqual(
                catalog["pl_name"], ["Fixture Alpha b", "Fixture Beta b", "Fixture Gamma b"]
            )
            summary = database.get_catalog_summary()
            self.assertEqual(summary["missing_masses"], 1)
            self.assertEqual(summary["missing_orbital_periods"], 1)

            app = open_page("Exoplanet Explorer")
            self.assertFalse(app.exception, messages(app.exception))
            self.assertEqual({metric.label: metric.value for metric in app.metric}["Matching entries"], "3")
            search = next(widget for widget in app.text_input if widget.label == "Search planets or host stars")
            search.set_value("alpha").run()
            self.assertFalse(app.exception, messages(app.exception))
            self.assertEqual({metric.label: metric.value for metric in app.metric}["Matching entries"], "1")
            self.assertEqual(next(widget.options for widget in app.selectbox if widget.label == "Planet"), ["Fixture Alpha b"])
            self.assertIn("5.51 g/cm³", app.dataframe[0].value["Value"].tolist())
            search = next(widget for widget in app.text_input if widget.label == "Search planets or host stars")
            search.set_value("beta").run()
            self.assertFalse(app.exception, messages(app.exception))
            properties = app.dataframe[0].value.set_index("Property")["Value"]
            self.assertEqual(properties["Derived bulk density"], "Unavailable")

    def test_lab_runs_bundled_sample_from_the_default_search_form(self):
        app = open_page("Transit Laboratory")
        app.radio(key="transit_workflow").set_value("Synthetic examples").run()
        sample = next(widget for widget in app.selectbox if widget.label == "Sample light curve")
        sample.set_value("Synthetic star 2")
        app.button(key="transit_run_sample").click().run()

        self.assertFalse(app.exception, messages(app.exception))
        self.assertFalse(app.error, messages(app.error))
        fitted_period = next(metric.value for metric in app.metric if metric.label == "Fitted period")
        period, unit = fitted_period.split()
        self.assertEqual(unit, "d")
        self.assertAlmostEqual(float(period), 3.27, delta=0.01)
        self.assertEqual(len(app.get("plotly_chart")), 3)


class WebTransitSmokeTests(unittest.TestCase):
    EXAMPLE = ROOT / "examples" / "synthetic_star_2.csv"

    def test_upload_formats_share_scientific_results(self):
        from exolab_web.transit_data import analyze_uploaded_curve

        raw_csv = self.EXAMPLE.read_bytes()
        raw_parquet = io.BytesIO()
        raw_fits = io.BytesIO()
        csv = pd.read_csv(io.BytesIO(raw_csv))
        csv.rename(columns={
            "time": "time_bjd_tdb", "flux": "relative_flux", "flux_err": "relative_flux_err",
        }).to_parquet(raw_parquet, index=False)
        primary = fits.PrimaryHDU()
        primary.header["ORIGIN"] = "NASA/Ames"
        primary.header["TELESCOP"] = "TESS"
        primary.header["CREATOR"] = "LightCurveExporterPipelineModule"
        table = fits.BinTableHDU.from_columns([
            fits.Column(name="TIME", format="D", unit="d", array=csv["time"]),
            fits.Column(name="PDCSAP_FLUX", format="D", array=csv["flux"]),
            fits.Column(name="PDCSAP_FLUX_ERR", format="D", array=csv["flux_err"]),
        ])
        table.header["BJDREFI"] = 2457000
        fits.HDUList([primary, table]).writeto(raw_fits)

        cases = (("csv", raw_csv), ("parquet", raw_parquet.getvalue()), ("fits", raw_fits.getvalue()))
        for suffix, payload in cases:
            with self.subTest(suffix=suffix):
                result = analyze_uploaded_curve(
                    f"uploaded-example.{suffix}", payload, 0.78, 0.78,
                    min_period_days=2.8, max_period_days=3.8,
                )
                self.check_characterization(result)

    def check_characterization(self, result):
        summary = result["summary"]
        self.assertEqual(summary["status"], "promising_periodic_dimming_candidate")
        self.assertAlmostEqual(summary["orbital_period_days"], 3.27, delta=0.01)
        self.assertAlmostEqual(summary["transit_depth_ppm"], 6500, delta=700)
        self.assertAlmostEqual(summary["transit_duration_hours"], 2.4, delta=0.5)
        expected_ratio = math.sqrt(summary["transit_depth_ppm"] * 1e-6)
        self.assertAlmostEqual(summary["radius_ratio_planet_to_star_approx"], expected_ratio, places=5)
        self.assertAlmostEqual(
            summary["planet_radius_earth_approx"], 0.78 * (R_sun / R_earth).value * expected_ratio, places=3
        )
        expected_distance = (0.78 * (summary["orbital_period_days"] / 365.25) ** 2) ** (1 / 3)
        self.assertAlmostEqual(summary["orbital_distance_au_approx"], expected_distance, places=5)
        self.assertIsNone(summary["planet_mass_earth"])
        self.assertIsNone(summary["planet_probability"])
        self.assertFalse(summary["planet_confirmation"])
        self.assertTrue(result["diagnostic_plot"].startswith(b"\x89PNG"))
        for internal_key in ("input_file", "diagnostic_plot", "results_json"):
            self.assertNotIn(internal_key, summary)

    def test_rejects_non_light_curve(self):
        from exolab_web.transit_data import analyze_uploaded_curve

        with self.assertRaises(ValueError):
            analyze_uploaded_curve("notes.txt", b"time,flux\n1,0.98\n")

    def test_mast_search_unavailable_offline(self):
        from exolab_web.transit_data import ObservationIssue, available_nasa_segments

        with patch("lightcurves.search_light_curves", side_effect=requests.ConnectionError("Offline smoke test")):
            with self.assertRaisesRegex(ObservationIssue, "NASA MAST is unavailable"):
                available_nasa_segments("Kepler-10", "Kepler")


class AssistantTraceSmokeTests(unittest.TestCase):
    def test_trace_uses_executed_tool_messages_and_retrieved_urls(self):
        from exolab_web.assistant import _run_turn

        retrieved = "https://science.nasa.gov/exoplanets/"
        unrelated = "https://example.com/unverified"
        lookup = ToolMessage(name="get_planet_by_name", content="Looked up planet", tool_call_id="lookup")
        retrieval = ToolMessage(
            name="search_nasa_documentation", content="Retrieved passages", tool_call_id="docs",
            artifact=[retrieved, retrieved],
        )
        answer = AIMessage(
            content=f"The measured radius is $1.5\u2009R_\\oplus$. [NASA]({retrieved}) {unrelated}",
        )

        class RecordedAgent:
            def stream(self, request, **kwargs):
                yield {"messages": [lookup]}
                yield {"messages": [lookup, retrieval, answer]}

        turn = _run_turn(RecordedAgent(), [], "Show the measured radius and source.")
        self.assertEqual(turn["tools"], ["get_planet_by_name", "search_nasa_documentation"])
        self.assertEqual(turn["sources"], [retrieved])
        self.assertIn(f"[NASA]({retrieved})", turn["answer"])
        self.assertIn("R_\\oplus", turn["answer"])
        self.assertNotIn(unrelated, turn["answer"])


if __name__ == "__main__":
    unittest.main()
