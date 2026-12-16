import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _ignored_prefixes(dockerignore: str) -> list[str]:
    prefixes = []
    for raw in dockerignore.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        prefixes.append(line.rstrip("/"))
    return prefixes


class TestDockerContext(unittest.TestCase):
    def test_image_copies_only_runtime_inputs_and_keeps_fixtures(self):
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        copied = [
            line.split(None, 1)[1]
            for line in dockerfile.splitlines()
            if line.startswith("COPY ") and not line.startswith("COPY requirements.txt")
        ]
        self.assertEqual(
            copied,
            [
                "run_pipeline.py .",
                "pipeline ./pipeline",
                "scripts ./scripts",
                "tools ./tools",
                "fixtures ./fixtures",
            ],
        )
        self.assertIn("fixtures/istria_mini.geojson", {path.relative_to(ROOT).as_posix() for path in (ROOT / "fixtures").rglob("*") if path.is_file()})
        self.assertNotIn("COPY . .", dockerfile)

    def test_dockerignore_excludes_generated_data_and_demo_trees(self):
        prefixes = _ignored_prefixes((ROOT / ".dockerignore").read_text(encoding="utf-8"))
        for generated in (
            "data",
            "data/raw_osm.geojson",
            "data/backups/segments_classified/old.geojson",
            "demo",
            "demo/data/raw_osm.geojson",
            "demo/public/coastpilot_map.html",
        ):
            self.assertTrue(
                any(generated == prefix or generated.startswith(prefix + "/") for prefix in prefixes),
                generated,
            )
        self.assertFalse(
            any("fixtures" == prefix or "fixtures/istria_mini.geojson".startswith(prefix + "/") for prefix in prefixes if prefix == "fixtures")
        )


if __name__ == "__main__":
    unittest.main()
