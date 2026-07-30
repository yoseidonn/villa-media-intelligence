"""Tests for the pipeline orchestration components."""

import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestCheckpoint:
    def test_create_checkpoint(self):
        from pipeline.checkpoint import Checkpoint

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "checkpoint.db"
            cp = Checkpoint(str(db_path))

            # Mark some items
            cp.mark_done(1, "quality")
            cp.mark_done(2, "quality")
            cp.mark_failed(3, "quality", "Test error")

            # Check status
            assert cp.is_done(1, "quality")
            assert cp.is_done(2, "quality")
            assert not cp.is_done(3, "quality")
            assert not cp.is_done(4, "quality")

            cp.close()

    def test_pending_filter(self):
        from pipeline.checkpoint import Checkpoint

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "checkpoint.db"
            cp = Checkpoint(str(db_path))

            cp.mark_done(1, "embed")
            cp.mark_done(3, "embed")

            pending = cp.get_pending("embed", [1, 2, 3, 4, 5])
            assert pending == [2, 4, 5]

            cp.close()

    def test_failed_retrieval_and_reset(self):
        from pipeline.checkpoint import Checkpoint

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "checkpoint.db"
            cp = Checkpoint(str(db_path))

            cp.mark_failed(10, "caption", "OOM error")
            cp.mark_failed(20, "caption", "Timeout")

            failed = cp.get_failed("caption")
            assert len(failed) == 2
            assert failed[0][0] == 10
            assert "OOM" in failed[0][1]

            # Reset and verify
            cp.reset_failed("caption")
            failed_after = cp.get_failed("caption")
            assert len(failed_after) == 0

            cp.close()

    def test_progress_stats(self):
        from pipeline.checkpoint import Checkpoint

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "checkpoint.db"
            cp = Checkpoint(str(db_path))

            for i in range(100):
                cp.mark_processing(i, "quality")
            for i in range(80):
                cp.mark_done(i, "quality")
            for i in range(80, 100):
                cp.mark_failed(i, "quality", "error")

            progress = cp.stage_progress("quality")
            assert progress["total"] == 100
            assert progress["done"] == 80
            assert progress["failed"] == 20
            assert progress["progress_pct"] == 80.0

            cp.close()


class TestFileManager:
    def test_discover_villas(self):
        from storage.file_manager import discover_villas

        villas = discover_villas("/home/yusuf/Software/villa-images")
        assert len(villas) == 30
        assert all("name" in v for v in villas)
        assert all("slug" in v for v in villas)
        assert all("file_count" in v for v in villas)

    def test_slug_generation(self):
        from storage.file_manager import _slugify

        assert _slugify("Villa Casa Luna") == "villa-casa-luna"
        assert _slugify("VİLLA ORİON HOUSE") == "villa-orion-house"
        assert _slugify("Aven 2 Villa") == "aven-2-villa"

    def test_discover_media_files(self):
        from storage.file_manager import discover_media_files

        files = discover_media_files(
            "/home/yusuf/Software/villa-images/Aven 2 Villa"
        )
        assert len(files) > 0
        assert all("file_path" in f for f in files)
        assert all(f["is_original"] for f in files)  # kucuk/output should be skipped

    def test_source_type_detection(self):
        from storage.file_manager import _detect_source_type
        from pathlib import Path

        assert _detect_source_type(Path("DJI_001.jpg")) == "drone"
        assert _detect_source_type(Path("IMG-2024-WA0001.jpg")) == "whatsapp"
        assert _detect_source_type(Path("DSC_0001.jpg")) == "camera"
        assert _detect_source_type(Path("ER0A1234.jpg")) == "camera"


class TestMoodAnalyzer:
    def test_pool_mood(self):
        from marketing_intelligence.mood_analyzer import MoodAnalyzer

        analyzer = MoodAnalyzer()
        vision = {
            "room_type": "Pool Area",
            "is_pool": True,
            "has_sea_view": False,
            "is_golden_hour": False,
            "is_night": False,
            "is_drone_shot": False,
        }
        quality = {"brightness": 150, "colorfulness": 80}

        mood = analyzer.analyze(quality, vision)
        assert mood in ("refreshing", "vibrant", "energetic")

    def test_honeymoon_mood(self):
        from marketing_intelligence.mood_analyzer import MoodAnalyzer

        analyzer = MoodAnalyzer()
        vision = {
            "room_type": "Bedroom",
            "is_pool": False,
            "has_sea_view": True,
            "is_golden_hour": True,
            "is_night": False,
            "is_drone_shot": False,
        }
        quality = {"brightness": 120, "colorfulness": 60}

        mood = analyzer.analyze(quality, vision)
        assert mood in ("romantic", "warm", "luxurious", "serene")


class TestTagGenerator:
    def test_pool_tags(self):
        from marketing_intelligence.tag_generator import TagGenerator

        gen = TagGenerator()
        vision = {
            "is_pool": True,
            "has_sea_view": True,
            "room_type": "Pool Area",
            "indoor_outdoor": "outdoor",
        }
        marketing = {
            "hero_image_score": 0.8,
            "luxury_score": 0.7,
            "emotional_mood": "refreshing",
            "target_audience": "families",
        }
        tags = gen.generate(vision=vision, marketing=marketing)

        tag_names = [t["tag_name"] for t in tags]
        assert "Private Pool" in tag_names or "Infinity Pool" in tag_names
        assert "Sea View" in tag_names

    def test_drone_tags(self):
        from marketing_intelligence.tag_generator import TagGenerator

        gen = TagGenerator()
        vision = {
            "is_drone_shot": True,
            "room_type": "Aerial View",
            "indoor_outdoor": "outdoor",
        }
        tags = gen.generate(vision=vision)

        tag_names = [t["tag_name"] for t in tags]
        assert "Drone Shot" in tag_names or "Aerial" in tag_names


class TestCampaignEngine:
    def test_hashtag_generation(self):
        from campaign_engine.hashtag_generator import HashtagGenerator

        gen = HashtagGenerator()
        result = gen.generate(
            campaign_type="luxury",
            villa_name="Villa Casa Luna",
            features=["Private Pool", "Sea View", "Terrace"],
        )

        assert "broad" in result
        assert "niche" in result
        assert "local" in result
        assert len(result["all"]) > 10
        assert any("#LuxuryVilla" in h for h in result["broad"])

    def test_fallback_caption(self):
        from campaign_engine.caption_generator import CaptionGenerator
        from campaign_engine.deepseek_client import DeepSeekClient

        # Use client without API key (will use fallback)
        client = DeepSeekClient(api_key="")
        gen = CaptionGenerator(client)

        caption = gen.generate(
            villa_name="Villa Test",
            campaign_type="honeymoon",
            features=["Pool", "Sea View"],
        )

        assert "Villa Test" in caption
        assert len(caption) > 50

    def test_campaign_builder_schedule(self):
        from campaign_engine.campaign_builder import CampaignBuilder

        builder = CampaignBuilder()
        campaign = builder.build(
            villa_name="Villa Test",
            villa_slug="villa-test",
            campaign_type="luxury",
            duration_days=14,
        )

        assert campaign["villa_name"] == "Villa Test"
        assert campaign["campaign_type"] == "luxury"
        assert campaign["duration_days"] == 14
        assert len(campaign["posts"]) >= 3
        assert all("caption" in p for p in campaign["posts"])
