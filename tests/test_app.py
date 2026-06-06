"""Streamlit 기본 화면 렌더링 테스트."""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class StreamlitAppTest(unittest.TestCase):
    def test_default_screen_renders_without_error(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=45)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        self.assertEqual(
            app.title[0].value,
            "개인 망각곡선 기반 학습 기억도 분석 프로그램",
        )
        self.assertEqual(len(app.metric), 7)


if __name__ == "__main__":
    unittest.main()

