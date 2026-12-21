import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class DemoAppTests(unittest.TestCase):
    def test_demo_runs_offline_and_reuses_projection_in_detail(self):
        path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        with (
            patch("requests.sessions.Session.get", side_effect=AssertionError("demo queried odds")) as odds,
            patch("nba_api.stats.endpoints.playergamelog.PlayerGameLog", side_effect=AssertionError("demo queried NBA")) as stats,
        ):
            app = AppTest.from_file(str(path), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.dataframe)
            app.slider[0].set_value(5)
            app.sidebar.radio[-1].set_value("Destaques")
            next(button for button in app.button if button.label == "Aplicar filtros").click().run()
            self.assertFalse(app.exception)
            row = app.dataframe[-1].value.iloc[0]
            self.assertEqual(row["Jogos recentes usados"], 5)
            app.main.button[0].click().run()
            self.assertFalse(app.exception)
            detail = [caption.value for caption in app.caption if "Probabilidade do modelo para" in caption.value]
            self.assertTrue(detail)
            self.assertTrue(all(f"**{row['Prob (modelo) %']:.1f}%**" in value for value in detail))
            odds.assert_not_called()
            stats.assert_not_called()

    def test_details_follow_the_selected_card_and_close_in_both_views(self):
        path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        for view in ("Destaques", "Por jogo"):
            with self.subTest(view=view):
                app = AppTest.from_file(str(path), default_timeout=30).run()
                app.sidebar.radio[-1].set_value(view)
                app.sidebar.button[0].click().run()
                self.assertFalse(app.tabs)
                for index in (1, 0):
                    app.main.button[index].click().run()
                    self.assertFalse(app.exception)
                    self.assertEqual(app.main.button[index].label, "Fechar")
                    self.assertEqual(len(app.tabs), 6)
                    order = [item.type for item in app.main if item.type in ("button", "tab")]
                    self.assertEqual(order[index:index + 8], ["button"] + ["tab"] * 6 + ["button"])
                app.main.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.tabs)

    def test_reports_missing_history_separately_from_low_value(self):
        path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        with patch("app.dashboard.demo_player_logs", return_value={}):
            missing = AppTest.from_file(str(path), default_timeout=30).run()
        self.assertFalse(missing.exception)
        self.assertTrue(any("nenhuma tinha histórico utilizável" in item.value for item in missing.warning))
        self.assertFalse(any("nenhuma atingiu" in item.value for item in missing.warning))

        app = AppTest.from_file(str(path), default_timeout=30).run()
        next(slider for slider in app.slider if slider.label == "Value mínimo (p.p.)").set_value(40)
        next(button for button in app.button if button.label == "Aplicar filtros").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("12 linhas foram projetadas" in item.value and "40 p.p." in item.value for item in app.warning))

        next(slider for slider in app.slider if slider.label == "Value mínimo (p.p.)").set_value(-100)
        next(button for button in app.button if button.label == "Aplicar filtros").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[-1].value), 12)
        self.assertNotIn("model_edge", app.dataframe[-1].value)
