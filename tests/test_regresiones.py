from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import Config
from Entity.Contador import Contador


class TestConfig(unittest.TestCase):
    def test_get_ruleta_types_filters_supported_excels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "Data"
            data_dir.mkdir()
            for name in (
                "Electromecanica.xlsx",
                "Crupier.xlsx",
                "Electronica.xlsx",
                "Otro.xlsx",
                "notas.txt",
            ):
                (data_dir / name).write_bytes(b"stub")

            with patch.object(Config, "get_application_path", return_value=tmp):
                result = Config.get_ruleta_types()

            self.assertEqual(
                sorted(result),
                ["Crupier", "Electromecanica", "Electronica"],
            )

    def test_get_ruleta_types_missing_data_folder_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Config, "get_application_path", return_value=tmp):
                with self.assertRaises(FileNotFoundError):
                    Config.get_ruleta_types()

    def test_get_ruleta_types_without_matching_excels_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "Data"
            data_dir.mkdir()
            (data_dir / "Otro.xlsx").write_bytes(b"stub")

            with patch.object(Config, "get_application_path", return_value=tmp):
                result = Config.get_ruleta_types()

            self.assertEqual(result, [])

    def test_get_excel_file_returns_path_inside_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "Data"
            data_dir.mkdir()
            (data_dir / "Electromecanica.xlsx").write_bytes(b"stub")

            with patch.object(Config, "get_application_path", return_value=tmp):
                result = Config.get_excel_file("Electromecanica")

            self.assertEqual(Path(result), data_dir / "Electromecanica.xlsx")

    def test_get_excel_file_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Config, "get_application_path", return_value=tmp):
                with self.assertRaises(FileNotFoundError):
                    Config.get_excel_file("Electromecanica")


class TestContador(unittest.TestCase):
    def test_add_and_undo_new_spin_preserves_history(self) -> None:
        contador = Contador()
        contador.numeros = [10, 20, 30]
        contador.incrementar_ingresados(18)

        contador.incrementar_ingresados(7)
        self.assertEqual(contador.numeros, [10, 20, 30, 18, 7])
        self.assertEqual(contador.numeros_partida, [18, 7])
        self.assertEqual(contador.ingresados, 2)

        contador.borrar_ultimo_numero()
        self.assertEqual(contador.numeros, [10, 20, 30, 18])
        self.assertEqual(contador.numeros_partida, [18])
        self.assertEqual(contador.ingresados, 1)

    def test_effectiveness_zero_without_played_spins(self) -> None:
        contador = Contador()
        self.assertEqual(contador.sacarEfectividad(), "0")

    def test_effectiveness_nonzero(self) -> None:
        contador = Contador()
        for _ in range(4):
            contador.incrementar_jugados()
        contador.incrementar_aciertos_totales(3)
        self.assertEqual(contador.sacarEfectividad(), "75%")


if __name__ == "__main__":
    unittest.main()
