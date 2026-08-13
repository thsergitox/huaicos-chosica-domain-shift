"""Cuantificación del corrimiento de dominio canal por canal.

La pregunta que responde este módulo es: si normalizo Chosica con las estadísticas de
`train`, ¿en cuántos desvíos estándar de `train` queda corrida la media de cada canal?
Un canal con `shift_sigma = 3` entra a la red como una entrada que en entrenamiento
aparecía en el 0.3 % más extremo de los casos.

Recalcular la normalización sobre Chosica dejaría todos los `shift_sigma` en 0 por
construcción: escondería exactamente lo que hay que medir.
"""

import numpy as np
import pytest

from huaicos.chosica.domain_shift import (
    ChannelShift,
    channel_shifts,
    outlier_fraction,
    shifts_dataframe,
)


class TestChannelShift:
    def test_shift_sigma_es_la_diferencia_de_medias_en_desvios_de_train(self):
        s = ChannelShift(
            channel="B02", train_mean=500.0, train_std=800.0, target_mean=1300.0, target_std=800.0
        )
        assert s.shift_sigma == pytest.approx(1.0)

    def test_shift_sigma_negativo_cuando_el_destino_es_mas_bajo(self):
        s = ChannelShift(
            channel="B02", train_mean=500.0, train_std=800.0, target_mean=100.0, target_std=800.0
        )
        assert s.shift_sigma == pytest.approx(-0.5)

    def test_std_ratio_compara_dispersiones(self):
        s = ChannelShift(
            channel="DEM", train_mean=0.0, train_std=500.0, target_mean=0.0, target_std=250.0
        )
        assert s.std_ratio == pytest.approx(0.5)

    def test_train_std_no_positivo_falla(self):
        """Un canal degenerado en train haría explotar el z-score sin avisar."""
        with pytest.raises(ValueError, match="train_std"):
            ChannelShift(
                channel="X", train_mean=0.0, train_std=0.0, target_mean=1.0, target_std=1.0
            )


class TestChannelShifts:
    def test_dominio_identico_da_shift_cero_y_ratio_uno(self):
        rng = np.random.default_rng(0)
        stack = rng.normal(10.0, 2.0, size=(64, 3, 8, 8)).astype(np.float32)
        media, desvio = stack.mean(axis=(0, 2, 3)), stack.std(axis=(0, 2, 3))
        got = channel_shifts(stack, channels=("a", "b", "c"), train_mean=media, train_std=desvio)
        assert [s.shift_sigma for s in got] == pytest.approx([0.0, 0.0, 0.0], abs=1e-5)
        assert [s.std_ratio for s in got] == pytest.approx([1.0, 1.0, 1.0], abs=1e-5)

    def test_detecta_un_corrimiento_de_dos_sigmas(self):
        rng = np.random.default_rng(1)
        base = rng.normal(0.0, 1.0, size=(200, 1, 8, 8)).astype(np.float32)
        corrido = base + 2.0
        got = channel_shifts(
            corrido, channels=("a",), train_mean=base.mean(), train_std=base.std()
        )
        assert got[0].shift_sigma == pytest.approx(2.0, abs=0.05)

    def test_detecta_una_dispersion_distinta(self):
        rng = np.random.default_rng(2)
        base = rng.normal(0.0, 1.0, size=(500, 1, 8, 8)).astype(np.float32)
        got = channel_shifts(base * 3.0, channels=("a",), train_mean=0.0, train_std=1.0)
        assert got[0].std_ratio == pytest.approx(3.0, abs=0.1)

    def test_ignora_los_nan(self):
        """Los patches con nube o sin DEM traen NaN; contarlos falsearía la media."""
        stack = np.full((4, 1, 2, 2), 5.0, dtype=np.float32)
        stack[0, 0, 0, 0] = np.nan
        got = channel_shifts(stack, channels=("a",), train_mean=5.0, train_std=1.0)
        assert got[0].target_mean == pytest.approx(5.0)
        assert got[0].shift_sigma == pytest.approx(0.0)

    def test_sirve_para_el_clima_que_es_un_escalar_por_patch(self):
        clima = np.array([[10.0, 0.5], [30.0, 0.5]], dtype=np.float32)
        got = channel_shifts(
            clima, channels=("rain24", "sm"), train_mean=[20.0, 0.4], train_std=[10.0, 0.05]
        )
        assert got[0].shift_sigma == pytest.approx(0.0)
        assert got[1].shift_sigma == pytest.approx(2.0)

    def test_cantidad_de_canales_inconsistente_falla(self):
        with pytest.raises(ValueError, match="canales"):
            channel_shifts(
                np.zeros((4, 3, 2, 2)), channels=("a", "b"), train_mean=[0, 0], train_std=[1, 1]
            )

    def test_conserva_el_orden_y_el_nombre_de_los_canales(self):
        got = channel_shifts(
            np.zeros((2, 2, 2, 2)), channels=("B02", "DEM"), train_mean=[0, 0], train_std=[1, 1]
        )
        assert [s.channel for s in got] == ["B02", "DEM"]


class TestOutlierFraction:
    def test_una_gaussiana_identica_deja_muy_pocos_fuera(self):
        """La cola de ±3 sigma de una normal es 0.27 %."""
        rng = np.random.default_rng(3)
        stack = rng.normal(0.0, 1.0, size=(2000, 1, 8, 8))
        got = outlier_fraction(stack, train_mean=[0.0], train_std=[1.0])
        assert got[0] == pytest.approx(0.0027, abs=0.002)

    def test_un_dominio_corrido_deja_casi_todo_fuera(self):
        stack = np.full((10, 1, 4, 4), 5.0)
        assert outlier_fraction(stack, train_mean=[0.0], train_std=[1.0]) == pytest.approx([1.0])

    def test_el_umbral_es_configurable(self):
        stack = np.full((10, 1, 4, 4), 2.5)
        assert outlier_fraction(stack, train_mean=[0.0], train_std=[1.0], k=3.0) == pytest.approx([0.0])
        assert outlier_fraction(stack, train_mean=[0.0], train_std=[1.0], k=2.0) == pytest.approx([1.0])

    def test_es_simetrico(self):
        arriba = np.full((4, 1, 2, 2), 4.0)
        abajo = np.full((4, 1, 2, 2), -4.0)
        assert outlier_fraction(arriba, train_mean=[0.0], train_std=[1.0]) == pytest.approx(
            outlier_fraction(abajo, train_mean=[0.0], train_std=[1.0])
        )

    def test_ignora_los_nan(self):
        stack = np.full((4, 1, 2, 2), 0.0)
        stack[0, 0, 0, 0] = np.nan
        assert outlier_fraction(stack, train_mean=[0.0], train_std=[1.0]) == pytest.approx([0.0])

    def test_cantidad_de_canales_inconsistente_falla(self):
        with pytest.raises(ValueError, match="canales"):
            outlier_fraction(np.zeros((4, 3, 2, 2)), train_mean=[0.0], train_std=[1.0])


class TestShiftsDataframe:
    def test_una_fila_por_canal_ordenada_por_magnitud(self):
        shifts = [
            ChannelShift("a", train_mean=0.0, train_std=1.0, target_mean=0.5, target_std=1.0),
            ChannelShift("b", train_mean=0.0, train_std=1.0, target_mean=-4.0, target_std=1.0),
        ]
        df = shifts_dataframe(shifts)
        assert list(df["channel"]) == ["b", "a"]
        assert list(df.columns) == [
            "channel",
            "train_mean",
            "train_std",
            "target_mean",
            "target_std",
            "shift_sigma",
            "std_ratio",
        ]

    def test_no_ordena_si_no_se_lo_piden(self):
        shifts = [
            ChannelShift("a", train_mean=0.0, train_std=1.0, target_mean=0.5, target_std=1.0),
            ChannelShift("b", train_mean=0.0, train_std=1.0, target_mean=-4.0, target_std=1.0),
        ]
        assert list(shifts_dataframe(shifts, sort=False)["channel"]) == ["a", "b"]
