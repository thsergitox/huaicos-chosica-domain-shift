import numpy as np
import pytest

from huaicos.climate.windows import (
    HORAS_7D,
    antecedent_rainfall,
    conservative_cutoff,
    hydrological_state,
)


def horas(inicio: str, n: int) -> np.ndarray:
    return np.datetime64(inicio, "h") + np.arange(n, dtype="timedelta64[h]")


class TestConservativeCutoff:
    def test_corta_a_medianoche_del_dia_del_evento(self):
        """`event_date` sólo tiene resolución de día. La regla conservadora del §10
        descarta el día entero del evento en vez de adivinar la hora."""
        assert conservative_cutoff("2019-03-15") == np.datetime64("2019-03-15T00", "h")

    def test_acepta_datetime64(self):
        assert conservative_cutoff(np.datetime64("2019-03-15")) == np.datetime64(
            "2019-03-15T00", "h"
        )

    def test_rechaza_fecha_vacia(self):
        """Los patches no anotados traen event_date = "". Fallar es correcto:
        esos patches necesitan una fecha de referencia explícita."""
        with pytest.raises(ValueError):
            conservative_cutoff("")


class TestAntecedentRainfall:
    def test_suma_las_ventanas_correctas(self):
        t = horas("2019-03-01T00", 24 * 10)
        precip = np.ones(len(t))  # 1 mm/h constante
        cutoff = np.datetime64("2019-03-08T00", "h")
        got = antecedent_rainfall(t, precip, cutoff=cutoff)
        assert got.rain24 == pytest.approx(24.0)
        assert got.rain72 == pytest.approx(72.0)
        assert got.rain7d == pytest.approx(168.0)
        assert got.rain_max_1h == pytest.approx(1.0)

    def test_excluye_estrictamente_la_hora_de_corte_y_posteriores(self):
        """NO NEGOCIABLE: si una hora >= cutoff entra en la suma, el modelo ve el futuro."""
        t = horas("2019-03-01T00", 24 * 10)
        precip = np.ones(len(t))
        cutoff = np.datetime64("2019-03-08T00", "h")
        base = antecedent_rainfall(t, precip, cutoff=cutoff)

        envenenado = precip.copy()
        envenenado[t >= cutoff] = 9999.0
        got = antecedent_rainfall(t, envenenado, cutoff=cutoff)

        assert got.rain24 == pytest.approx(base.rain24)
        assert got.rain72 == pytest.approx(base.rain72)
        assert got.rain7d == pytest.approx(base.rain7d)
        assert got.rain_max_1h == pytest.approx(base.rain_max_1h)

    def test_rain_max_1h_es_el_pico_dentro_de_los_7_dias(self):
        t = horas("2019-03-01T00", 24 * 10)
        precip = np.zeros(len(t))
        pico = np.datetime64("2019-03-05T13", "h")
        precip[t == pico] = 42.5
        got = antecedent_rainfall(t, precip, cutoff=np.datetime64("2019-03-08T00", "h"))
        assert got.rain_max_1h == pytest.approx(42.5)

    def test_la_ventana_es_semiabierta_por_izquierda_inclusiva(self):
        """[cutoff-168h, cutoff): el borde izquierdo entra, y por eso 1 mm/h da 168 mm
        exactos. La hora inmediatamente anterior al borde queda afuera."""
        t = horas("2019-02-25T00", 24 * 12)
        cutoff = np.datetime64("2019-03-08T00", "h")
        borde = cutoff - HORAS_7D  # 2019-03-01T00

        dentro = np.zeros(len(t))
        dentro[t == borde] = 500.0
        assert antecedent_rainfall(t, dentro, cutoff=cutoff).rain7d == pytest.approx(500.0)

        afuera = np.zeros(len(t))
        afuera[t == borde - np.timedelta64(1, "h")] = 500.0
        got = antecedent_rainfall(t, afuera, cutoff=cutoff)
        assert got.rain7d == pytest.approx(0.0)
        assert got.rain_max_1h == pytest.approx(0.0)

    def test_ventanas_son_monotonas(self):
        rng = np.random.default_rng(3)
        t = horas("2019-03-01T00", 24 * 10)
        precip = rng.uniform(0, 5, len(t))
        got = antecedent_rainfall(t, precip, cutoff=np.datetime64("2019-03-08T00", "h"))
        assert got.rain24 <= got.rain72 <= got.rain7d

    def test_los_nan_se_saltan_sin_envenenar_la_suma(self):
        """Con 1 mm/h y 10 horas NaN dentro de la ventana de 7 días, el acumulado es
        158 mm: los NaN se saltan, no se propagan ni se imputan como lluvia."""
        t = horas("2019-03-01T00", 24 * 10)
        precip = np.ones(len(t))
        precip[10:20] = np.nan
        got = antecedent_rainfall(t, precip, cutoff=np.datetime64("2019-03-08T00", "h"))
        assert not np.isnan(got.rain24)
        assert not np.isnan(got.rain7d)
        assert got.rain7d == pytest.approx(158.0)
        assert got.rain24 == pytest.approx(24.0)  # los NaN quedan fuera de las 24 h

    def test_ventana_completamente_sin_datos_da_nan_no_cero_silencioso(self):
        """Un cero silencioso se confunde con "no llovió". Un NaN es honesto y
        permite descartar el patch."""
        t = horas("2019-03-01T00", 24 * 10)
        precip = np.full(len(t), np.nan)
        got = antecedent_rainfall(t, precip, cutoff=np.datetime64("2019-03-08T00", "h"))
        assert np.isnan(got.rain24)
        assert np.isnan(got.rain_max_1h)

    def test_serie_desordenada_da_el_mismo_resultado(self):
        t = horas("2019-03-01T00", 24 * 10)
        precip = np.arange(len(t), dtype=float)
        cutoff = np.datetime64("2019-03-08T00", "h")
        esperado = antecedent_rainfall(t, precip, cutoff=cutoff)
        orden = np.random.default_rng(1).permutation(len(t))
        got = antecedent_rainfall(t[orden], precip[orden], cutoff=cutoff)
        assert got.rain24 == pytest.approx(esperado.rain24)
        assert got.rain7d == pytest.approx(esperado.rain7d)

    def test_rechaza_longitudes_distintas(self):
        with pytest.raises(ValueError):
            antecedent_rainfall(
                horas("2019-03-01T00", 5), np.ones(4), cutoff=np.datetime64("2019-03-08T00", "h")
            )


class TestHydrologicalState:
    def test_toma_el_ultimo_valor_valido_anterior_al_corte(self):
        t = horas("2019-03-01T00", 24 * 10)
        sm = np.linspace(0.1, 0.5, len(t))
        cutoff = np.datetime64("2019-03-08T00", "h")
        got = hydrological_state(t, sm, cutoff=cutoff)
        assert got == pytest.approx(sm[t < cutoff][-1])

    def test_ignora_valores_posteriores_al_corte(self):
        t = horas("2019-03-01T00", 24 * 10)
        sm = np.linspace(0.1, 0.5, len(t))
        cutoff = np.datetime64("2019-03-08T00", "h")
        base = hydrological_state(t, sm, cutoff=cutoff)
        envenenado = sm.copy()
        envenenado[t >= cutoff] = 0.99
        assert hydrological_state(t, envenenado, cutoff=cutoff) == pytest.approx(base)

    def test_salta_los_nan_finales(self):
        t = horas("2019-03-01T00", 24 * 10)
        sm = np.linspace(0.1, 0.5, len(t))
        anterior = sm[t < np.datetime64("2019-03-08T00", "h")][-4]
        sm[(t >= np.datetime64("2019-03-07T21", "h")) & (t < np.datetime64("2019-03-08T00", "h"))] = np.nan
        got = hydrological_state(t, sm, cutoff=np.datetime64("2019-03-08T00", "h"))
        assert got == pytest.approx(anterior)

    def test_sin_datos_validos_da_nan(self):
        t = horas("2019-03-01T00", 48)
        got = hydrological_state(t, np.full(48, np.nan), cutoff=np.datetime64("2019-03-08T00", "h"))
        assert np.isnan(got)
