import pytest
import torch

from huaicos.models.unet import UNet2D


class TestUNet2D:
    @pytest.mark.parametrize("in_channels", [14, 20])
    def test_forma_de_salida_para_ambos_modelos(self, in_channels):
        """Modelo A usa 14 canales, Modelo B usa 20. La única diferencia entre A y B
        debe ser el ancho de la primera convolución."""
        modelo = UNet2D(in_channels=in_channels, base=8)
        salida = modelo(torch.zeros(2, in_channels, 128, 128))
        assert salida.shape == (2, 1, 128, 128)

    def test_devuelve_logits_no_probabilidades(self):
        """La loss combina BCEWithLogits, que aplica el sigmoide internamente.
        Devolver probabilidades acá produce un doble sigmoide silencioso."""
        modelo = UNet2D(in_channels=14, base=8)
        with torch.no_grad():
            salida = modelo(torch.randn(4, 14, 128, 128) * 10)
        assert salida.min() < 0.0 or salida.max() > 1.0

    def test_los_gradientes_llegan_a_la_primera_capa(self):
        modelo = UNet2D(in_channels=14, base=8)
        modelo(torch.randn(1, 14, 128, 128)).sum().backward()
        primera = next(modelo.parameters())
        assert primera.grad is not None
        assert torch.isfinite(primera.grad).all()
        assert primera.grad.abs().sum() > 0

    def test_a_y_b_tienen_casi_los_mismos_parametros(self):
        """Si B fuera mucho más grande, una mejora podría venir de la capacidad extra
        y no del clima. La ablación exige que el resto de la red sea idéntico."""
        a = sum(p.numel() for p in UNet2D(in_channels=14, base=32).parameters())
        b = sum(p.numel() for p in UNet2D(in_channels=20, base=32).parameters())
        assert (b - a) / a < 0.001

    def test_la_diferencia_es_exactamente_la_primera_convolucion(self):
        a = sum(p.numel() for p in UNet2D(in_channels=14, base=32).parameters())
        b = sum(p.numel() for p in UNet2D(in_channels=20, base=32).parameters())
        assert b - a == (20 - 14) * 32 * 3 * 3

    def test_es_determinista_en_eval(self):
        torch.manual_seed(42)
        modelo = UNet2D(in_channels=14, base=8, dropout_encoder=0.1).eval()
        x = torch.randn(2, 14, 128, 128)
        with torch.no_grad():
            assert torch.allclose(modelo(x), modelo(x))

    def test_el_dropout_actua_en_train(self):
        torch.manual_seed(0)
        modelo = UNet2D(in_channels=14, base=8, dropout_encoder=0.5, dropout_bottleneck=0.5)
        modelo.train()
        x = torch.randn(2, 14, 128, 128)
        assert not torch.allclose(modelo(x), modelo(x))

    def test_acepta_tamanos_divisibles_por_dieciseis(self):
        modelo = UNet2D(in_channels=14, base=8)
        assert modelo(torch.zeros(1, 14, 64, 64)).shape == (1, 1, 64, 64)

    def test_rechaza_tamano_no_divisible_con_mensaje_claro(self):
        """Sin esta guarda, las skip connections fallan con un error de shapes opaco."""
        modelo = UNet2D(in_channels=14, base=8)
        with pytest.raises(ValueError, match="divisible"):
            modelo(torch.zeros(1, 14, 100, 100))

    def test_el_tamano_base_controla_la_capacidad(self):
        chico = sum(p.numel() for p in UNet2D(in_channels=14, base=8).parameters())
        grande = sum(p.numel() for p in UNet2D(in_channels=14, base=32).parameters())
        assert grande > chico * 8
